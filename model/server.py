"""Serves a trained model with an OpenAI-style chat API, which the website calls.

    PIVLEY_MODEL_DIR=runs/chat/model PIVLEY_API_KEY=some-secret uvicorn server:app --port 7860

Settings (environment variables):
    PIVLEY_MODEL_DIR    a local model folder
    PIVLEY_MODEL_REPO   or a Hugging Face model repository to download it from
    HF_TOKEN            needed if that repository is private
    PIVLEY_API_KEY      callers must send this as a bearer token. Leave it unset only on your own computer
    PIVLEY_MAX_TOKENS   longest reply, in tokens (default 400)
"""

import asyncio
import json
import os
import queue
import secrets
import threading
import time
import uuid
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from pivley.checkpoint import load_model
from pivley.tokenizer import StreamDecoder

MAX_TOKENS = int(os.environ.get("PIVLEY_MAX_TOKENS", "400"))
WAIT_SECONDS = 120
state: dict = {}
# One reply at a time: a small CPU is fastest when a reply has it to itself.
busy = threading.Lock()


def find_model_dir() -> str:
    if folder := os.environ.get("PIVLEY_MODEL_DIR"):
        return folder
    if repo := os.environ.get("PIVLEY_MODEL_REPO"):
        from huggingface_hub import snapshot_download

        return snapshot_download(repo, token=os.environ.get("HF_TOKEN") or None)
    raise RuntimeError("Set PIVLEY_MODEL_DIR or PIVLEY_MODEL_REPO")


@asynccontextmanager
async def lifespan(app: FastAPI):
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    try:
        state["model"], state["tokenizer"] = load_model(find_model_dir())
        state.pop("error", None)
    except Exception as error:  # Keep serving, so /health can say what went wrong.
        state["error"] = f"{type(error).__name__}: {error}"
        print("Pivley couldn't load its model:", state["error"], flush=True)
    yield


app = FastAPI(title="Pivley model server", lifespan=lifespan)


def error(status: int, message: str, kind: str) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": kind}}, status_code=status)


def authorized(request: Request) -> bool:
    key = os.environ.get("PIVLEY_API_KEY")
    if not key:
        return True
    sent = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
    return secrets.compare_digest(sent.encode(), key.encode())


@app.get("/")
@app.get("/health")
def health():
    if "error" in state:
        return error(503, state["error"], "model_not_loaded")
    model = state["model"]
    return {"status": "ok", "parameters": model.parameter_count(), "context_length": model.config.context_length}


@app.get("/v1/models")
def models(request: Request):
    if not authorized(request):
        return error(401, "Missing or wrong API key", "authentication_error")
    return {"object": "list", "data": [{"id": "pivley", "object": "model", "owned_by": "pivley"}]}


def parse(body) -> tuple[list[dict], dict] | str:
    if not isinstance(body, dict) or not isinstance(body.get("messages"), list) or not body["messages"]:
        return "messages must be a non-empty list"
    messages = []
    for m in body["messages"]:
        if not isinstance(m, dict) or not isinstance(m.get("content"), str):
            return "each message needs a role and text content"
        messages.append({"role": m.get("role"), "content": m["content"]})
    if messages[-1]["role"] != "user":
        return "the last message must come from the user"
    try:
        limit = body.get("max_completion_tokens") or body.get("max_tokens") or MAX_TOKENS
        options = {
            "max_tokens": max(1, min(int(limit), MAX_TOKENS)),
            "temperature": min(max(float(body.get("temperature", 0.7)), 0.0), 2.0),
            "top_p": min(max(float(body.get("top_p", 0.9)), 0.01), 1.0),
        }
    except (TypeError, ValueError):
        return "max_tokens, temperature and top_p must be numbers"
    return messages, options


def reply_pieces(messages: list[dict], options: dict, result: dict):
    """Yields text pieces and sets result["finish_reason"] when done."""
    model, tokenizer = state["model"], state["tokenizer"]
    max_tokens = min(options["max_tokens"], model.config.context_length // 2)
    prompt = tokenizer.chat_prompt(messages, model.config.context_length - max_tokens)
    decoder = StreamDecoder(tokenizer)
    count = 0
    for token_id in model.generate(prompt, max_tokens, {tokenizer.end}, options["temperature"], options["top_p"]):
        count += 1
        if piece := decoder.push(token_id):
            yield piece
    if piece := decoder.flush():
        yield piece
    result["finish_reason"] = "length" if count >= max_tokens else "stop"
    result["completion_tokens"], result["prompt_tokens"] = count, len(prompt)


async def stream_events(messages: list[dict], options: dict, chunk):
    """Writes the reply on a worker thread, so a visitor who leaves stops it straight away."""
    stop, pieces = threading.Event(), queue.Queue()

    def work():
        if not busy.acquire(timeout=WAIT_SECONDS):
            pieces.put(("busy", None))
            return
        try:
            result: dict = {}
            for piece in reply_pieces(messages, options, result):
                if stop.is_set():
                    break
                pieces.put(("text", piece))
            pieces.put(("done", result.get("finish_reason", "stop")))
        except Exception as error:
            print("Pivley reply failed:", repr(error), flush=True)
            pieces.put(("error", None))
        finally:
            busy.release()

    threading.Thread(target=work, daemon=True).start()
    try:
        yield chunk({"role": "assistant", "content": ""})
        while True:
            kind, value = await asyncio.to_thread(pieces.get)
            if kind == "text":
                yield chunk({"content": value})
                continue
            if kind == "done":
                yield chunk({}, value)
                yield "data: [DONE]\n\n"
            else:
                message = "Pivley is busy. Try again soon." if kind == "busy" else "Pivley's reply failed."
                yield f"data: {json.dumps({'error': {'message': message, 'type': kind}})}\n\n"
            return
    finally:
        stop.set()  # Runs when the reply ends or the visitor disconnects.


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    if not authorized(request):
        return error(401, "Missing or wrong API key", "authentication_error")
    if "error" in state:
        return error(503, "The model isn't loaded. See /health", "model_not_loaded")
    try:
        body = await request.json()
    except ValueError:
        return error(400, "The request body must be JSON", "invalid_request_error")
    parsed = parse(body)
    if isinstance(parsed, str):
        return error(400, parsed, "invalid_request_error")
    messages, options = parsed
    reply_id, created = f"chatcmpl-{uuid.uuid4().hex}", int(time.time())

    def chunk(delta: dict, finish_reason=None) -> str:
        data = {"id": reply_id, "object": "chat.completion.chunk", "created": created, "model": "pivley",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}
        return f"data: {json.dumps(data)}\n\n"

    if body.get("stream"):
        return StreamingResponse(stream_events(messages, options, chunk), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache"})

    def complete():
        if not busy.acquire(timeout=WAIT_SECONDS):
            return None
        try:
            result: dict = {}
            text = "".join(reply_pieces(messages, options, result))
            return text, result
        finally:
            busy.release()

    done = await asyncio.to_thread(complete)
    if done is None:
        return error(503, "Pivley is busy. Try again soon.", "overloaded")
    text, result = done
    return {
        "id": reply_id, "object": "chat.completion", "created": created, "model": "pivley",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": result["finish_reason"]}],
        "usage": {"prompt_tokens": result["prompt_tokens"], "completion_tokens": result["completion_tokens"],
                  "total_tokens": result["prompt_tokens"] + result["completion_tokens"]},
    }
