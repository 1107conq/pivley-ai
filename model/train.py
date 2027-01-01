"""Step 2: train the model. Run it twice.

    # 1. Pretraining: learn language from general text.
    python train.py --data data/pretrain --out runs/pretrain --preset small

    # 2. Chat training: learn to answer, starting from the pretrained model.
    python train.py --data data/chat --out runs/chat --init-from runs/pretrain/model --lr 1e-4

If a session ends early, run the same command with --resume to carry on.
The finished model is written to <out>/model.
"""

import argparse
import json
import math
import os
import time
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from pivley.checkpoint import export_model, load_model
from pivley.config import PRESETS, ModelConfig
from pivley.data import TokenDataset
from pivley.model import GPT
from pivley.tokenizer import ChatTokenizer, stream_text


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def learning_rate(step: int, total: int, peak: float, warmup: int) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))


def make_optimizer(model: GPT, lr: float, weight_decay: float, device: str):
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), fused=device == "cuda")


@torch.no_grad()
def evaluate(model, data, batches, batch_size, device, autocast, rng) -> float:
    model.eval()
    losses = []
    for _ in range(batches):
        x, y, mask = data.batch(batch_size, rng)
        with autocast:
            _, loss, _ = model(x.to(device), y.to(device), None if mask is None else mask.to(device))
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def show_sample(model, tokenizer: ChatTokenizer, chat: bool) -> str:
    model.eval()
    if chat:
        prompt = tokenizer.chat_prompt([{"role": "user", "content": "Hi! Can you explain what a cloud is?"}], 200)
    else:
        prompt = [tokenizer.bos, *tokenizer.encode("The most important thing about learning is")]
    ids = model.generate(prompt, 60, stop_ids={tokenizer.end}, temperature=0.8)
    text = "".join(stream_text(tokenizer, ids))
    model.train()
    return text.replace("\n", " ")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="a folder made by prepare.py, such as data/pretrain")
    p.add_argument("--tokenizer", default=None, help="defaults to tokenizer.json next to the data folder")
    p.add_argument("--out", required=True)
    p.add_argument("--preset", choices=PRESETS, default="small")
    p.add_argument("--context-length", type=int, help="override the preset's context length")
    p.add_argument("--init-from", help="start from a trained model folder instead of random weights")
    p.add_argument("--resume", action="store_true", help="carry on from <out>/checkpoint.pt")
    p.add_argument("--epochs", type=float, default=1.0, help="passes over the data, used when --steps isn't given")
    p.add_argument("--steps", type=int)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=4, help="batches added up before each update")
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--dropout", type=float)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--device", default="auto")
    p.add_argument("--compile", action="store_true", help="use torch.compile for speed on a GPU")
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = pick_device(args.device)
    data_dir, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = ChatTokenizer.load(args.tokenizer or data_dir.parent / "tokenizer.json")
    checkpoint_path = out / "checkpoint.pt"

    # Build or load the model.
    if args.init_from:
        model, _ = load_model(args.init_from)
        if args.dropout is not None:
            model = _with_dropout(model, args.dropout)
    else:
        config = replace(PRESETS[args.preset], vocab_size=64 * math.ceil(tokenizer.vocab_size / 64))
        if args.context_length:
            config = replace(config, context_length=args.context_length)
        if args.dropout is not None:
            config = replace(config, dropout=args.dropout)
        model = GPT(config)
    config: ModelConfig = model.config
    if tokenizer.vocab_size > config.vocab_size:
        raise SystemExit("The tokenizer has more tokens than the model. Use the tokenizer the model was trained with.")
    model.to(device)

    train_data = TokenDataset(data_dir / "train", config.context_length)
    val_data = TokenDataset(data_dir / "val", config.context_length)
    chat = train_data.mask is not None
    tokens_per_step = args.batch_size * args.grad_accum * config.context_length
    total_steps = args.steps or max(1, int(args.epochs * len(train_data.tokens) / tokens_per_step))

    optimizer = make_optimizer(model, args.lr, args.weight_decay, device)
    step = 0
    if args.resume and checkpoint_path.exists():
        saved = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        step = saved["step"]
        total_steps = args.steps or saved["total_steps"]  # --steps can extend a finished run
        rng = np.random.default_rng(args.seed + step)
        print(f"Resuming from step {step:,}")

    # Mixed precision on GPUs. Older GPUs without bfloat16 use float16 with loss scaling.
    # Emulated bfloat16 (on a T4, for example) is slow, so only use it where the GPU has it.
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    autocast = torch.autocast("cuda", dtype=dtype) if device == "cuda" else nullcontext()
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda" and not use_bf16)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    step_model = torch.compile(model) if args.compile else model

    print(f"Model: {model.parameter_count() / 1e6:.1f}M parameters, {config.layers} layers, context {config.context_length}")
    print(f"Data: {len(train_data.tokens):,} tokens ({'chat' if chat else 'pretraining'}), on {device}")
    print(f"Plan: {total_steps:,} steps of {tokens_per_step:,} tokens")

    def save():
        # Write to a temporary file first, so a disconnect mid-save can't ruin the last good checkpoint.
        partial = checkpoint_path.with_suffix(".partial")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
                    "total_steps": total_steps, "config": config.to_dict()}, partial)
        os.replace(partial, checkpoint_path)

    model.train()
    started, tokens_done = time.time(), 0
    while step < total_steps:
        lr = learning_rate(step, total_steps, args.lr, min(args.warmup, total_steps // 10 + 1))
        for group in optimizer.param_groups:
            group["lr"] = lr
        for _ in range(args.grad_accum):
            x, y, mask = train_data.batch(args.batch_size, rng)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with autocast:
                _, loss, _ = step_model(x, y, None if mask is None else mask.to(device))
            scaler.scale(loss / args.grad_accum).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        tokens_done += tokens_per_step

        if step % 10 == 0 or step == total_steps:
            rate = tokens_done / (time.time() - started)
            left = (total_steps - step) * tokens_per_step / rate
            print(f"step {step:>7,}/{total_steps:,}  loss {loss.item():.3f}  lr {lr:.1e}  "
                  f"{rate:,.0f} tok/s  about {left / 60:.0f} min left", flush=True)
        if step % args.eval_every == 0 or step == total_steps:
            val = evaluate(model, val_data, 20, args.batch_size, device, autocast, rng)
            print(f"  validation loss {val:.3f}  sample: {show_sample(model, tokenizer, chat)!r}", flush=True)
        if step % args.save_every == 0:
            save()

    save()
    export_model(model, tokenizer, out / "model")
    (out / "model" / "training.json").write_text(json.dumps(
        {"steps": step, "tokens": step * tokens_per_step, "data": str(data_dir), "stage": "chat" if chat else "pretrain"},
        indent=2))
    print(f"Done. The model is in {out / 'model'}")


def _with_dropout(model: GPT, dropout: float) -> GPT:
    fresh = GPT(replace(model.config, dropout=dropout))
    fresh.load_state_dict(model.state_dict())
    return fresh


if __name__ == "__main__":
    main()
