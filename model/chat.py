"""Talk to a trained model in the terminal.

    python chat.py runs/chat/model
"""

import argparse

from pivley.checkpoint import load_model
from pivley.tokenizer import stream_text


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", help="a model folder, such as runs/chat/model")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--max-tokens", type=int, default=400)
    args = p.parse_args()

    model, tokenizer = load_model(args.model)
    messages = []
    print("Chatting with Pivley. Press Ctrl+C to stop, or type /new to start over.\n")
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if text == "/new":
            messages = []
            continue
        if not text:
            continue
        messages.append({"role": "user", "content": text})
        prompt = tokenizer.chat_prompt(messages, model.config.context_length - args.max_tokens)
        ids = model.generate(prompt, args.max_tokens, {tokenizer.end}, args.temperature, args.top_p)
        print("Pivley: ", end="", flush=True)
        reply = ""
        for piece in stream_text(tokenizer, ids):
            reply += piece
            print(piece, end="", flush=True)
        print("\n")
        messages.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
