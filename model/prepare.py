"""Step 1: train the tokenizer and turn the datasets into token files.

    python prepare.py                       # the defaults below
    python prepare.py --pretrain-tokens 20M --chat-tokens 5M   # a quick, small run

Any dataset can be swapped in: a Hugging Face dataset name, or a local file
(.txt with documents separated by blank lines, or .jsonl).
"""

import argparse
import itertools
import os
import sys
import time
from pathlib import Path

from pivley.data import chat_text, iter_source, write_tokens
from pivley.tokenizer import train_tokenizer


def count(text: str) -> int:
    """Reads sizes like 600M or 2B."""
    text = text.strip().upper().replace("_", "").replace(",", "")
    scale = {"K": 10**3, "M": 10**6, "B": 10**9}.get(text[-1], 1)
    return int(float(text.rstrip("KMB")) * scale)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data", help="folder to write into")
    p.add_argument("--only", choices=["tokenizer", "pretrain", "chat"], help="run just one step")
    p.add_argument("--vocab-size", type=int, default=16384)
    p.add_argument("--tokenizer-docs", type=count, default="100K", help="documents used to train the tokenizer")
    p.add_argument("--pretrain-source", default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--pretrain-subset", default="sample-10BT")
    p.add_argument("--pretrain-field", default="text")
    p.add_argument("--pretrain-tokens", type=count, default="700M")
    p.add_argument("--chat-source", default="HuggingFaceTB/smol-smoltalk")
    p.add_argument("--chat-subset", default=None)
    p.add_argument("--chat-field", default="messages")
    p.add_argument("--chat-tokens", type=count, default="300M", help="the default dataset has fewer, so all of it is used")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer_path = out / "tokenizer.json"

    def pretrain_rows():
        return iter_source(args.pretrain_source, args.pretrain_subset, "train", args.pretrain_field)

    def chat_rows():
        return iter_source(args.chat_source, args.chat_subset, "train", args.chat_field)

    if args.only in (None, "tokenizer"):
        print(f"Training a {args.vocab_size:,}-token tokenizer...")
        started = time.time()
        # Mostly general text, with some conversations so chat phrasing is covered too.
        texts = itertools.chain(
            itertools.islice(pretrain_rows(), args.tokenizer_docs * 4 // 5),
            (chat_text(m) for m in itertools.islice(chat_rows(), args.tokenizer_docs // 5)),
        )
        tokenizer = train_tokenizer(texts, args.vocab_size)
        tokenizer.save(tokenizer_path)
        print(f"  saved {tokenizer_path} ({tokenizer.vocab_size:,} tokens, {time.time() - started:.0f}s)")

    from pivley.tokenizer import ChatTokenizer

    tokenizer = ChatTokenizer.load(tokenizer_path)
    for kind, rows, limit in (("pretrain", pretrain_rows, args.pretrain_tokens), ("chat", chat_rows, args.chat_tokens)):
        if args.only not in (None, kind):
            continue
        print(f"Tokenizing {kind} data (up to {limit:,} tokens)...")
        started = time.time()
        train, val = write_tokens(rows(), tokenizer, out / kind, kind, limit)
        print(f"  {out / kind}: {train:,} training and {val:,} validation tokens ({time.time() - started:.0f}s)")


if __name__ == "__main__":
    main()
    # A streaming download stopped part way can leave background work that
    # keeps Python from exiting. Every file is closed by now, so exit directly.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
