"""Turns datasets into token files that training reads.

Each prepared folder holds tokens.bin (uint16 token ids), an optional mask.bin
(1 where the model should learn), and tokenizer.json.
"""

import itertools
import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from .tokenizer import ChatTokenizer


def iter_source(source: str, subset: str | None, split: str, field: str) -> Iterator:
    """Yields rows from a local .txt or .jsonl file, or from a Hugging Face dataset."""
    path = Path(source)
    if path.exists():
        with path.open(encoding="utf-8") as f:
            if path.suffix == ".jsonl":
                for line in f:
                    if line.strip():
                        yield json.loads(line)[field]
            else:
                # A plain text file: documents are separated by blank lines.
                for key, group in itertools.groupby(f, key=lambda line: bool(line.strip())):
                    if key:
                        yield "".join(group).strip()
        return
    from datasets import load_dataset

    for row in load_dataset(source, name=subset, split=split, streaming=True):
        yield row[field]


def chat_text(messages: list[dict]) -> str:
    return "\n".join(m["content"] for m in messages)


class TokenWriter:
    def __init__(self, folder: Path, with_mask: bool):
        folder.mkdir(parents=True, exist_ok=True)
        self.tokens = (folder / "tokens.bin").open("wb")
        self.mask = (folder / "mask.bin").open("wb") if with_mask else None
        self.count = 0

    def write(self, ids: list[int], mask: list[int] | None = None) -> None:
        self.tokens.write(np.asarray(ids, dtype=np.uint16).tobytes())
        if self.mask is not None:
            self.mask.write(np.asarray(mask, dtype=np.uint8).tobytes())
        self.count += len(ids)

    def close(self) -> None:
        self.tokens.close()
        if self.mask is not None:
            self.mask.close()


def write_tokens(rows: Iterator, tokenizer: ChatTokenizer, folder: Path, kind: str, max_tokens: int,
                 val_every: int = 100, log=print) -> tuple[int, int]:
    """Writes train/ and val/ token files. Every val_every-th row goes to val/.

    Returns the number of training and validation tokens written.
    """
    if tokenizer.vocab_size > 65536:
        raise ValueError("Token files store ids as 16-bit numbers, so the vocabulary must be 65,536 or smaller")
    chat = kind == "chat"
    train, val = TokenWriter(folder / "train", chat), TokenWriter(folder / "val", chat)
    next_log = 10_000_000
    rows_seen = 0
    try:
        for chunk in batched(rows, 512):
            if chat:
                encoded = tokenizer.encode_chats(chunk)
            else:
                docs = [t for t in chunk if t and t.strip()]
                encoded = [([tokenizer.bos, *ids, tokenizer.end], None) for ids in tokenizer.encode_batch(docs)]
            for ids, mask in encoded:
                if chat and not any(mask):
                    continue
                rows_seen += 1
                (val if rows_seen % val_every == 0 else train).write(ids, mask)
            if train.count >= next_log:
                log(f"  {train.count:,} tokens so far")
                next_log += 10_000_000
            if train.count >= max_tokens:
                break
    finally:
        train.close()
        val.close()
        if hasattr(rows, "close"):
            rows.close()  # Stops a streaming download that would otherwise keep running.
    return train.count, val.count


def batched(rows: Iterator, size: int) -> Iterator[list]:
    iterator = iter(rows)
    while chunk := list(itertools.islice(iterator, size)):
        yield chunk


class TokenDataset:
    """Serves random windows of tokens from a prepared folder."""

    def __init__(self, folder, context_length: int):
        folder = Path(folder)
        self.tokens = np.memmap(folder / "tokens.bin", dtype=np.uint16, mode="r")
        mask_path = folder / "mask.bin"
        self.mask = np.memmap(mask_path, dtype=np.uint8, mode="r") if mask_path.exists() else None
        self.context_length = context_length
        if len(self.tokens) <= context_length + 1:
            raise ValueError(f"{folder} holds only {len(self.tokens)} tokens, fewer than one training window")

    def batch(self, batch_size: int, rng: np.random.Generator):
        import torch

        n = self.context_length
        starts = rng.integers(0, len(self.tokens) - n - 1, size=batch_size)
        x = np.stack([self.tokens[s : s + n] for s in starts]).astype(np.int64)
        y = np.stack([self.tokens[s + 1 : s + n + 1] for s in starts]).astype(np.int64)
        mask = None
        if self.mask is not None:
            mask = torch.from_numpy(np.stack([self.mask[s + 1 : s + n + 1] for s in starts]).astype(np.bool_))
        return torch.from_numpy(x), torch.from_numpy(y), mask
