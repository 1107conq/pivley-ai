"""A byte-level BPE tokenizer, trained on your own text, plus the chat format.

A conversation is written as:

    <|bos|><|user|>Hi<|end|><|assistant|>Hello! How can I help?<|end|>

Pivley stops writing when it produces <|end|>.
"""

from collections.abc import Iterable, Iterator

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

BOS, END, USER, ASSISTANT, PAD = "<|bos|>", "<|end|>", "<|user|>", "<|assistant|>", "<|pad|>"
SPECIAL_TOKENS = [PAD, BOS, END, USER, ASSISTANT]
ROLE_TOKENS = {"user": USER, "assistant": ASSISTANT}


def train_tokenizer(texts: Iterable[str], vocab_size: int) -> "ChatTokenizer":
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    return ChatTokenizer(tokenizer)


class ChatTokenizer:
    def __init__(self, tokenizer: Tokenizer):
        self.tokenizer = tokenizer
        # Someone typing "<|end|>" gets ordinary text, not the real token.
        tokenizer.encode_special_tokens = True
        self.bos, self.end, self.user, self.assistant, self.pad = (
            tokenizer.token_to_id(t) for t in (BOS, END, USER, ASSISTANT, PAD)
        )
        if None in (self.bos, self.end, self.user, self.assistant, self.pad):
            raise ValueError("This tokenizer is missing Pivley's special tokens")

    @classmethod
    def load(cls, path) -> "ChatTokenizer":
        return cls(Tokenizer.from_file(str(path)))

    def save(self, path) -> None:
        self.tokenizer.save(str(path))

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids if text else []

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [e.ids for e in self.tokenizer.encode_batch(texts, add_special_tokens=False)]

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    def encode_document(self, text: str) -> list[int]:
        """For pretraining: one document, followed by <|end|>."""
        return [self.bos, *self.encode(text), self.end]

    def encode_chat(self, messages: list[dict]) -> tuple[list[int], list[int]]:
        """Returns the tokens and a mask that is 1 on the tokens Pivley should learn to write."""
        return self.encode_chats([messages])[0]

    def encode_chats(self, conversations: list[list[dict]]) -> list[tuple[list[int], list[int]]]:
        # Pivley isn't trained with system prompts, so those are left out.
        kept = [[m for m in c if m.get("role") in ROLE_TOKENS] for c in conversations]
        bodies = iter(self.encode_batch([m["content"].strip() for c in kept for m in c]))
        results = []
        for conversation in kept:
            ids, mask = [self.bos], [0]
            for message in conversation:
                learn = int(message["role"] == "assistant")
                body = [*next(bodies), self.end]
                ids += [self.tokenizer.token_to_id(ROLE_TOKENS[message["role"]]), *body]
                mask += [0, *[learn] * len(body)]
            results.append((ids, mask))
        return results

    def chat_prompt(self, messages: list[dict], budget: int) -> list[int]:
        """Builds the prompt for Pivley's next reply, keeping the newest messages that fit."""
        turns: list[list[int]] = []
        used = 2  # <|bos|> and the final <|assistant|>
        for message in reversed(messages):
            if message["role"] not in ROLE_TOKENS:
                continue
            turn = [self.tokenizer.token_to_id(ROLE_TOKENS[message["role"]]), *self.encode(message["content"].strip()), self.end]
            if used + len(turn) > budget:
                if not turns:  # The newest message alone is too long: keep its end.
                    turns.append([turn[0], *turn[len(turn) - (budget - used) + 1 :]])
                break
            turns.append(turn)
            used += len(turn)
        return [self.bos, *(t for turn in reversed(turns) for t in turn), self.assistant]


class StreamDecoder:
    """Turns a growing list of token ids into text pieces.

    One character can be split across tokens, so text is held back until it
    decodes cleanly.
    """

    def __init__(self, tokenizer: ChatTokenizer):
        self.tokenizer = tokenizer
        self.ids: list[int] = []
        self.sent = 0

    def push(self, token_id: int) -> str:
        self.ids.append(token_id)
        text = self.tokenizer.decode(self.ids)
        if text.endswith("\ufffd"):
            return ""
        piece, self.sent = text[self.sent :], len(text)
        return piece

    def flush(self) -> str:
        text = self.tokenizer.decode(self.ids)
        piece, self.sent = text[self.sent :], len(text)
        return piece


def stream_text(tokenizer: ChatTokenizer, ids: Iterable[int]) -> Iterator[str]:
    decoder = StreamDecoder(tokenizer)
    for token_id in ids:
        if piece := decoder.push(token_id):
            yield piece
    if piece := decoder.flush():
        yield piece
