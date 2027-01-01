"""A GPT-style decoder-only transformer.

Uses the pieces that current open models share: rotary position embeddings,
RMSNorm, a SwiGLU feed-forward layer, and tied input and output embeddings.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig

KVCache = list[tuple[torch.Tensor, torch.Tensor]]


def rotary_tables(head_dim: int, length: int, base: float = 10000.0):
    freqs = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angles = torch.outer(torch.arange(length).float(), freqs)
    return angles.cos(), angles.sin()


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (batch, heads, time, head_dim). cos and sin: (time, head_dim / 2).
    x1, x2 = x[..., ::2], x[..., 1::2]
    rotated = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return rotated.flatten(-2).type_as(x)


class Attention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.heads = config.heads
        self.head_dim = config.dim // config.heads
        self.qkv = nn.Linear(config.dim, 3 * config.dim, bias=False)
        self.out = nn.Linear(config.dim, config.dim, bias=False)
        self.dropout = config.dropout

    def forward(self, x, cos, sin, cache=None):
        batch, time, dim = x.shape
        q, k, v = self.qkv(x).split(dim, dim=2)
        q, k, v = (t.view(batch, time, self.heads, self.head_dim).transpose(1, 2) for t in (q, k, v))
        q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        if cache is not None:
            k = torch.cat((cache[0], k), dim=2)
            v = torch.cat((cache[1], v), dim=2)
        # With a cache, new tokens may look at every earlier token. Without one,
        # each token may only look at the tokens before it.
        causal = cache is None or cache[0].shape[2] == 0
        if not causal and time > 1:
            raise ValueError("Feed one token at a time once the cache holds tokens")
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=causal and time > 1, dropout_p=self.dropout if self.training else 0.0
        )
        y = y.transpose(1, 2).contiguous().view(batch, time, dim)
        return self.out(y), (k, v)


class FeedForward(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        hidden = 64 * math.ceil(config.dim * 8 / 3 / 64)
        self.gate = nn.Linear(config.dim, hidden, bias=False)
        self.up = nn.Linear(config.dim, hidden, bias=False)
        self.down = nn.Linear(hidden, config.dim, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.norm1 = nn.RMSNorm(config.dim)
        self.attn = Attention(config)
        self.norm2 = nn.RMSNorm(config.dim)
        self.ff = FeedForward(config)
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x, cos, sin, cache=None):
        a, cache = self.attn(self.norm1(x), cos, sin, cache)
        x = x + self.drop(a)
        x = x + self.drop(self.ff(self.norm2(x)))
        return x, cache


class GPT(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        if config.dim % config.heads or (config.dim // config.heads) % 2:
            raise ValueError("dim / heads must be a whole, even number")
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.dim)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = nn.RMSNorm(config.dim)
        self.head = nn.Linear(config.dim, config.vocab_size, bias=False)
        self.head.weight = self.embed.weight
        cos, sin = rotary_tables(config.dim // config.heads, config.context_length)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)
        # Scale down the layers that add into the residual stream, as in GPT-2.
        for name, p in self.named_parameters():
            if name.endswith(("attn.out.weight", "ff.down.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * config.layers))

    @staticmethod
    def _init(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None, loss_mask=None, cache: KVCache | None = None):
        """Returns (logits, loss, cache).

        loss_mask marks which targets count towards the loss. Chat training
        uses it to learn only from Pivley's replies, not from the user's words.
        """
        batch, time = idx.shape
        start = cache[0][0].shape[2] if cache else 0
        if start + time > self.config.context_length:
            raise ValueError(f"Sequence longer than the context length of {self.config.context_length}")
        cos, sin = self.cos[start : start + time], self.sin[start : start + time]
        x = self.drop(self.embed(idx))
        new_cache = []
        for i, block in enumerate(self.blocks):
            x, layer_cache = block(x, cos, sin, cache[i] if cache else None)
            new_cache.append(layer_cache)
        x = self.norm(x)

        if targets is None:
            # Only the last position matters when generating.
            return self.head(x[:, -1:, :]).float(), None, new_cache
        logits = self.head(x).float()
        losses = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), reduction="none")
        if loss_mask is None:
            loss = losses.mean()
        else:
            mask = loss_mask.view(-1).float()
            loss = (losses * mask).sum() / mask.sum().clamp(min=1)
        return logits, loss, new_cache

    @torch.no_grad()
    def generate(self, prompt: list[int], max_new_tokens: int, stop_ids=(), temperature=0.8, top_p=0.9, generator=None):
        """Yields new token ids one at a time."""
        device = self.embed.weight.device
        room = self.config.context_length - len(prompt)
        if room <= 0:
            raise ValueError("The prompt fills the whole context")
        idx = torch.tensor([prompt], dtype=torch.long, device=device)
        empty = torch.empty(1, self.config.heads, 0, self.config.dim // self.config.heads, device=device)
        cache: KVCache = [(empty, empty) for _ in self.blocks]
        for _ in range(min(max_new_tokens, room)):
            logits, _, cache = self(idx, cache=cache)
            next_id = sample(logits[0, -1], temperature, top_p, generator)
            if next_id in stop_ids:
                return
            yield next_id
            idx = torch.tensor([[next_id]], dtype=torch.long, device=device)


def sample(logits: torch.Tensor, temperature: float, top_p: float, generator=None) -> int:
    if temperature <= 0:
        return int(logits.argmax())
    probs = torch.softmax(logits / temperature, dim=-1)
    if top_p < 1.0:
        sorted_probs, order = probs.sort(descending=True)
        keep = sorted_probs.cumsum(0) - sorted_probs < top_p
        probs = torch.zeros_like(probs).scatter(0, order[keep], sorted_probs[keep])
    return int(torch.multinomial(probs, 1, generator=generator))
