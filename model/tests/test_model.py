import numpy as np
import torch

from pivley.checkpoint import load_model
from pivley.config import PRESETS, ModelConfig
from pivley.data import TokenDataset, write_tokens
from pivley.model import GPT
from pivley.tokenizer import stream_text


def test_tokenizer_round_trip_and_special_tokens(tokenizer):
    text = "Привет 👋 café <|end|> def f():\n    pass"
    ids = tokenizer.encode(text)
    assert tokenizer.decode(ids) == text
    assert tokenizer.end not in ids  # typed special tokens stay plain text
    assert "".join(stream_text(tokenizer, ids)) == text


def test_chat_encoding_learns_only_replies(tokenizer):
    messages = [
        {"role": "system", "content": "ignored"},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
    ]
    ids, mask = tokenizer.encode_chat(messages)
    assert len(ids) == len(mask)
    learned = [i for i, m in zip(ids, mask) if m]
    assert tokenizer.decode(learned) == "Hello!"
    assert learned[-1] == tokenizer.end
    assert ids[0] == tokenizer.bos and tokenizer.assistant in ids


def test_chat_prompt_keeps_newest_messages(tokenizer):
    messages = [{"role": "user", "content": "old " * 200}, {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "new question"}]
    prompt = tokenizer.chat_prompt(messages, 30)
    assert len(prompt) <= 30
    assert prompt[-1] == tokenizer.assistant
    assert "new question" in tokenizer.decode(prompt) and "old" not in tokenizer.decode(prompt)
    long_prompt = tokenizer.chat_prompt([{"role": "user", "content": "word " * 500}], 30)
    assert len(long_prompt) == 30


def test_presets_are_the_documented_sizes():
    sizes = {name: GPT(c).parameter_count() / 1e6 for name, c in PRESETS.items()}
    assert 2.5 < sizes["tiny"] < 4 and 30 < sizes["small"] < 38 and 90 < sizes["base"] < 105


def test_cache_gives_the_same_answer_as_a_full_pass():
    torch.manual_seed(0)
    model = GPT(ModelConfig(vocab_size=100, context_length=32, dim=32, layers=2, heads=4)).eval()
    idx = torch.randint(0, 100, (1, 12))
    full = model(idx, targets=idx)[0]
    _, _, cache = model(idx[:, :8])
    for t in range(8, 12):
        step_logits, _, cache = model(idx[:, t : t + 1], cache=cache)
        assert torch.allclose(step_logits[0, -1], full[0, t], atol=1e-4)


def test_generation_stops_and_respects_context(model_dir):
    model, tokenizer = load_model(model_dir)
    g = torch.Generator().manual_seed(0)
    out = list(model.generate([tokenizer.bos], 1000, set(), generator=g))
    assert len(out) == model.config.context_length - 1
    greedy = list(model.generate([tokenizer.bos], 5, set(), temperature=0))
    assert greedy == list(model.generate([tokenizer.bos], 5, set(), temperature=0))


def test_training_lowers_the_loss(tmp_path, tokenizer):
    from tests.conftest import CORPUS

    write_tokens(iter(CORPUS), tokenizer, tmp_path, "pretrain", 10**9, val_every=10)
    data = TokenDataset(tmp_path / "train", 32)
    assert (tmp_path / "val" / "tokens.bin").stat().st_size > 0
    torch.manual_seed(0)
    model = GPT(ModelConfig(vocab_size=448, context_length=32, dim=64, layers=2, heads=2))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    rng = np.random.default_rng(0)
    losses = []
    for _ in range(60):
        x, y, _ = data.batch(8, rng)
        _, loss, _ = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert np.mean(losses[-5:]) < np.mean(losses[:5]) / 2


def test_chat_data_has_a_matching_mask(tmp_path, tokenizer):
    chats = [[{"role": "user", "content": "Hi"}, {"role": "assistant", "content": f"Hello {i}"}] for i in range(300)]
    train, val = write_tokens(iter(chats), tokenizer, tmp_path, "chat", 10**9)
    assert train > 0 and val > 0
    data = TokenDataset(tmp_path / "train", 16)
    assert len(data.mask) == len(data.tokens)
    _, _, mask = data.batch(4, np.random.default_rng(0))
    assert mask.shape == (4, 16) and 0 < mask.float().mean() < 1
