import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CORPUS = [
    "The cat sat on the mat. The dog sat on the log.",
    "Clouds are made of tiny drops of water that float in the sky.",
    "Привет! Emoji 👋 and accents: café, naïve.",
    "def add(a, b):\n    return a + b",
] * 50


@pytest.fixture(scope="session")
def tokenizer():
    from pivley.tokenizer import train_tokenizer

    return train_tokenizer(CORPUS, 400)


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory, tokenizer):
    import torch

    from pivley.checkpoint import export_model
    from pivley.config import ModelConfig
    from pivley.model import GPT

    torch.manual_seed(0)
    model = GPT(ModelConfig(vocab_size=448, context_length=64, dim=32, layers=2, heads=2))
    folder = tmp_path_factory.mktemp("model")
    export_model(model, tokenizer, folder)
    return folder
