"""Saving and loading a trained model as a folder:

    config.json     the model's shape
    model.pt        the weights
    tokenizer.json  the tokenizer
"""

import json
from pathlib import Path

import torch

from .config import ModelConfig
from .model import GPT
from .tokenizer import ChatTokenizer


def export_model(model: GPT, tokenizer: ChatTokenizer, folder) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(model.config.to_dict(), indent=2))
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(state, folder / "model.pt")
    tokenizer.save(folder / "tokenizer.json")


def load_model(folder, device="cpu") -> tuple[GPT, ChatTokenizer]:
    folder = Path(folder)
    config = ModelConfig(**json.loads((folder / "config.json").read_text()))
    model = GPT(config)
    model.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
    model.to(device).eval()
    return model, ChatTokenizer.load(folder / "tokenizer.json")
