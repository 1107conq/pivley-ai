from dataclasses import asdict, dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 16384
    context_length: int = 1024
    dim: int = 512
    layers: int = 8
    heads: int = 8
    dropout: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


# Rough sizes include the embedding table at the default 16,384-token vocabulary.
PRESETS = {
    # About 3M parameters. For tests and for checking that training runs on a laptop.
    "tiny": ModelConfig(context_length=256, dim=128, layers=4, heads=4),
    # About 34M parameters. A few hours on one free Kaggle or Colab GPU.
    "small": ModelConfig(context_length=1024, dim=512, layers=8, heads=8),
    # About 98M parameters. Around a day of GPU time, spread over several sessions.
    "base": ModelConfig(context_length=1024, dim=768, layers=12, heads=12),
}
