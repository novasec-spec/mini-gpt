from dataclasses import dataclass, asdict


@dataclass
class GPTConfig:
    vocab_size: int = 256
    n_embd: int = 128
    n_head: int = 4
    n_layer: int = 3
    block_size: int = 64
    dropout: float = 0.1

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "GPTConfig":
        fields = {k: data[k] for k in cls.__dataclass_fields__ if k in data}
        return cls(**fields)
