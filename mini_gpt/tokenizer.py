"""Character tokenizer built from your training text."""

from __future__ import annotations

import json
from pathlib import Path

UNK = "\ufffd"
SCAN_CHUNK_CHARS = 1_048_576


class CharTokenizer:
    def __init__(self, chars: list[str] | None = None) -> None:
        self.itos: dict[int, str] = {}
        self.stoi: dict[str, int] = {}
        self.unk_id: int = 0
        self.fitted_chars: int = 0
        if chars is not None:
            self._set_vocab(chars)

    def _set_vocab(self, chars: list[str]) -> None:
        unique = sorted(set(chars) | {UNK})
        self.itos = {i: ch for i, ch in enumerate(unique)}
        self.stoi = {ch: i for i, ch in self.itos.items()}
        self.unk_id = self.stoi[UNK]

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def fit(self, text: str) -> "CharTokenizer":
        if not text:
            raise ValueError("Cannot fit tokenizer on empty text.")
        self._set_vocab(list(text))
        self.fitted_chars = len(text)
        return self

    def fit_file(self, path: str | Path, chunk_size: int = SCAN_CHUNK_CHARS) -> "CharTokenizer":
        """Scan a UTF-8 file in chunks so a 700MB corpus does not sit in RAM."""
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size == 0:
            raise ValueError(f"Cannot fit tokenizer on empty file: {path}")

        chars: set[str] = {UNK}
        total = 0
        next_log = 50_000_000
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            while True:
                chunk = handle.read(chunk_size)
                if not chunk:
                    break
                chars.update(chunk)
                total += len(chunk)
                if total >= next_log:
                    print(f"scanning vocab: {total:,} characters", flush=True)
                    next_log += 50_000_000

        self._set_vocab(list(chars))
        self.fitted_chars = total
        if total == 0:
            raise ValueError(f"Cannot fit tokenizer on empty file: {path}")
        return self

    def encode(self, text: str) -> list[int]:
        unk = self.unk_id
        stoi = self.stoi
        return [stoi.get(ch, unk) for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos.get(i, UNK) for i in ids)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"chars": [self.itos[i] for i in range(self.vocab_size)]}
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(chars=payload["chars"])
