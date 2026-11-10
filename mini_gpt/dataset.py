from __future__ import annotations

import mmap
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .tokenizer import CharTokenizer


class CharDataset(Dataset):
    """In-memory windows. Only for small token lists, not 700MB files."""

    def __init__(self, ids: list[int], block_size: int) -> None:
        if len(ids) <= block_size:
            raise ValueError(
                f"Need more than {block_size} tokens after encoding. Add more training text."
            )
        self.ids = torch.tensor(ids, dtype=torch.long)
        self.block_size = block_size

    def __len__(self) -> int:
        return len(self.ids) - self.block_size

    def __getitem__(self, idx: int):
        chunk = self.ids[idx : idx + self.block_size + 1]
        return chunk[:-1], chunk[1:]


class FileCharDataset(Dataset):
    """Random character windows from a memory-mapped UTF-8 file (constant RAM)."""

    def __init__(self, path: str | Path, tokenizer: CharTokenizer, block_size: int) -> None:
        self.path = Path(path)
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.need_bytes = (block_size + 1) * 4 + 16
        self._fh = open(self.path, "rb")
        try:
            self.mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        except ValueError as exc:
            self._fh.close()
            raise ValueError(f"Cannot memory-map {self.path}: {exc}") from exc
        self.size = self.mm.size()
        if self.size < 2:
            self.close()
            raise ValueError(f"File is too small to train on: {self.path}")

    def close(self) -> None:
        mm = getattr(self, "mm", None)
        if mm is not None:
            try:
                mm.close()
            except BufferError:
                pass
            self.mm = None
        fh = getattr(self, "_fh", None)
        if fh is not None:
            fh.close()
            self._fh = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __len__(self) -> int:
        return max(1, self.size - 1)

    def _ids_from(self, start: int) -> list[int]:
        i = max(0, min(start, max(0, self.size - 1)))
        while i > 0 and i < self.size and (self.mm[i] & 0xC0) == 0x80:
            i += 1
        n = min(self.size - i, self.need_bytes)
        text = self.mm[i : i + n].decode("utf-8", errors="ignore")
        unk = self.tokenizer.unk_id
        stoi = self.tokenizer.stoi
        needed = self.block_size + 1
        ids: list[int] = []
        for ch in text:
            ids.append(stoi.get(ch, unk))
            if len(ids) >= needed:
                break
        return ids

    def __getitem__(self, idx: int):
        needed = self.block_size + 1
        start = int(idx) % max(1, self.size)
        ids = self._ids_from(start)
        if len(ids) < needed:
            ids.extend(self._ids_from(0))
        if len(ids) < needed:
            raise ValueError(
                f"Need more than {self.block_size} characters in {self.path}. Add more training text."
            )
        t = torch.tensor(ids[:needed], dtype=torch.long)
        return t[:-1], t[1:]


def load_text(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def peek_text(path: str | Path, n: int = 80) -> str:
    with Path(path).open("r", encoding="utf-8", errors="replace") as handle:
        return handle.read(n)
