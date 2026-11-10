"""Build a tokenizer from a text file without training the model."""

from __future__ import annotations

import argparse
from pathlib import Path

from mini_gpt.dataset import peek_text
from mini_gpt.tokenizer import CharTokenizer


def main() -> None:
    p = argparse.ArgumentParser(description="Fit a character tokenizer on a text file.")
    p.add_argument("--data", type=str, default="data/sample.txt")
    p.add_argument("--out", type=str, default="checkpoints/minigpt.tokenizer.json")
    args = p.parse_args()

    tokenizer = CharTokenizer().fit_file(args.data)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(args.out)
    sample = tokenizer.encode(peek_text(args.data, 80))
    print(f"chars={tokenizer.fitted_chars:,} vocab_size={tokenizer.vocab_size}")
    print(f"sample_encode={sample[:40]}...")
    print(f"sample_decode={tokenizer.decode(sample)!r}")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
