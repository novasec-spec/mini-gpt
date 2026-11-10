"""Load a trained MiniGPT checkpoint and generate text."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from mini_gpt.config import GPTConfig
from mini_gpt.model import MiniGPT
from mini_gpt.tokenizer import CharTokenizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate text from a trained MiniGPT checkpoint.")
    p.add_argument("--ckpt", type=str, default="checkpoints/minigpt.pt")
    p.add_argument("--prompt", type=str, default="Once upon a time")
    p.add_argument("--tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=20)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    tokenizer = CharTokenizer.load(Path(args.ckpt).with_suffix(".tokenizer.json"))
    config = GPTConfig.from_dict(ckpt["config"])
    model = MiniGPT(config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    try:
        start_ids = tokenizer.encode(args.prompt)
    except ValueError:
        print("Prompt has characters the tokenizer never saw. Using the first vocab character as a seed.")
        start_ids = [0]

    idx = torch.tensor([start_ids], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=args.tokens, temperature=args.temperature, top_k=args.top_k)
    print(tokenizer.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
