"""Train MiniGPT from a text file: scan vocab -> stream windows -> next-token prediction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, RandomSampler

from mini_gpt.config import GPTConfig
from mini_gpt.dataset import FileCharDataset
from mini_gpt.model import MiniGPT
from mini_gpt.tokenizer import CharTokenizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a tiny GPT on a text file (CPU-friendly).")
    p.add_argument("--data", type=str, default="data/sample.txt", help="UTF-8 text file to learn from")
    p.add_argument("--out", type=str, default="checkpoints/minigpt.pt", help="Where to save the model")
    p.add_argument("--steps", type=int, default=400, help="Training steps")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--block-size", type=int, default=64)
    p.add_argument("--n-embd", type=int, default=128)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--n-layer", type=int, default=3)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--log-every", type=int, default=50)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cpu")
    torch.manual_seed(42)

    data_path = Path(args.data)
    file_bytes = data_path.stat().st_size
    print(f"data={data_path} size_mb={file_bytes / (1024 * 1024):.1f}", flush=True)

    tokenizer = CharTokenizer().fit_file(data_path)
    dataset = FileCharDataset(data_path, tokenizer, args.block_size)
    try:
        config = GPTConfig(
            vocab_size=tokenizer.vocab_size,
            n_embd=args.n_embd,
            n_head=args.n_head,
            n_layer=args.n_layer,
            block_size=args.block_size,
            dropout=args.dropout,
        )
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            sampler=RandomSampler(dataset, replacement=True, num_samples=args.steps * args.batch_size),
            drop_last=True,
            num_workers=0,
        )

        model = MiniGPT(config).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

        print(
            f"chars={tokenizer.fitted_chars:,} vocab={tokenizer.vocab_size} "
            f"params={sum(p.numel() for p in model.parameters()):,}",
            flush=True,
        )
        print(f"device={device} steps={args.steps} batch={args.batch_size} block={config.block_size}", flush=True)

        model.train()
        running = 0.0
        for step, (x, y) in enumerate(loader, start=1):
            x, y = x.to(device), y.to(device)
            _, loss = model(x, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += loss.item()
            if step % args.log_every == 0 or step == 1:
                avg = running / (args.log_every if step != 1 else 1)
                print(f"step {step:4d}/{args.steps}  loss {loss.item():.4f}  avg {avg:.4f}", flush=True)
                running = 0.0
            if step >= args.steps:
                break
    finally:
        dataset.close()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tok_path = out.with_suffix(".tokenizer.json")
    tokenizer.save(tok_path)
    torch.save({"config": config.to_dict(), "model": model.state_dict()}, out)
    meta = {
        "data": str(data_path.resolve()),
        "steps": args.steps,
        "vocab_size": tokenizer.vocab_size,
        "chars": tokenizer.fitted_chars,
        "file_bytes": file_bytes,
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"saved {out} and {tok_path}", flush=True)


if __name__ == "__main__":
    main()
