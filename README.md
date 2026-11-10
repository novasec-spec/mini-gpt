# MiniGPT

A tiny GPT-style language model in Python. You give it a text file; it builds a character vocabulary, tokenizes, trains on next-token prediction, then generates text. Sized for CPU.

## Pipeline

1. **Load** UTF-8 text (`data/sample.txt` or your own file).
2. **Tokenize** each character to an integer (`prepare.py` or as part of `train.py`).
3. **Train** a small transformer to predict the next character (`train.py`).
4. **Generate** by sampling the next character repeatedly (`generate.py`).

This is not ChatGPT. It only knows the file you trained on, and it will mostly imitate that style.

## Setup

```powershell
cd C:\Users\Administrator\mini-gpt
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

PyTorch CPU install if the default wheel is too heavy:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy
```

## Train on the sample, then generate

```powershell
python train.py --data data/sample.txt --steps 400
python generate.py --prompt "Once upon a time" --tokens 200
```

## Train on your own data

Put a `.txt` file anywhere and point `--data` at it. Large files (hundreds of MB) are streamed: the vocab is scanned in chunks, and training windows are read from a memory-mapped file so the whole corpus is never loaded as a Python list.

The first pass over a ~700MB file can take a few minutes while it builds the character vocab. After that, `--steps` is what takes time — 800 steps only sees a small sample of TinyStories; use more steps if you want it to actually absorb that data.

```powershell
python prepare.py --data path\to\your.txt --out checkpoints/mine.tokenizer.json
python train.py --data path\to\your.txt --out checkpoints/mine.pt --steps 800
python generate.py --ckpt checkpoints/mine.pt --prompt "Hello" --tokens 300
```

## What the files do

| File | Role |
|------|------|
| `mini_gpt/tokenizer.py` | Character vocab, encode/decode, save/load |
| `mini_gpt/model.py` | Embeddings, causal attention, transformer blocks, generate |
| `mini_gpt/dataset.py` | Sliding windows of tokens for training |
| `train.py` | Fit tokenizer, train, save checkpoint |
| `prepare.py` | Tokenize only |
| `generate.py` | Load checkpoint and sample text |

Keep `--block-size`, `--n-embd`, `--n-layer`, and `--batch-size` small on CPU.
