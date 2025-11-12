
import argparse
import math
import os
import random
import re
import json

from dataclasses import dataclass
from typing import Tuple, List

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

# Reproducibility
def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ---------------- Data ----------------

def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def train_val_split(text: str, val_ratio: float = 0.1):
    n = len(text)
    n_val = max(1, int(n * val_ratio))
    return text[:-n_val], text[-n_val:]

@dataclass
class CharVocab:
    stoi: dict
    itos: List[str]

    @classmethod
    def build(cls, text: str):
        chars = sorted(list(set(text)))
        stoi = {ch: i for i, ch in enumerate(chars)}
        itos = chars
        return cls(stoi, itos)

    @property
    def size(self):
        return len(self.itos)

class CharDataset(Dataset):
    def __init__(self, text: str, vocab: CharVocab, block_size: int):
        self.vocab = vocab
        self.block_size = block_size
        self.data = [vocab.stoi[c] for c in text if c in vocab.stoi]

    def __len__(self):
        return max(0, len(self.data) - self.block_size - 1)

    def __getitem__(self, idx):
        x = torch.tensor(self.data[idx:idx+self.block_size], dtype=torch.long)
        y = torch.tensor(self.data[idx+1:idx+self.block_size+1], dtype=torch.long)
        return x, y

# ---------------- Model ----------------

class CharLSTM(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout if num_layers>1 else 0.0)
        self.proj = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, h=None):
        x = self.embed(x)  # (B, T, E)
        y, h = self.lstm(x, h)  # (B, T, H)
        logits = self.proj(y)   # (B, T, V)
        return logits, h

# ---------------- Training ----------------

def evaluate(model, loader, device, criterion):
    model.eval()
    total_loss = 0.0
    count = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits, _ = model(xb)
            loss = criterion(logits.view(-1, logits.size(-1)), yb.view(-1))
            total_loss += loss.item() * xb.size(0)
            count += xb.size(0)
    model.train()
    return total_loss / max(1, count)

def save_plot(train_losses, val_losses, out_path, title):
    plt.figure()
    plt.plot(train_losses, label="train")
    plt.plot(val_losses, label="val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def perplexity(loss):
    try:
        return math.exp(loss)
    except OverflowError:
        return float('inf')

def collate_batch(batch):
    xs, ys = zip(*batch)
    return torch.stack(xs, 0), torch.stack(ys, 0)

def run(args):
    set_seed(args.seed)

    # Read
    text = read_text(args.data)
    if len(text) < 100:
        raise ValueError("Dataset seems too small. Provide a larger text file.")

    train_text, val_text = train_val_split(text, val_ratio=args.val_ratio)

    # Vocab
    vocab = CharVocab.build(train_text)

    # Datasets
    train_ds = CharDataset(train_text, vocab, block_size=args.block_size)
    val_ds = CharDataset(val_text, vocab, block_size=args.block_size)

    # Loaders
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, collate_fn=collate_batch)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=True, collate_fn=collate_batch)

    # Model
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = CharLSTM(
        vocab_size=vocab.size,
        embed_dim=args.embed_dim,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout
    ).to(device)

    # Optimizer + loss
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val = float("inf")
    train_losses, val_losses = [], []

    os.makedirs(args.out_dir, exist_ok=True)
    cfg_path = os.path.join(args.out_dir, "config.json")
    with open(cfg_path, "w") as f:
        json.dump(vars(args), f, indent=2)

    for epoch in range(1, args.epochs+1):
        epoch_loss = 0.0
        count = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits, _ = model(xb)
            loss = criterion(logits.view(-1, logits.size(-1)), yb.view(-1))
            optimizer.zero_grad()
            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            epoch_loss += loss.item() * xb.size(0)
            count += xb.size(0)

        avg_train = epoch_loss / max(1, count)
        avg_val = evaluate(model, val_loader, device, criterion)

        train_losses.append(avg_train)
        val_losses.append(avg_val)

        if avg_val < best_val:
            best_val = avg_val
            torch.save({
                "model_state_dict": model.state_dict(),
                "vocab": {"itos": vocab.itos},
                "args": vars(args)
            }, os.path.join(args.out_dir, "best.pt"))

        print(f"Epoch {epoch:03d} | train_loss={avg_train:.4f} | val_loss={avg_val:.4f} | val_ppl={perplexity(avg_val):.2f}")

    # Save final artifacts
    plot_path = os.path.join(args.out_dir, "loss_curve.png")
    title = f"Loss (val ppl={perplexity(val_losses[-1]):.2f})"
    save_plot(train_losses, val_losses, plot_path, title)

    with open(os.path.join(args.out_dir, "metrics.txt"), "w") as f:
        f.write(f"final_val_loss: {val_losses[-1]:.6f}\n")
        f.write(f"final_val_perplexity: {perplexity(val_losses[-1]):.6f}\n")

def add_experiment_presets(parser):
    group = parser.add_argument_group("Experiment presets")
    group.add_argument("--preset", type=str, default="bestfit", choices=["underfit", "overfit", "bestfit"],
                       help="Choose preset to demonstrate capacity/generalization.")
    return parser

def apply_preset(args):
    # Defaults already reasonable; modify by preset
    if args.preset == "underfit":
        args.embed_dim = 32
        args.hidden_size = 64
        args.num_layers = 1
        args.dropout = 0.0
        args.lr = 1e-3
        args.weight_decay = 0.0
        args.epochs = 5
        args.block_size = 64
        args.batch_size = 128
    elif args.preset == "overfit":
        args.embed_dim = 256
        args.hidden_size = 512
        args.num_layers = 2
        args.dropout = 0.0
        args.lr = 2e-3
        args.weight_decay = 0.0
        args.epochs = 15
        args.block_size = 128
        args.batch_size = 64
        # Also reduce training set size implicitly by taking a small prefix (set via --train_chars if desired)
        if args.train_chars is None:
            args.train_chars = 50000  # force tiny train set to encourage overfit
    elif args.preset == "bestfit":
        args.embed_dim = 128
        args.hidden_size = 256
        args.num_layers = 2
        args.dropout = 0.2
        args.lr = 1.5e-3
        args.weight_decay = 1e-4
        args.epochs = 10
        args.block_size = 128
        args.batch_size = 128
    return args

def maybe_truncate(text, n_chars):
    if n_chars is None:
        return text
    return text[:max(1, n_chars)]

def main():
    parser = argparse.ArgumentParser(description="Character-level LSTM Language Model (from scratch, PyTorch)")
    parser.add_argument("--data", type=str, required=True, help="Path to raw text dataset (single .txt).")
    parser.add_argument("--out_dir", type=str, required=True, help="Directory to save outputs.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--block_size", type=int, default=128, help="Sequence length.")
    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--hidden_size", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available.")
    parser.add_argument("--train_chars", type=int, default=None, help="Optionally truncate training text to first N chars.")
    add_experiment_presets(parser)

    args = parser.parse_args()
    args = apply_preset(args)

    # Re-read and maybe truncate training portion to trigger overfitting if needed
    full_text = read_text(args.data)
    train_text, val_text = train_val_split(full_text, val_ratio=args.val_ratio)
    if args.train_chars is not None:
        train_text = maybe_truncate(train_text, args.train_chars)
        # write temporary truncated file to keep downstream code simple
        tmp_path = os.path.join(args.out_dir, "_train_trunc.txt")
        os.makedirs(args.out_dir, exist_ok=True)
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(train_text + val_text)  # keep val at end; split again inside run()
        args.data = tmp_path

    run(args)

if __name__ == "__main__":
    main()
