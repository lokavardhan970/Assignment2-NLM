
# Neural Language Model Training (PyTorch) — From Scratch

This repo contains a minimal **character-level LSTM language model** implemented from scratch in PyTorch to satisfy the assignment requirements:

- Single-file training script: `train_lm.py`
- **Plots**: training vs. validation loss curves
- **Metric**: validation **perplexity**
- **Experiments**: `--preset` flag for **underfit**, **overfit**, and **bestfit**
- Reproducible with fixed seeds
- No pretrained models or high-level LM libraries

> **Use only the provided dataset** (a single `.txt` file).

## Quick Start (Colab/Kaggle/Local)

1. Put your dataset text file at `data/dataset.txt` (or any path).  
2. Install requirements (PyTorch + matplotlib). In Colab/Kaggle you already have them.

```bash
python train_lm.py --data data/dataset.txt --out_dir runs/underfit --preset underfit
python train_lm.py --data data/dataset.txt --out_dir runs/overfit --preset overfit
python train_lm.py --data data/dataset.txt --out_dir runs/best --preset bestfit
```

Each run saves:
- `best.pt` (model checkpoint)
- `loss_curve.png`
- `metrics.txt` (final validation loss & perplexity)
- `config.json`

## Arguments

Key flags (see `--help` for all):

- `--data`: path to raw text file (required)
- `--out_dir`: directory for outputs (required)
- `--preset {underfit,overfit,bestfit}`: sets model size/regularization/epochs
- `--block_size`: sequence length (default 128)
- `--batch_size`: batch size (default 128)
- `--train_chars`: truncate training chars (used in `overfit` by default to encourage memorization)

## Demonstrating Underfit/Overfit/Best Fit

- **Underfit**: tiny model, few epochs → high bias; val loss remains high.
- **Overfit**: large model, small training subset (`--train_chars 50000`), no regularization → training loss ↓↓ but val loss ↑.
- **Best Fit**: moderate model with dropout + weight decay; best validation perplexity.

## Reproducibility

- Uses `--seed 42`
- Disables cuDNN nondeterminism

## Inference (Sampling)

For brevity, this repo focuses on training & evaluation. To sample text, load `best.pt`, keep the `CharVocab` mapping, and autoregressively sample next-char with softmax.

## License

MIT
