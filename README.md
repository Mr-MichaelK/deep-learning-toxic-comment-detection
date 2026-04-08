# Multi-Label Toxic Comment Classification

## Project Overview
A comparative study evaluating the performance gap between "classic" Recurrent Neural Networks (Bi-GRU) and modern Transformer architectures (BERT) on multi-label toxicity detection.

## Key Constraints & Rubric
- **Metric:** Macro F1-score per class.
- **Handling Imbalance:** Weighted Cross-Entropy Loss is mandatory.
- **Fair Comparison:** Fixed random seeds; identical train/val/test splits.
- **Hardware:** Local Bi-GRU training on MacBook Air M4 (MPS); BERT fine-tuning on Google Colab (T4/L4).

## Tech Stack
- **Framework:** PyTorch
- **Hardware Acceleration:** MPS (Metal Performance Shaders) / CUDA
- **Dataset:** Jigsaw Toxic Comment Classification (Hugging Face)
- **Architectures:** Bi-Directional GRU, bert-base-uncased