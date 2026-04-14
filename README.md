# Multi-Label Toxic Comment Classification

## Project Overview
A comparative study evaluating the performance gap between "classic" Recurrent Neural Networks (Bi-GRU) and modern Transformer architectures (BERT) on multi-label toxicity detection.

## Tech Stack
- **Framework:** PyTorch
- **Hardware Acceleration:** MPS (Metal Performance Shaders) / CUDA
- **Dataset:** Jigsaw Toxic Comment Classification (Hugging Face)
- **Architectures:** Bi-Directional GRU, `bert-base-uncased`

---

## Environment Setup

### 1. Dependencies
Before running the project, ensure you have the following libraries installed:
```bash
pip install torch torchvision torchaudio transformers datasets tqdm pandas matplotlib numpy
```

### 2. File Structure Requirements

For the inference and plotting scripts to function, the following files must be in the **root directory**:
- `gru_model.pt` & `bert_model.pt`: The trained model weights.
- `gru_vocab.pkl`: Generated during GRU training.
- `gru_logs.txt` & `bert_logs.txt`: Manual Action Required. You must copy the terminal output of your training sessions and paste them into these files. The `generate_visuals.py` script parses these to create the training dynamics plots.

---

## Reproduction Guide

### 1. Training the Models

#### Option A: Bi-GRU (Local or Colab)

The Bi-GRU is lightweight and can be trained locally on a MacBook (using MPS) or on Google Colab.
```bash
# Optimal training: 2 epochs
python3 main.py --model gru --epochs 2 --batch_size 64 --lr 1e-3
```

#### Option B: BERT (Google Colab Recommended)

Due to BERT's computational requirements, use a T4 GPU on Colab.
1. Upload the src/ folder and main.py to Colab.
2. Run:
```bash
# Optimal training: 1 epoch
python3 main.py --model bert --epochs 1 --batch_size 32 --lr 2e-5
```

### 2. Running Inference (The Demo)

To run the interactive side-by-side comparison between the two models:
```bash
python3 inference.py
```

### 3. Generating Visuals

To regenerate the performance comparison and training loss plots found in the report:
1. Ensure your gru_logs.txt and bert_logs.txt contain the terminal output from training.
2. Run:
```bash
python3 generate_visuals.py
```

Outputs will be saved to the visuals/ folder.