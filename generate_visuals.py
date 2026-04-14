"""
generate_visuals.py - Generates 3 comparison plots for the Bi-GRU vs BERT study.

Usage:
    python3 generate_visuals.py

Outputs:
    - visuals/01_per_class_f1.png   — Grouped bar chart: per-class F1
    - visuals/02_macro_f1_summary.png — Summary bar chart: macro F1
    - visuals/03_training_dynamics.png — Val Loss line plot across epochs

Data sources:
    - gru_results.json / bert_results.json
    - gru_logs.txt / bert_logs.txt (for val_loss history)
"""

import json
import re
import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


os.makedirs("visuals", exist_ok=True)

GRU_COLOR  = "#5B8CFF"   # cool blue for Bi-GRU (baseline)
BERT_COLOR = "#FF6B6B"   # warm coral for BERT (final model)
BG_COLOR   = "#0F1117"
CARD_COLOR = "#1C1F2E"
TEXT_COLOR = "#E8EAF6"
GRID_COLOR = "#2A2D3E"

CATEGORY_LABELS = ["Toxic", "Severe\nToxic", "Obscene", "Threat", "Insult", "Identity\nHate"]

plt.rcParams.update({
    "figure.facecolor":  BG_COLOR,
    "axes.facecolor":    CARD_COLOR,
    "axes.edgecolor":    GRID_COLOR,
    "axes.labelcolor":   TEXT_COLOR,
    "axes.titlecolor":   TEXT_COLOR,
    "xtick.color":       TEXT_COLOR,
    "ytick.color":       TEXT_COLOR,
    "grid.color":        GRID_COLOR,
    "grid.linestyle":    "--",
    "grid.alpha":        0.5,
    "text.color":        TEXT_COLOR,
    "font.family":       "DejaVu Sans",
    "legend.facecolor":  CARD_COLOR,
    "legend.edgecolor":  GRID_COLOR,
    "legend.labelcolor": TEXT_COLOR,
})

def load_results():
    with open("gru_results.json") as f:
        gru = json.load(f)
    with open("bert_results.json") as f:
        bert = json.load(f)
    return gru, bert


def parse_val_loss(log_path: str):
    """Extracts val_loss per epoch from training log file."""
    losses = []
    with open(log_path) as f:
        for line in f:
            m = re.search(r"Val Loss:\s*([\d.]+)", line)
            if m:
                losses.append(float(m.group(1)))
    return losses


# Plot 1: Per-Class F1 Comparison (Grouped Bar Chart)
def plot_per_class_f1(gru_results, bert_results):
    gru_f1  = gru_results["test_per_class_f1"]
    bert_f1 = bert_results["test_per_class_f1"]
    n = len(CATEGORY_LABELS)
    x = np.arange(n)
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor(BG_COLOR)

    bars_gru  = ax.bar(x - width/2, gru_f1,  width, color=GRU_COLOR,  label="Bi-GRU", 
                        zorder=3, alpha=0.9, edgecolor="white", linewidth=0.5)
    bars_bert = ax.bar(x + width/2, bert_f1, width, color=BERT_COLOR, label="BERT-base",
                        zorder=3, alpha=0.9, edgecolor="white", linewidth=0.5)

    # Value labels on top of each bar
    for bar in bars_gru:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8.5, color=GRU_COLOR, fontweight="bold")
    for bar in bars_bert:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8.5, color=BERT_COLOR, fontweight="bold")

    ax.set_title("Per-Class F1 Score: Bi-GRU vs BERT-base\n(Jigsaw Toxic Comment Classification — Test Set)",
                 fontsize=14, fontweight="bold", pad=16)
    ax.set_ylabel("F1 Score", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(CATEGORY_LABELS, fontsize=11)
    ax.set_ylim(0, 1.0)
    ax.yaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(fontsize=11, loc="upper right")

    # Annotation for BERT improvement on Identity Hate
    ax.annotate("BERT +30pp\non Identity Hate",
                xy=(5 + width/2, bert_f1[5]),
                xytext=(4.3, 0.72),
                arrowprops=dict(arrowstyle="->", color="#FFD700", lw=1.5),
                color="#FFD700", fontsize=9, fontweight="bold")

    plt.tight_layout()
    path = "visuals/01_per_class_f1.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Saved: {path}")


# Plot 2: Macro vs Weighted F1 Summary (Executive Summary)
def plot_macro_f1_summary(gru_results, bert_results):
    gru_macro  = gru_results["test_macro_f1"]
    bert_macro = bert_results["test_macro_f1"]
    delta      = bert_macro - gru_macro

    fig, ax = plt.subplots(figsize=(7, 5))
    fig.patch.set_facecolor(BG_COLOR)

    models = ["Bi-GRU\n(Baseline)", "BERT-base\n(Fine-tuned)"]
    scores = [gru_macro, bert_macro]
    colors = [GRU_COLOR, BERT_COLOR]

    bars = ax.bar(models, scores, color=colors, width=0.45, zorder=3,
                   edgecolor="white", linewidth=0.8, alpha=0.92)

    for bar, score in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008,
                f"{score:.4f}", ha="center", va="bottom", fontsize=14,
                fontweight="bold", color=TEXT_COLOR)

    # Delta annotation
    ax.annotate(
        f"+{delta:.4f} Macro F1\n({delta/gru_macro*100:.1f}% improvement)",
        xy=(1, bert_macro), xytext=(1.22, (gru_macro + bert_macro) / 2),
        arrowprops=dict(arrowstyle="-[", color="#FFD700", lw=2),
        color="#FFD700", fontsize=10, fontweight="bold", va="center"
    )

    ax.set_title("Executive Summary: Macro F1 Score Comparison\n(Test Set — Fixed 80/10/10 Split, Seed 42)",
                 fontsize=13, fontweight="bold", pad=14)
    ax.set_ylabel("Macro F1 Score", fontsize=11)
    ax.set_ylim(0, 0.85)
    ax.yaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)

    plt.tight_layout()
    path = "visuals/02_macro_f1_summary.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Saved: {path}")


# Plot 3: Training Dynamics: Validation Loss Across Epochs
def plot_training_dynamics():
    gru_val_loss  = parse_val_loss("gru_logs.txt")
    bert_val_loss = parse_val_loss("bert_logs.txt")

    gru_epochs  = list(range(1, len(gru_val_loss) + 1))
    bert_epochs = list(range(1, len(bert_val_loss) + 1))

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor(BG_COLOR)

    ax.plot(gru_epochs, gru_val_loss, color=GRU_COLOR,   marker="o", lw=2.2, markersize=7,
            label="Bi-GRU Validation Loss", zorder=3)
    ax.plot(bert_epochs, bert_val_loss, color=BERT_COLOR, marker="s", lw=2.2, markersize=7,
            label="BERT Validation Loss", zorder=3)

    # Highlight best epoch for each model
    gru_best_epoch  = gru_val_loss.index(min(gru_val_loss))
    bert_best_epoch = bert_val_loss.index(min(bert_val_loss))

    ax.annotate(f"Best GRU\nEpoch {gru_best_epoch+1}\n({min(gru_val_loss):.4f})",
                xy=(gru_epochs[gru_best_epoch], min(gru_val_loss)),
                xytext=(gru_epochs[gru_best_epoch] + 0.3, min(gru_val_loss) + 0.04),
                arrowprops=dict(arrowstyle="->", color=GRU_COLOR, lw=1.5),
                color=GRU_COLOR, fontsize=8.5, fontweight="bold")

    ax.annotate(f"Best BERT\nEpoch {bert_best_epoch+1}\n({min(bert_val_loss):.4f})",
                xy=(bert_epochs[bert_best_epoch], min(bert_val_loss)),
                xytext=(bert_best_epoch + 0.1, min(bert_val_loss) - 0.08),
                arrowprops=dict(arrowstyle="->", color=BERT_COLOR, lw=1.5),
                color=BERT_COLOR, fontsize=8.5, fontweight="bold")

    # Shade overfitting region for GRU (val loss rising)
    if len(gru_val_loss) > gru_best_epoch + 1:
        ax.axvspan(gru_epochs[gru_best_epoch], gru_epochs[-1],
                   alpha=0.07, color=GRU_COLOR, label="GRU overfitting region")

    ax.set_title("Training Dynamics: Validation Loss Across Epochs\n(Justification for Early Stopping)",
                 fontsize=13, fontweight="bold", pad=14)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Validation Loss", fontsize=11)
    ax.set_xticks(sorted(set(gru_epochs + bert_epochs)))
    ax.yaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(fontsize=10)

    plt.tight_layout()
    path = "visuals/03_training_dynamics.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Saved: {path}")

if __name__ == "__main__":
    print("Generating Visuals...")
    gru_results, bert_results = load_results()

    plot_per_class_f1(gru_results, bert_results)
    plot_macro_f1_summary(gru_results, bert_results)
    plot_training_dynamics()

    print("\nSUCCESS: All 3 plots saved to the visuals/ folder.")
