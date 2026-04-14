"""
inference.py - Side-by-side toxicity analysis from Bi-GRU and BERT models.

Usage:
    python3 inference.py

Pre-requisites:
    - gru_model.pt and bert_model.pt must exist in the project root.
    - If gru_vocab.pkl exists (saved during training), it will be loaded.
      Otherwise, the script will rebuild the vocab from the dataset (slower, ~30s).
"""
import os
import sys
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from src.models.bigru import BiGRUClassifier
from src.models.bert_classifier import BERTClassifier
from src.data.prep_gru import GRUTokenizer
from src.data.prep_bert import BERTPrep
from src.data.loader import TARGET_COLUMNS

MAX_LEN = 128
VOCAB_SIZE = 20000
GRU_MODEL_PATH = "gru_model.pt"
BERT_MODEL_PATH = "bert_model.pt"
GRU_VOCAB_PATH = "gru_vocab.pkl"   # saved during training

CATEGORY_LABELS = ["Toxic", "Severe Toxic", "Obscene", "Threat", "Insult", "Identity Hate"]

def get_device():
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def rebuild_vocab_from_dataset(tokenizer: GRUTokenizer):
    """Rebuild vocabulary from the Hugging Face dataset as a fallback."""
    print("No saved vocab found. Rebuilding from dataset...")
    from datasets import load_dataset
    try:
        ds = load_dataset("tasksource/jigsaw_toxicity", split="train")
    except Exception:
        ds = load_dataset("google/jigsaw_toxicity_pred", split="train")
    texts = ds["comment_text"]
    tokenizer.build_vocab(texts)
    # save for future runs
    tokenizer.save(GRU_VOCAB_PATH)
    print(f"SUCCESS: Vocab saved to {GRU_VOCAB_PATH} for faster future loads.")


def load_all_models(device: torch.device):
    print(f"\nLoading models on device: {device}")
    
    gru_tokenizer = GRUTokenizer(max_vocab_size=VOCAB_SIZE, max_length=MAX_LEN)
    
    if os.path.exists(GRU_VOCAB_PATH):
        print(f"📖 Loading GRU vocabulary from {GRU_VOCAB_PATH}...")
        gru_tokenizer.load(GRU_VOCAB_PATH)
    else:
        rebuild_vocab_from_dataset(gru_tokenizer)

    gru_model = BiGRUClassifier(vocab_size=gru_tokenizer.vocab_size)
    gru_model.load_state_dict(torch.load(GRU_MODEL_PATH, map_location=device))
    gru_model = gru_model.to(device)
    gru_model.eval()
    print(f"SUCCESS: Bi-GRU loaded  ({sum(p.numel() for p in gru_model.parameters()):,} params)")

    bert_prep = BERTPrep(max_length=MAX_LEN)
    print("Fetching BERT config (570 bytes)...")
    bert_model = BERTClassifier()
    bert_model.load_state_dict(torch.load(BERT_MODEL_PATH, map_location=device))
    bert_model = bert_model.to(device)
    bert_model.eval()
    print(f"SUCCESS: BERT loaded    ({sum(p.numel() for p in bert_model.parameters()):,} params)")

    return (gru_model, gru_tokenizer), (bert_model, bert_prep)


def run_inference(text: str, models, device: torch.device):
    (gru_model, gru_tokenizer), (bert_model, bert_prep) = models

    with torch.no_grad():
        # GRU inference
        gru_ids = torch.tensor([gru_tokenizer.encode(text)]).to(device)
        gru_logits = gru_model(gru_ids)
        gru_probs = torch.sigmoid(gru_logits).cpu().numpy()[0]

        # BERT inference
        enc = bert_prep.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        bert_logits = bert_model(input_ids, attention_mask)
        bert_probs = torch.sigmoid(bert_logits).cpu().numpy()[0]

    return gru_probs, bert_probs


def display_results(text: str, gru_probs, bert_probs):
    """print a side-by-side probability table"""
    width = 58
    print("\n" + "═" * width)
    print(f"  📝  TEXT: \"{text[:48]}{'...' if len(text) > 48 else ''}\"")
    print("═" * width)
    print(f"  {'Category':<16} │ {'Bi-GRU':>10} │ {'BERT':>10} │ {'Winner':>8}")
    print("  " + "─" * (width - 2))

    gru_any = False
    bert_any = False

    for i, label in enumerate(CATEGORY_LABELS):
        gp = gru_probs[i]
        bp = bert_probs[i]
        winner = "BERT 🏆" if bp > gp else ("GRU 🏆" if gp > bp else "  Tie ")
        flag = "⚠️ " if (gp > 0.5 or bp > 0.5) else "   "
        print(f"  {flag}{label:<14} │ {gp:>9.1%} │ {bp:>9.1%} │ {winner:>8}")
        if gp > 0.5: gru_any = True
        if bp > 0.5: bert_any = True

    print("  " + "─" * (width - 2))
    gru_verdict = "⚠️  LIKELY TOXIC" if gru_any else "✅  LIKELY SAFE"
    bert_verdict = "⚠️  LIKELY TOXIC" if bert_any else "✅  LIKELY SAFE"
    print(f"  {'VERDICT':<16} │ {gru_verdict:>10} │ {bert_verdict:>10}")
    print("═" * width)


def main():
    device = get_device()
    models = load_all_models(device)

    print("\n" + "─" * 58)
    print("  🧪  Toxic Comment Classifier — Bi-GRU vs BERT")
    print("  Type a comment and press Enter. Type 'q' to quit.")
    print("─" * 58)

    while True:
        try:
            text = input("\n  > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Exiting. Goodbye!")
            break

        if text.lower() in ("q", "quit", "exit"):
            print("  Exiting. Goodbye!")
            break

        if not text:
            continue

        gru_probs, bert_probs = run_inference(text, models, device)
        display_results(text, gru_probs, bert_probs)


if __name__ == "__main__":
    main()
