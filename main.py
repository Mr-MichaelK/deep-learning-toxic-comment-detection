from src.train import validate_epoch
import argparse
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from datasets import Dataset

from src.data.loader import get_toxic_dataset, calculate_class_weights, TARGET_COLUMNS
from src.data.prep_gru import GRUTokenizer
from src.data.prep_bert import BERTPrep
from src.models.bigru import BiGRUClassifier
from src.models.bert_classifier import BERTClassifier
from src.utils.loss import get_loss_criterion
from src.train import run_training
from src.utils.device import get_optimal_device

def collate_gru(batch):
    # Process batch for GRU
    text_ids = torch.tensor([item['input_ids'] for item in batch])
    labels = torch.tensor([[item[col] for col in TARGET_COLUMNS] for item in batch], dtype=torch.float32)
    return {"text_ids": text_ids, "labels": labels}

def collate_bert(batch):
    # Process batch for BERT
    input_ids = torch.stack([torch.tensor(item['input_ids']) for item in batch])
    attention_mask = torch.stack([torch.tensor(item['attention_mask']) for item in batch])
    labels = torch.tensor([[item[col] for col in TARGET_COLUMNS] for item in batch], dtype=torch.float32)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

def main():
    parser = argparse.ArgumentParser(description="Toxic Comment Classification Training")
    parser.add_argument("--model", type=str, choices=["gru", "bert"], required=True, help="Model to train")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    args = parser.parse_args()

    print(f"--- Starting Pipeline for {args.model.upper()} ---")
    
    # 1. Load Data
    train_ds, val_ds, test_ds = get_toxic_dataset()
    
    # Calculate pos_weights for WeightedBCEWithLogitsLoss based on the training split
    pos_weights = calculate_class_weights(train_ds)
    criterion = get_loss_criterion(pos_weights)
    
    # 2. Prepare Model and Preprocessing
    if args.model == "gru":
        print("Preparing GRU Vocabulary...")
        tokenizer = GRUTokenizer(max_vocab_size=20000, max_length=128)
        
        train_texts = train_ds['comment_text']
        tokenizer.build_vocab(train_texts)
        
        def tokenize_gru(example):
            return {"input_ids": tokenizer.encode(example['comment_text'])}
            
        print("Tokenizing datasets...")
        train_ds = train_ds.map(tokenize_gru, batched=False)
        val_ds = val_ds.map(tokenize_gru, batched=False)
        test_ds = test_ds.map(tokenize_gru, batched=False)
        
        collate_fn = collate_gru
        model = BiGRUClassifier(vocab_size=tokenizer.vocab_size)
        # use a slightly higher learning rate for GRU compared to BERT
        lr = 1e-3 if args.lr == 2e-5 else args.lr

    elif args.model == "bert":
        print("Preparing BERT Tokenizer...")
        bert_prep = BERTPrep(max_length=128)
        
        def tokenize_bert(examples):
            # batched encode will return input_ids and attention_mask
            encodings = bert_prep.encode(examples['comment_text'])
            return {
                "input_ids": encodings['input_ids'].tolist(),
                "attention_mask": encodings['attention_mask'].tolist()
            }
            
        print("Tokenizing datasets...")
        train_ds = train_ds.map(tokenize_bert, batched=True, batch_size=args.batch_size)
        val_ds = val_ds.map(tokenize_bert, batched=True, batch_size=args.batch_size)
        test_ds = test_ds.map(tokenize_bert, batched=True, batch_size=args.batch_size)
        
        collate_fn = collate_bert
        model = BERTClassifier()
        lr = args.lr
        
    # 3. Create DataLoaders
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    
    # 4. Optimizer setup
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    
    # 5. Run Training
    print("Starting Training Engine...")
    trained_model = run_training(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        epochs=args.epochs
    )
    
    # 6. Save Model
    save_path = f"{args.model}_model.pt"
    torch.save(trained_model.state_dict(), save_path)
    print(f"Model saved to {save_path}")

    # save GRU vocab so inference.py can load it without rebuilding
    if args.model == "gru":
        tokenizer.save("gru_vocab.pkl")
        print("GRU vocabulary saved to gru_vocab.pkl")

    # 7. Final Test Evaluation
    print("\n--- Final Test Set Evaluation ---")
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    test_loss, test_f1, test_per_class = validate_epoch(trained_model, test_loader, criterion, get_optimal_device())
    
    print(f"Test Loss: {test_loss:.4f} | Test Macro F1: {test_f1:.4f}")
    print(f"Test Per-Class F1: {[round(x, 4) for x in test_per_class]}")
    
    # save results to a file for comparison
    results = {
        "model": args.model,
        "test_macro_f1": float(test_f1),  # convert to standard float
        "test_per_class_f1": [float(x) for x in test_per_class]  # convert list to floats
    }
    with open(f"{args.model}_results.json", "w") as f:
        import json
        json.dump(results, f)

if __name__ == "__main__":
    main()
