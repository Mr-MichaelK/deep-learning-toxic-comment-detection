import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from .utils.device import get_optimal_device
from .utils.metrics import ToxicityMetrics

def train_epoch(model: nn.Module, dataloader: DataLoader, criterion: nn.Module, optimizer: torch.optim.Optimizer, device: torch.device):
    """
    Core training loop for one epoch.
    """
    model.train()
    total_loss = 0.0
    metrics = ToxicityMetrics(num_classes=6, device=device)
    
    # Use tqdm for a clear progress bar
    progress_bar = tqdm(dataloader, desc="Training")
    
    for batch in progress_bar:
        # Move data to the optimal device
        if "input_ids" in batch:
            # BERT inputs
            inputs = {"input_ids": batch["input_ids"].to(device), "attention_mask": batch["attention_mask"].to(device)}
            targets = batch["labels"].to(device)
            logits = model(**inputs)
        else:
            # GRU inputs
            inputs = batch["text_ids"].to(device)
            targets = batch["labels"].to(device)
            logits = model(inputs)
        
        loss = criterion(logits, targets)
        
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping per Deep Learning skills guidelines
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        total_loss += loss.item()
        metrics.update(logits, targets)
        
        progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})
    
    avg_loss = total_loss / len(dataloader)
    macro_f1, per_class_f1 = metrics.compute()
    
    return avg_loss, macro_f1, per_class_f1

def validate_epoch(model: nn.Module, dataloader: DataLoader, criterion: nn.Module, device: torch.device):
    """
    Core validation loop.
    """
    model.eval()
    total_loss = 0.0
    metrics = ToxicityMetrics(num_classes=6, device=device)
    
    progress_bar = tqdm(dataloader, desc="Validating")
    
    with torch.no_grad():
        for batch in progress_bar:
            if "input_ids" in batch:
                inputs = {"input_ids": batch["input_ids"].to(device), "attention_mask": batch["attention_mask"].to(device)}
                targets = batch["labels"].to(device)
                logits = model(**inputs)
            else:
                inputs = batch["text_ids"].to(device)
                targets = batch["labels"].to(device)
                logits = model(inputs)
            
            loss = criterion(logits, targets)
            total_loss += loss.item()
            metrics.update(logits, targets)
            
            progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})
            
    avg_loss = total_loss / len(dataloader)
    macro_f1, per_class_f1 = metrics.compute()
    
    return avg_loss, macro_f1, per_class_f1

def run_training(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, criterion: nn.Module, optimizer: torch.optim.Optimizer, epochs: int):
    """
    Orchestrates the training and validation epochs.
    """
    device = get_optimal_device()
    model = model.to(device)
    criterion = criterion.to(device)
    
    # We could implement learning rate scheduling here later if needed
    
    for epoch in range(epochs):
        print(f"\n--- Epoch {epoch+1}/{epochs} ---")
        
        train_loss, train_f1, _ = train_epoch(model, train_loader, criterion, optimizer, device)
        print(f"Train Loss: {train_loss:.4f} | Train Macro F1: {train_f1:.4f}")
        
        val_loss, val_f1, val_per_class = validate_epoch(model, val_loader, criterion, device)
        print(f"Val Loss: {val_loss:.4f} | Val Macro F1: {val_f1:.4f}")
        print(f"Val Per-Class F1: {[round(x, 4) for x in val_per_class]}")

    print("\nTraining Complete!")
    return model
