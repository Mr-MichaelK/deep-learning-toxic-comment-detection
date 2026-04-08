import os
import torch
import pandas as pd
from datasets import load_dataset
from typing import Tuple

# Standard configuration
SEED = 42
TARGET_COLUMNS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]

def get_toxic_dataset(split_ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1)):
    """
    Loads the Jigsaw dataset and returns train, val, and test splits.
    Standardizes on the 80/10/10 split as per ARCHITECTURE.md.
    """
    print("Loading Jigsaw dataset...")
    try:
        # Using tasksource mirror for direct download/access
        dataset = load_dataset("tasksource/jigsaw_toxicity", trust_remote_code=True)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        raise e
    
    # Check if 'train' exists (it usually does), otherwise use 'test' or combine
    split_name = 'train' if 'train' in dataset else list(dataset.keys())[0]
    full_ds = dataset[split_name]
    
    # Shuffle and split
    ds = full_ds.shuffle(seed=SEED)
    
    total_len = len(ds)
    train_size = int(split_ratios[0] * total_len)
    val_size = int(split_ratios[1] * total_len)
    
    train_ds = ds.select(range(train_size))
    val_ds = ds.select(range(train_size, train_size + val_size))
    test_ds = ds.select(range(train_size + val_size, total_len))
    
    print(f"Splits created: Train={len(train_ds)}, Val={len(val_ds)}, Test={len(test_ds)}")
    return train_ds, val_ds, test_ds

def calculate_class_weights(dataset) -> torch.Tensor:
    """
    Calculates weights for WeightedBCEWithLogitsLoss to handle class imbalance.
    Weights are calculated as: pos_weight = (num_neg_samples / num_pos_samples)
    """
    print("Calculating class weights (pos_weight) for imbalance handling...")
    df = dataset.to_pandas()
    labels = df[TARGET_COLUMNS].values
    
    num_pos = labels.sum(axis=0)
    num_neg = len(labels) - num_pos
    
    # pos_weight = neg / pos
    # We add a small epsilon to avoid division by zero
    weights = num_neg / (num_pos + 1e-6)
    
    return torch.tensor(weights, dtype=torch.float32)

if __name__ == "__main__":
    # Smoke test execution
    try:
        train, val, test = get_toxic_dataset()
        weights = calculate_class_weights(train)
        print(f"Calculated pos_weights: {weights}")
    except Exception as e:
        print(f"Dataset loading test failed: {e}")
