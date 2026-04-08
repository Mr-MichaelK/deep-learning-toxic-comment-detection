import torch
from typing import List

def get_optimal_device() -> torch.device:
    """
    Returns the most optimal training device available following the constraints:
    1. mps (Metal for local M4 training)
    2. cuda (For Google Colab)
    3. cpu (Fallback)
    """
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        print("Device selected: MPS (Metal Performance Shaders)")
        return torch.device("mps")
    elif torch.cuda.is_available():
        print("Device selected: CUDA")
        return torch.device("cuda")
    else:
        print("Device selected: CPU (Fallback)")
        return torch.device("cpu")

if __name__ == "__main__":
    device = get_optimal_device()
    print(f"Optimal device: {device}")
