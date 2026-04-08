import torch
from torchmetrics.classification import MultilabelF1Score

class ToxicityMetrics:
    def __init__(self, num_classes: int = 6, device: torch.device = torch.device('cpu')):
        """
        Initializes the F1 Score metric as per project requirements (Macro F1-score).
        """
        self.num_classes = num_classes
        self.device = device
        
        # We need macro F1 as per the baseline comparison logic
        self.macro_f1 = MultilabelF1Score(
            num_labels=num_classes, 
            average='macro'
        ).to(device)
        
        # We also might want per-class F1 for detailed evaluation
        self.per_class_f1 = MultilabelF1Score(
            num_labels=num_classes, 
            average='none'
        ).to(device)

    def update(self, preds: torch.Tensor, target: torch.Tensor):
        """
        Updates the metric state.
        preds: Raw logits from the model [batch_size, num_classes]
        target: Ground truth [batch_size, num_classes]
        """
        # torchmetrics expects probabilities or logits for preds and binary int for target
        self.macro_f1.update(preds, target.long())
        self.per_class_f1.update(preds, target.long())

    def compute(self):
        """
        Computes and returns the accumulated macro F1 and per-class F1.
        """
        macro = self.macro_f1.compute().item()
        per_class = self.per_class_f1.compute().tolist()
        return macro, per_class

    def reset(self):
        """
        Resets the metric state.
        """
        self.macro_f1.reset()
        self.per_class_f1.reset()

if __name__ == "__main__":
    # Test script
    metrics = ToxicityMetrics()
    # Dummy logits
    dummy_preds = torch.randn(10, 6)
    # Dummy targets (binary)
    dummy_targets = torch.randint(0, 2, (10, 6))
    
    metrics.update(dummy_preds, dummy_targets)
    macro, per_class = metrics.compute()
    
    print(f"Macro F1: {macro:.4f}")
    print(f"Per-Class F1: {per_class}")
