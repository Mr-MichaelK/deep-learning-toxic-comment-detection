import torch
import torch.nn as nn

class WeightedBCEWithLogitsLoss(nn.Module):
    """
    Standard BCEWithLogitsLoss with support for per-class weights (pos_weight)
    to handle class imbalance in multi-label classification.
    """
    def __init__(self, pos_weight: torch.Tensor):
        super(WeightedBCEWithLogitsLoss, self).__init__()
        # Ensure pos_weight is a tensor
        if not isinstance(pos_weight, torch.Tensor):
            pos_weight = torch.tensor(pos_weight, dtype=torch.float32)
        
        self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor):
        """
        Forward pass for the loss function.
        - logits: [batch_size, num_classes] (from the model, WITHOUT sigmoid)
        - targets: [batch_size, num_classes] (binary targets)
        """
        return self.loss_fn(logits, targets)

def get_loss_criterion(pos_weight: torch.Tensor):
    """
    Factory function to return the loss criterion.
    """
    return WeightedBCEWithLogitsLoss(pos_weight=pos_weight)
