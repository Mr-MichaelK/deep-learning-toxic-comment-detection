import torch
import torch.nn as nn
from transformers import BertModel, BertConfig

class BERTClassifier(nn.Module):
    """
    BERT architecture for multi-label text classification.
    Input -> BERT-base -> Pooler Output -> Dropout -> Linear (6 units)
    """
    def __init__(self, model_name: str = 'bert-base-uncased', num_classes: int = 6, dropout_rate: float = 0.3):
        super(BERTClassifier, self).__init__()

        print(f"Loading PRE-TRAINED weights for {model_name}...")
        self.bert = BertModel.from_pretrained(model_name)

        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(self.bert.config.hidden_size, num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        input_ids: [batch_size, seq_len]
        attention_mask: [batch_size, seq_len]
        """
        # pass inputs to BERT
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # use the pooler output
        # pooler_output: [batch_size, hidden_size]
        pooled_output = outputs.pooler_output
        
        # dropout
        dropped = self.dropout(pooled_output)
        
        # final logits: [batch_size, num_classes]
        logits = self.fc(dropped)
        
        return logits

def test_bert_classifier():
    model = BERTClassifier()
    # simulate batch of 2 samples, sequence length 128
    dummy_input_ids = torch.randint(0, 30522, (2, 128))
    dummy_attention_mask = torch.ones((2, 128))
    
    output = model(dummy_input_ids, dummy_attention_mask)
    print(f"BERT Classifier Output Shape: {output.shape}")

if __name__ == "__main__":
    test_bert_classifier()
