import torch
import torch.nn as nn
from transformers import BertModel

class BERTClassifier(nn.Module):
    """
    BERT architecture for multi-label text classification.
    Input -> BERT-base -> Pooler Output -> Dropout -> Linear (6 units)
    """
    def __init__(self, model_name: str = 'bert-base-uncased', num_classes: int = 6, dropout_rate: float = 0.3):
        super(BERTClassifier, self).__init__()
        
        # Load pre-trained BERT model
        self.bert = BertModel.from_pretrained(model_name)
        
        self.dropout = nn.Dropout(dropout_rate)
        
        # Linear layer mapping hidden state (768 for bert-base) to num_classes
        self.fc = nn.Linear(self.bert.config.hidden_size, num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        input_ids: [batch_size, seq_len]
        attention_mask: [batch_size, seq_len]
        """
        # Pass inputs to BERT
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # We use the pooler output (representation of the [CLS] token)
        # pooler_output: [batch_size, hidden_size]
        pooled_output = outputs.pooler_output
        
        # Dropout
        dropped = self.dropout(pooled_output)
        
        # Final logits: [batch_size, num_classes]
        logits = self.fc(dropped)
        
        return logits

def test_bert_classifier():
    model = BERTClassifier()
    # Simulated batch: 2 samples, sequence length 128
    dummy_input_ids = torch.randint(0, 30522, (2, 128))
    dummy_attention_mask = torch.ones((2, 128))
    
    output = model(dummy_input_ids, dummy_attention_mask)
    print(f"BERT Classifier Output Shape: {output.shape}")

if __name__ == "__main__":
    test_bert_classifier()
