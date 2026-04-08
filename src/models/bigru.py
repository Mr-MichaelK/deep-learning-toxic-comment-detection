import torch
import torch.nn as nn

class BiGRUClassifier(nn.Module):
    """
    Bi-Directional GRU architecture for multi-label text classification.
    """
    def __init__(self, vocab_size: int, embed_dim: int = 128, hidden_dim: int = 128, num_classes: int = 6, dropout_rate: float = 0.3):
        super(BiGRUClassifier, self).__init__()
        
        self.embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=embed_dim, padding_idx=0)
        
        # Bi-Directional GRU
        self.gru = nn.GRU(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )
        
        self.dropout = nn.Dropout(dropout_rate)
        
        # Linear layer mapping to num_classes
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        """
        # Embeddings: [batch_size, seq_len, embed_dim]
        embedded = self.embedding(x)
        
        # GRU outputs: [batch_size, seq_len, hidden_dim * 2]
        rnn_out, _ = self.gru(embedded)
        
        # Global Max Pooling over the sequence dimension (dim=1)
        pooled, _ = torch.max(rnn_out, dim=1)
        
        # Dropout
        dropped = self.dropout(pooled)
        
        # Final logits: [batch_size, num_classes]
        logits = self.fc(dropped)
        
        return logits

def test_bigru():
    model = BiGRUClassifier(vocab_size=20000)
    dummy_input = torch.randint(0, 20000, (4, 128))
    output = model(dummy_input)
    print(f"Bi-GRU Output Shape: {output.shape}")

if __name__ == "__main__":
    test_bigru()
