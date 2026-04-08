from transformers import BertTokenizerFast
import torch

class BERTPrep:
    def __init__(self, model_name: str = 'bert-base-uncased', max_length: int = 128):
        self.tokenizer = BertTokenizerFast.from_pretrained(model_name)
        self.max_length = max_length

    def encode(self, texts: list):
        """
        Tokenizes and encodes texts for BERT.
        Returns input_ids and attention_mask as tensors.
        """
        encodings = self.tokenizer(
            texts,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
        return encodings

if __name__ == "__main__":
    # Test script
    prep = BERTPrep(max_length=128)
    sample = ["This is a test comment for BERT."]
    encoded = prep.encode(sample)
    print(f"Input IDs shape: {encoded['input_ids'].shape}")
    print(f"Attention Mask shape: {encoded['attention_mask'].shape}")
