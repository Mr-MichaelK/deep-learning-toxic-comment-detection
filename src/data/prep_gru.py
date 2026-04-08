import os
import pickle
from collections import Counter
from typing import List, Dict
import torch
from tqdm import tqdm

class GRUTokenizer:
    def __init__(self, max_vocab_size: int = 20000, max_length: int = 128):
        self.max_vocab_size = max_vocab_size
        self.max_length = max_length
        self.word2idx = {"<PAD>": 0, "<UNK>": 1}
        self.idx2word = {0: "<PAD>", 1: "<UNK>"}
        self.vocab_size = 2

    def build_vocab(self, texts: List[str]):
        """
        Builds a word-level vocabulary using the top N most frequent words.
        """
        print(f"Building GRU vocabulary (size={self.max_vocab_size})...")
        counter = Counter()
        for text in tqdm(texts, desc="Counting words"):
            tokens = self._tokenize(text)
            counter.update(tokens)

        # Get the most common words
        most_common = counter.most_common(self.max_vocab_size - 2)
        for word, _ in most_common:
            if word not in self.word2idx:
                self.word2idx[word] = self.vocab_size
                self.idx2word[self.vocab_size] = word
                self.vocab_size += 1
        
        print(f"Vocabulary built. Final size: {self.vocab_size}")

    def _tokenize(self, text: str) -> List[str]:
        # Simple word-level tokenization: lowercase and split by whitespace
        return str(text).lower().split()

    def encode(self, text: str) -> List[int]:
        tokens = self._tokenize(text)
        # Numericalize and pad/truncate
        ids = [self.word2idx.get(token, self.word2idx["<UNK>"]) for token in tokens]
        
        # Padding/Truncation to fixed length
        if len(ids) > self.max_length:
            ids = ids[:self.max_length]
        else:
            ids = ids + [self.word2idx["<PAD>"]] * (self.max_length - len(ids))
            
        return ids

    def save(self, path: str):
        with open(path, 'wb') as f:
            pickle.dump({"word2idx": self.word2idx, "idx2word": self.idx2word}, f)

    def load(self, path: str):
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.word2idx = data["word2idx"]
            self.idx2word = data["idx2word"]
            self.vocab_size = len(self.word2idx)

if __name__ == "__main__":
    # Test script
    tokenizer = GRUTokenizer(max_vocab_size=20000, max_length=128)
    sample_texts = ["I love this project!", "This is a toxic comment", "Hello world from PyTorch"]
    tokenizer.build_vocab(sample_texts)
    encoded = tokenizer.encode("I love PyTorch")
    print(f"Encoded sample: {encoded[:10]}...")
    print(f"Decoded: {[tokenizer.idx2word[i] for i in encoded[:5]]}")
