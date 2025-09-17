import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from models.lstm_model import LSTMClassifier

# Simple tokenization and vocabulary
def tokenize(text):
    return text.lower().split()

def build_vocab(texts):
    vocab = {'<PAD>': 0, '<UNK>': 1}
    for text in texts:
        for token in tokenize(text):
            if token not in vocab:
                vocab[token] = len(vocab)
    return vocab

def encode_text(text, vocab, max_len):
    tokens = tokenize(text)
    ids = [vocab.get(token, vocab['<UNK>']) for token in tokens]
    ids = ids[:max_len] + [vocab['<PAD>']] * (max_len - len(ids))
    return ids

class EmotionDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text_ids = torch.tensor(encode_text(self.texts[idx], self.vocab, self.max_len))
        label = torch.tensor(self.labels[idx])
        return text_ids, label

def main():
    df = pd.read_csv('data/emotions.csv')
    X = df['text'].values
    y = df['label'].values
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    vocab = build_vocab(X)
    max_len = 16

    X_train, X_val, y_train, y_val = train_test_split(X, y_enc, test_size=0.2, random_state=42)
    train_ds = EmotionDataset(X_train, y_train, vocab, max_len)
    val_ds = EmotionDataset(X_val, y_val, vocab, max_len)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=16)

    model = LSTMClassifier(len(vocab), 64, 128, len(le.classes_))
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(10):
        model.train()
        for texts, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(texts)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

    torch.save({'model': model.state_dict(),
                'vocab': vocab,
                'label_encoder': le,
                'max_len': max_len}, 'models/lstm_checkpoint.pth')
    print("Training finished and model saved at models/lstm_checkpoint.pth")

if __name__ == '__main__':
    main()