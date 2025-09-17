import torch
from models.lstm_model import LSTMClassifier
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from train import tokenize, build_vocab, encode_text, EmotionDataset
from torch.utils.data import DataLoader

def evaluate():
    checkpoint = torch.load('models/lstm_checkpoint.pth')
    vocab = checkpoint['vocab']
    le = checkpoint['label_encoder']
    max_len = checkpoint['max_len']

    df = pd.read_csv('data/emotions.csv')
    X = df['text'].values
    y = df['label'].values
    y_enc = le.transform(y)

    ds = EmotionDataset(X, y_enc, vocab, max_len)
    loader = DataLoader(ds, batch_size=16)

    model = LSTMClassifier(len(vocab), 64, 128, len(le.classes_))
    model.load_state_dict(checkpoint['model'])
    model.eval()

    correct = 0
    total = 0
    with torch.no_grad():
        for texts, labels in loader:
            outputs = model(texts)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    acc = correct / total
    print(f"Accuracy: {acc * 100:.2f}%")

if __name__ == "__main__":
    evaluate()