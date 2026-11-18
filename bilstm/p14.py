from collections import Counter

import matplotlib.pyplot as plt
import torch
from datasets import load_dataset
from torch import nn, optim
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from torch.utils.data import DataLoader, Dataset

# Configuration
DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

VOCAB_SIZE = 10000
MAX_LENGTH = 200
EMBEDDING_DIM = 128
HIDDEN_DIM = 64
BATCH_SIZE = 64
EPOCHS = 5
LEARNING_RATE = 0.001

# Load IMDB dataset
dataset = load_dataset("stanfordnlp/imdb")

train_data = dataset["train"]
test_data = dataset["test"]


def tokenize(text):
    return text.lower().split()[:MAX_LENGTH]


# Build vocabulary using training data
counter = Counter()

for item in train_data:
    counter.update(tokenize(item["text"]))

vocab = {"<PAD>": 0, "<UNK>": 1}

for word, _ in counter.most_common(VOCAB_SIZE - 2):
    vocab[word] = len(vocab)


# Convert text into numerical sequences
def encode(text):
    tokens = tokenize(text)
    return torch.tensor([vocab.get(word, 1) for word in tokens], dtype=torch.long)


# Dataset class
class IMDBDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        return encode(item["text"]), torch.tensor(item["label"], dtype=torch.float32)


# Collate function for padding
def collate_fn(batch):
    sequences, labels = zip(*batch)

    lengths = torch.tensor([len(seq) for seq in sequences], dtype=torch.long)

    sequences = pad_sequence(sequences, batch_first=True, padding_value=0)

    return sequences, lengths, torch.stack(labels)


# DataLoaders
train_loader = DataLoader(
    IMDBDataset(train_data), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn
)

test_loader = DataLoader(
    IMDBDataset(test_data), batch_size=BATCH_SIZE, collate_fn=collate_fn
)


# BiLSTM Model
class SentimentBiLSTM(nn.Module):
    def __init__(self):
        super().__init__()

        self.embedding = nn.Embedding(len(vocab), EMBEDDING_DIM, padding_idx=0)

        self.lstm = nn.LSTM(
            EMBEDDING_DIM, HIDDEN_DIM, batch_first=True, bidirectional=True
        )

        self.dropout = nn.Dropout(0.3)

        # 2 * HIDDEN_DIM because of forward and backward LSTMs
        self.fc = nn.Linear(HIDDEN_DIM * 2, 1)

    def forward(self, x, lengths):
        embedded = self.embedding(x)

        packed = pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )

        _, (hidden, _) = self.lstm(packed)

        # Concatenate forward and backward final hidden states
        forward_hidden = hidden[-2]
        backward_hidden = hidden[-1]

        out = torch.cat((forward_hidden, backward_hidden), dim=1)

        out = self.dropout(out)

        return self.fc(out).squeeze(1)


model = SentimentBiLSTM().to(DEVICE)

criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)


# Training function
def train():
    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for inputs, lengths, labels in train_loader:
        inputs = inputs.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(inputs, lengths)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        predictions = (outputs >= 0).float()

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return total_loss / len(train_loader), correct / total


# Evaluation function
def evaluate():
    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, lengths, labels in test_loader:
            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(inputs, lengths)
            loss = criterion(outputs, labels)

            total_loss += loss.item()

            predictions = (outputs >= 0).float()
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return total_loss / len(test_loader), correct / total


# Training loop
train_losses, test_losses = [], []
train_accs, test_accs = [], []

for epoch in range(EPOCHS):
    train_loss, train_acc = train()
    test_loss, test_acc = evaluate()

    train_losses.append(train_loss)
    test_losses.append(test_loss)
    train_accs.append(train_acc)
    test_accs.append(test_acc)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Accuracy: {train_acc:.4f} "
        f"Test Loss: {test_loss:.4f} "
        f"Test Accuracy: {test_acc:.4f}"
    )

# Plot accuracy
plt.plot(train_accs, label="Training Accuracy")
plt.plot(test_accs, label="Testing Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("BiLSTM Accuracy")
plt.legend()
plt.savefig("BiLSTM_accuracy.png", dpi=150)
plt.show()

# Plot loss
plt.plot(train_losses, label="Training Loss")
plt.plot(test_losses, label="Testing Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("BiLSTM Loss")
plt.legend()
plt.savefig("BiLSTM_loss.png", dpi=150)
plt.show()
