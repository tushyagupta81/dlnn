import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
EPOCHS = 40
BATCH_SIZE = 64
LEARNING_RATE = 0.001

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(1)

# Load and split the handwritten digits dataset.
digits = load_digits()
X = digits.data.astype(np.float32)
y = digits.target.astype(np.int64)

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=SEED, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp
)

# Fit scaler only on training data to prevent data leakage.
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train).astype(np.float32)
X_val = scaler.transform(X_val).astype(np.float32)
X_test = scaler.transform(X_test).astype(np.float32)


def loader(X, y, shuffle=False):
    ds = TensorDataset(torch.tensor(X), torch.tensor(y))
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)


train_loader = loader(X_train, y_train, shuffle=True)
train_eval_loader = loader(X_train, y_train)
val_loader = loader(X_val, y_val)
test_loader = loader(X_test, y_test)


class NeuralNetwork(nn.Module):
    def __init__(self, use_dropout=False, use_batchnorm=False, p=0.30):
        super().__init__()
        layers = []
        in_features = 64
        for out_features in (128, 64):
            layers.append(nn.Linear(in_features, out_features))
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(out_features))
            layers.append(nn.ReLU())
            if use_dropout:
                layers.append(nn.Dropout(p))
            in_features = out_features
        layers.append(nn.Linear(in_features, 10))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


def evaluate(model, data_loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for xb, yb in data_loader:
            logits = model(xb)
            total_loss += criterion(logits, yb).item() * yb.size(0)
            correct += (logits.argmax(1) == yb).sum().item()
            total += yb.size(0)
    return total_loss / total, 1 - correct / total


experiments = {
    "Baseline": (False, False),
    "Dropout": (True, False),
    "BatchNorm": (False, True),
    "Dropout + BatchNorm": (True, True),
}

history = {}
results = []

for name, (use_dropout, use_batchnorm) in experiments.items():
    model = NeuralNetwork(use_dropout, use_batchnorm)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    history[name] = {
        k: [] for k in ("train_loss", "val_loss", "train_error", "val_error")
    }

    for epoch in range(EPOCHS):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()

        train_loss, train_error = evaluate(model, train_eval_loader, criterion)
        val_loss, val_error = evaluate(model, val_loader, criterion)
        history[name]["train_loss"].append(train_loss)
        history[name]["val_loss"].append(val_loss)
        history[name]["train_error"].append(train_error * 100)
        history[name]["val_error"].append(val_error * 100)

        print(
            f"{name:20s} | Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train error: {train_error * 100:6.2f}% | "
            f"Validation error: {val_error * 100:6.2f}%"
        )

    test_loss, test_error = evaluate(model, test_loader, criterion)
    results.append(
        {
            "Model": name,
            "Test accuracy (%)": round((1 - test_error) * 100, 2),
            "Test error (%)": round(test_error * 100, 2),
            "Test loss": round(test_loss, 4),
        }
    )
    print()

# Plot and save four separate graphs with fixed Y-axis limits.

epochs = range(1, EPOCHS + 1)

# Fixed Y-axis limits for consistent comparison.
Y_LIMITS = {
    "error": (0, 40),
    "loss": (0, 2.1),
}

plots = {
    "training_error": {
        "title": "Training Error Rate",
        "key": "train_error",
        "ylabel": "Error Rate (%)",
        "ylim": Y_LIMITS["error"],
        "filename": "training_error.png",
    },
    "validation_error": {
        "title": "Validation Error Rate",
        "key": "val_error",
        "ylabel": "Error Rate (%)",
        "ylim": Y_LIMITS["error"],
        "filename": "validation_error.png",
    },
    "training_loss": {
        "title": "Training Loss",
        "key": "train_loss",
        "ylabel": "Cross-Entropy Loss",
        "ylim": Y_LIMITS["loss"],
        "filename": "training_loss.png",
    },
    "validation_loss": {
        "title": "Validation Loss",
        "key": "val_loss",
        "ylabel": "Cross-Entropy Loss",
        "ylim": Y_LIMITS["loss"],
        "filename": "validation_loss.png",
    },
}

for plot_name, config in plots.items():
    fig, ax = plt.subplots(figsize=(9, 6))

    for name, h in history.items():
        ax.plot(
            epochs,
            h[config["key"]],
            label=name,
            linewidth=2,
        )

    ax.set_title(config["title"], fontsize=14)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(config["ylabel"])

    # Apply fixed Y-axis scaling.
    ax.set_ylim(*config["ylim"])

    ax.set_xlim(1, EPOCHS)
    ax.set_xticks(range(0, EPOCHS + 1, 5))

    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(config["filename"], dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {config['filename']}")

print("\nFinal test results:")
print(
    pd.DataFrame(results)
    .sort_values("Test accuracy (%)", ascending=False)
    .to_string(index=False)
)
