import matplotlib.pyplot as plt
import torch
import torchvision
from torch import nn, optim
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.models import VGG16_Weights, vgg16

# Configuration
DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)
BATCH_SIZE = 128
EPOCHS = 3

# CIFAR-10 preprocessing
transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ]
)

# Load full dataset
train_data = torchvision.datasets.CIFAR10(
    root="./dataset", train=True, download=True, transform=transform
)

test_data = torchvision.datasets.CIFAR10(
    root="./dataset", train=False, download=True, transform=transform
)

# Select subsets
train_data = Subset(train_data, range(5000))
test_data = Subset(test_data, range(1000))

# DataLoaders
train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2,
    pin_memory=(DEVICE.type == "cuda"),
)

test_loader = DataLoader(
    test_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=(DEVICE.type == "cuda"),
)

classes = train_data.dataset.classes

print("Training images:", len(train_data))
print("Testing images:", len(test_data))
print(f"{DEVICE=}")


# VGG16 Model
class VGG16Model(nn.Module):
    def __init__(self, init_fn=None, init_params={}, pretrained=True, freeze=False):
        super().__init__()

        weights = VGG16_Weights.DEFAULT if pretrained else None
        self.model = vgg16(weights=weights)

        # Freeze convolutional layers if required
        if freeze:
            for param in self.model.features.parameters():
                param.requires_grad = False

        # Replace original classifier for 10 classes
        self.model.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 10),
        )
        if init_fn is not None:
            for module in self.model.classifier.modules():
                if isinstance(module, nn.Linear):
                    init_fn(module.weight, **init_params)
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        return self.model(x)


# Training function
def train_model(model, optimizer, epochs):
    criterion = nn.CrossEntropyLoss()

    train_losses = []
    test_accuracies = []

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)
        train_losses.append(avg_loss)

        # Evaluation
        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(images)
                predictions = outputs.argmax(dim=1)

                total += labels.size(0)
                correct += (predictions == labels).sum().item()

        accuracy = 100 * correct / total
        test_accuracies.append(accuracy)

        print(
            f"Epoch [{epoch + 1}/{epochs}], "
            f"Loss: {avg_loss:.4f}, "
            f"Test Accuracy: {accuracy:.2f}%"
        )

    return train_losses, test_accuracies


# Run one experiment
def run_experiment(
    name, pretrained, freeze, lr, epochs, init_fn=None, init_params=None
):
    print(f"\nExperiment: {name}")
    model = VGG16Model(
        pretrained=pretrained, freeze=freeze, init_fn=init_fn, init_params=init_params
    ).to(DEVICE)
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    losses, accuracies = train_model(model, optimizer, epochs)

    return losses, accuracies


# Experiment 1: Pretrained, frozen feature extractor
loss1, acc1 = run_experiment(
    "Pretrained - Frozen", pretrained=True, freeze=True, lr=0.001, epochs=EPOCHS
)

# Plot training loss
plt.figure(figsize=(9, 5))

plt.plot(loss1, label="Pretrained - Transfer Learning")

plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("VGG16 Training Loss Comparison")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("vgg16_training_loss.png", dpi=150)
plt.show()


# Plot test accuracy
plt.figure(figsize=(9, 5))

plt.plot(acc1, label="Pretrained - Transfer Learning")

plt.xlabel("Epoch")
plt.ylabel("Test Accuracy (%)")
plt.title("VGG16 Test Accuracy Comparison")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("vgg16_test_accuracy.png", dpi=150)
plt.show()


from collections import defaultdict

res = defaultdict(list)

initializations = {
    "Xavier Normal": (nn.init.xavier_normal_, {}),
    "Xavier Uniform": (nn.init.xavier_uniform_, {}),
    "Kaiming Normal": (nn.init.kaiming_normal_, {"nonlinearity": "relu"}),
    "Kaiming Uniform": (nn.init.kaiming_uniform_, {"nonlinearity": "relu"}),
}

epochs = 3
for init_name, (init_fn, init_params) in initializations.items():
    for lr in [0.01, 0.001]:
        name = f"{init_name}, LR = {lr}, EPOCHS = {epochs}"
        loss, acc = run_experiment(
            name,
            pretrained=True,
            freeze=True,
            lr=lr,
            epochs=epochs,
            init_fn=init_fn,
            init_params=init_params,
        )
        res[name].append((loss, acc))


# Plot training loss
plt.figure(figsize=(9, 5))

for name, [(loss, _)] in res.items():
    plt.plot(loss, label=name)

plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("VGG16 Training Loss Comparison")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("vgg16_training_loss_hyper.png", dpi=300)
plt.show()


# Plot test accuracy
plt.figure(figsize=(9, 5))

for name, [(_, acc)] in res.items():
    plt.plot(acc, label=name)

plt.xlabel("Epoch")
plt.ylabel("Test Accuracy (%)")
plt.title("VGG16 Test Accuracy Comparison")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("vgg16_test_accuracy_hyper.png", dpi=300)
plt.show()
