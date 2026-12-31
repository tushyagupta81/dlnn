import random
from pathlib import Path

import torch
from PIL import Image
from rich import print
from sklearn.base import np
from torch import nn
from torch.optim import Adam

target_folder = Path("dataset/MNIST_digit")

train_inputs = []
train_save_path = []
test_inputs = []
test_save_path = []

for label in target_folder.iterdir():
    if not label.is_dir():
        continue
    for img in label.iterdir():
        im = Image.open(img).convert("L")

        scaled = np.array(im, dtype=np.float32) / 255.0

        arr = scaled.astype(np.float32).flatten()
        file_path = (
            target_folder.parent / "MNIST_output_finals_conti" / label.name / img.name
        )
        file_path.parent.mkdir(exist_ok=True, parents=True)
        if random.random() > 0.75:
            test_inputs.append(torch.Tensor(arr))
            test_save_path.append(file_path)
        else:
            train_inputs.append(torch.Tensor(arr))
            train_save_path.append(file_path)


print("Train size: ", len(train_inputs))
print("Test size: ", len(test_inputs))


class AutoEncoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.enc = nn.Sequential(
            nn.Linear(28 * 28, 512),
            nn.ReLU(),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 32),
        )

        self.decode = nn.Sequential(
            nn.Linear(32, 128),
            nn.ReLU(),
            nn.Linear(128, 512),
            nn.ReLU(),
            nn.Linear(512, 28 * 28),
            nn.Sigmoid(),
        )

    def forward(self, x):
        repr_ = self.enc(x)
        recontruct = self.decode(repr_)
        return recontruct

    def get_compressed(self, x):
        repr_ = self.enc(x)
        return repr_

    def reconstruct_org(self, x):
        reconstruct = self.decode(x)
        return reconstruct


model = AutoEncoder()
optim = Adam(params=model.parameters(), lr=0.001)
loss_fn = nn.MSELoss()

EPOCHS = 30

for epoch in range(EPOCHS):
    total_loss = 0

    for inp in train_inputs:
        optim.zero_grad()

        out = model.forward(inp)
        loss = loss_fn(out, inp)

        loss.backward()
        optim.step()

        total_loss += loss.item()

    print(f"epoch={epoch + 1}, {total_loss=}")


model.eval()

with torch.no_grad():
    for inp, img_path in zip(test_inputs, test_save_path):
        reconstructed = model(inp)

        reconstructed = reconstructed.clamp(0, 1)
        image_array = reconstructed.reshape(28, 28).mul(255).byte().cpu().numpy()

        Image.fromarray(image_array, mode="L").save(img_path)
