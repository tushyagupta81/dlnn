import math
from pathlib import Path

import numpy as np
from PIL import Image

from optimized_multi import MultiLayer


class AdaGaurd:
    def __init__(self, lr, eps):
        self.G = 0
        self.lr = lr
        self.eps = eps

    def update(self, grad):
        self.G += grad * grad
        return (self.lr / math.sqrt(self.G + self.eps)) * grad


class RMSProp:
    def __init__(self, lr, beta, eps):
        self.E = 0
        self.lr = lr
        self.beta = beta
        self.eps = eps

    def update(self, grad):
        self.E = self.beta * self.E + (1 - self.beta) * grad * grad
        return (self.lr / math.sqrt(self.E + self.eps)) * grad


class Adam:
    def __init__(self, lr, beta1, beta2, eps):
        self.V = 0
        self.M = 0
        self.lr = lr
        self.t = 1
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps

    def update(self, grad):
        self.M = self.beta1 * self.M + (1 - self.beta1) * grad
        MC = self.M / (1 - self.beta1**self.t)
        self.V = self.beta2 * self.V + (1 - self.beta2) * grad * grad
        VC = self.V / (1 - self.beta2**self.t)

        self.t += 1

        change = self.lr * MC / (math.sqrt(VC) + self.eps)
        return change


class Optimizer:
    def __init__(self, shape, optim_class, *args, **kwargs):
        self.optim = np.empty(shape, dtype=object)

        for index in np.ndindex(shape):
            self.optim[index] = optim_class(*args, **kwargs)

    def get_changes(self, grad):
        out = np.empty_like(grad, dtype=float)

        for index in np.ndindex(grad.shape):
            out[index] = self.optim[index].update(grad[index])  # pyright: ignore[reportAttributeAccessIssue]

        return out


EPS = 1e-8
INPUT = 784
LATENT = 64
shape = [
    [INPUT, LATENT],
    [LATENT, INPUT],
]


def train(nw, model_name):
    target_folder = Path("dataset/MNIST_digit")
    inputs = []
    output = []
    save_path = []

    test_inputs = []
    test_output = []
    test_save_path = []

    for label in target_folder.iterdir():
        if not label.is_dir():
            continue
        for i, img in enumerate(label.iterdir()):

            im = Image.open(img).convert("L")
            arr = np.array(im, dtype=np.float32).flatten() / 255.0

            if i < 50:
                inputs.append(arr)
                output.append(label.name)
                file_path = (
                    target_folder.parent
                    / "MNIST_output"
                    / model_name
                    / label.name
                    / img.name
                )
                file_path.parent.mkdir(exist_ok=True, parents=True)
                save_path.append(file_path)
            else:
                test_inputs.append(arr)
                test_output.append(label.name)
                file_path = (
                    target_folder.parent
                    / "MNIST_output"
                    / model_name
                    / label.name
                    / img.name
                )
                file_path.parent.mkdir(exist_ok=True, parents=True)
                test_save_path.append(file_path)

    train_loss = nw.train(inputs, inputs, l1=1e-5, l2=1e-5, itter=5)

    for img, img_path in zip(test_inputs, test_save_path):
        arr = nw.pred(img)
        image_array = (arr.reshape(28, 28) * 255).astype(np.uint8)
        new_img = Image.fromarray(image_array, mode="L")

        img_path.parent.mkdir(parents=True, exist_ok=True)
        new_img.save(img_path)

        org_img_path = img_path.parent / f"org_{img_path.name}"
        org_image_array = (img.reshape(28, 28) * 255).astype(np.uint8)
        org_img = Image.fromarray(org_image_array, mode="L")

        org_img_path.parent.mkdir(parents=True, exist_ok=True)
        org_img.save(org_img_path)

    return train_loss


ada_gaurd_nw = MultiLayer(
    shape=shape,
    optim_mat=Optimizer,
    optim_class=AdaGaurd,
    optim_args={"lr": 0.01, "eps": EPS},
)

rms_prop_nw = MultiLayer(
    shape=shape,
    optim_mat=Optimizer,
    optim_class=RMSProp,
    optim_args={"lr": 0.01, "beta": 0.9, "eps": EPS},
)

adam_nw = MultiLayer(
    shape=shape,
    optim_mat=Optimizer,
    optim_class=Adam,
    optim_args={"lr": 0.01, "beta1": 0.9, "beta2": 0.999, "eps": EPS},
)

todo = [
    [ada_gaurd_nw, "AdaGaurd"],
    [rms_prop_nw, "RMSProp"],
    [adam_nw, "Adam"]
]

error = {}
for nw, name in todo:
    e = train(nw, name)
    error[name] = e

print(error)
