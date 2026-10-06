from pathlib import Path

import numpy as np
from PIL import Image

from optimized_multi import MultiLayer

INPUT = 784
LATENT = 64
shape = [
    [INPUT, LATENT],
    [LATENT, INPUT],
]

nw = MultiLayer(shape)

target_folder = Path("dataset/MNIST_digit")

inputs = []
output = []
save_path = []

for label in target_folder.iterdir():
    if not label.is_dir():
        continue
    for img in label.iterdir():
        im = Image.open(img).convert("L")

        binary = np.array(im) > 127

        arr = binary.astype(np.uint8).flatten()
        inputs.append(arr)
        output.append(label.name)
        file_path = target_folder.parent / "MNIST_output" / label.name / img.name
        file_path.parent.mkdir(exist_ok=True, parents=True)
        save_path.append(file_path)

nw.train(inputs, inputs, l1=1e-5, l2=1e-5, itter=5)

for img, img_path in zip(inputs, save_path):
    arr = nw.pred(img)
    image_array = (arr.reshape(28, 28) * 255).astype(np.uint8)
    new_img = Image.fromarray(image_array, mode="L")

    new_img.save(img_path)
