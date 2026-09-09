import numpy as np

from precptron.p4 import Preptron

lr = 1


def activation_fn(y, thr):
    if y >= thr:
        return 1
    return 0


class Layer:
    def __init__(self, input: int, output: int):
        self.output = output
        self.input = input
        self.prec = [
            Preptron(
                [0 for _ in range(input)],
                0,
                lr,
                activation_fn,
                theta=0,
            )
            for _ in range(self.output)
        ]

    def pred(self, values):
        out = []

        for i in range(self.output):
            pred = self.prec[i].pred(values)
            out.append(pred)

        return out


class MultiLayer:
    def __init__(self, shape):
        self.shape = shape
        self.layers = []
        for inp, out in self.shape:
            self.layers.append(Layer(inp, out))

    def pred(self, X):
        inp = X
        for layer in self.layers:
            inp = layer.pred(inp)

        return inp


input_tble = np.array(
    [
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1],
    ]
)

output = [0, 1, 1, 0]

shape = [
    [2, 2],
    [2, 1],
]

network = MultiLayer(shape)

# Layer 1
network.layers[0].prec[0].w = np.array([1, 1])
network.layers[0].prec[0].thr = 1

network.layers[0].prec[1].w = np.array([1, 1])
network.layers[0].prec[1].thr = 2

# Layer 2
network.layers[1].prec[0].w = np.array([1, -1])
network.layers[1].prec[0].thr = 1

for row in input_tble:
    out = network.pred(row)
    print(f"{row} -> {out}")
