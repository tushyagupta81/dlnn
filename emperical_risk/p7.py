import numpy as np

from precptron.p4 import Preptron

lr = 0.5


def activation_fn(y, thr):
    return 1 / (1 + np.exp(-y))


class Layer:
    def __init__(self, input: int, output: int):
        self.output = output
        self.input = input
        self.prec = [
            Preptron(
                np.random.randn(input) * 0.1,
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

        return np.array(out)


class MultiLayer:
    def __init__(self, shape):
        self.shape = shape
        self.layers = []
        self.prev = []
        for inp, out in self.shape:
            self.layers.append(Layer(inp, out))

    def pred(self, X):
        inp = X
        self.prev = [inp]
        for layer in self.layers:
            out = layer.pred(inp)
            self.prev.append(out)
            inp = out

        return inp

    def back(self, acctual, l1: float = 0, l2: float = 0):
        error_units = []

        # NOTE: We dont go till -1 as 0 index in input values
        for layer_no in range(len(self.prev) - 1, 0, -1):
            units = []

            for prec_no, output in enumerate(self.prev[layer_no]):
                if len(error_units) == 0:
                    if not isinstance(acctual, int) and not isinstance(acctual, float):
                        units.append(output * (1 - output) * (acctual[prec_no] - output))
                    else:
                        units.append(output * (1 - output) * (acctual - output))
                    continue

                next_layer_error = 0
                for ref_prec_no, prec in enumerate(self.layers[layer_no].prec):
                    next_layer_error += prec.w[prec_no] * error_units[-1][ref_prec_no]

                units.append(output * (1 - output) * next_layer_error)

            error_units.append(units)

        error_units = error_units[::-1]

        for layer_no in range(len(error_units)):
            for prec_no, prec in enumerate(self.layers[layer_no].prec):
                delta = error_units[layer_no][prec_no]

                for opposite_prec in range(len(self.prev[layer_no])):
                    x = self.prev[layer_no][opposite_prec]

                    # L2 for gradient is the derivative = l2 * w
                    dw = lr * (
                        delta * x
                        - l2 * prec.w[opposite_prec]
                        - l1 * np.sign(prec.w[opposite_prec])
                    )

                    prec.w[opposite_prec] += dw

                prec.b += lr * delta

    def train(self, X, y, l1: float = 0, l2: float = 0, itter=1000):
        for e in range(itter):
            for i, row in enumerate(X):
                print(f"Epoch {e} - {i+1}/{len(X)}")
                _ = self.pred(row)
                self.back(y[i], l1=l1, l2=l2)


if __name__ == "__main__":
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

    network.train(
        input_tble,
        output,
        l1=1e-5,
        l2=1e-5,
        itter=10000,
    )

    for i, row in enumerate(input_tble):
        out = network.pred(row)
        print(f"{row} -> {out}")
