import numpy as np

lr = 0.5


def activation_fn(y):
    return 1 / (1 + np.exp(-y))


def activation_derivative(y):
    return y * (1 - y)


class Layer:
    def __init__(self, input: int, output: int):
        self.output = output
        self.input = input
        self.w = np.random.randn(output, input) * 0.1
        self.b = np.zeros(output)

    def pred(self, x):
        y = self.w @ x + self.b
        z = activation_fn(y)

        return z


class MultiLayer:
    def __init__(self, shape):
        self.shape = shape
        self.layers = []
        self.prev = []
        for inp, out in self.shape:
            self.layers.append(Layer(inp, out))

    def pred(self, x):
        self.prev = [x]

        for layer in self.layers:
            x = layer.pred(x)
            self.prev.append(x)

        return x

    def back(self, actual, l1: float = 0, l2: float = 0):
        error_units = [None] * len(self.layers)
        output = self.prev[-1]

        error_units[-1] = (actual - output) * activation_derivative(output)

        for layer_no in range(len(self.layers) - 2, -1, -1):
            output = self.prev[layer_no + 1]

            next_weights = self.layers[layer_no + 1].w
            next_error = next_weights.T @ error_units[layer_no + 1]

            error_units[layer_no] = next_error * activation_derivative(output)

        for layer_no, layer in enumerate(self.layers):
            x = self.prev[layer_no]
            delta = error_units[layer_no]

            dw = np.outer(delta, x)  # pyright: ignore[reportCallIssue, reportArgumentType]

            dw -= l2 * layer.w
            dw -= l1 * np.sign(layer.w)

            layer.w += lr * dw

            layer.b += lr * delta  # pyright: ignore[reportOperatorIssue]

    def train(self, X, y, l1: float = 0, l2: float = 0, itter=1000):
        for e in range(itter):
            for i, row in enumerate(X):
                print(f"Epoch {e} - {i + 1}/{len(X)}")

                self.pred(row)

                self.back(y[i], l1=l1, l2=l2)
