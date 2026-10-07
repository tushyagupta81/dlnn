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
    def __init__(self, shape, optim_mat=None, optim_class=None, optim_args=None):
        self.shape = shape
        self.layers = []
        self.prev = []
        self.optim_w = []
        self.optim_b = []
        for inp, out in self.shape:
            self.layers.append(Layer(inp, out))
            if optim_class is not None and optim_mat is not None:
                args = optim_args or {}

                self.optim_w.append(
                    optim_mat(
                        (out, inp),
                        optim_class,
                        **args,
                    ),
                )

                self.optim_b.append(
                    optim_mat(
                        (out,),
                        optim_class,
                        **args,
                    ),
                )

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
            db = delta  # pyright: ignore[reportOperatorIssue]
            grad_w = -dw
            grad_w += l2 * layer.w
            grad_w += l1 * np.sign(layer.w)

            grad_b = -db  # pyright: ignore[reportOperatorIssue]

            if self.optim_w is not None and self.optim_b is not None:
                change_w = self.optim_w[layer_no].get_changes(grad_w)
                change_b = self.optim_b[layer_no].get_changes(grad_b)
            else:
                change_w = lr * grad_w
                change_b = lr * grad_b

            layer.w -= change_w
            layer.b -= change_b

    def train(self, X, y, l1: float = 0, l2: float = 0, itter=1000):
        epoch_errors = []
        for e in range(itter):
            epoch_error = 0
            for i, row in enumerate(X):
                print(f"Epoch {e + 1}/{itter} - {i + 1}/{len(X)}")

                output = self.pred(row)

                error = np.mean((y[i] - output) ** 2)
                epoch_error += error

                self.back(y[i], l1=l1, l2=l2)

            epoch_errors.append(epoch_error)

        return epoch_errors
