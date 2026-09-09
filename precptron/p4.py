import numpy as np

lr = 1


def activation_fn(y, thr):
    if y > thr:
        return 1
    elif y == thr:
        return 0
    return -1


class Preptron:
    def __init__(self, w, b, lr, activation_fn, theta):
        self.lr = lr
        self.w = np.array(w)
        self.b = b
        self.n = len(w)
        self.act_fn = activation_fn
        self.thr = theta

    def pred(self, x):
        if not isinstance(x, np.ndarray):
            x = np.array(x)

        y = (self.w @ x) + self.b
        y_out = self.act_fn(y, self.thr)
        return y_out

    def update(self, x, y):
        w_new = [e for e in self.w]

        for i, (we, xe) in enumerate(zip(self.w, x)):
            wn = we + self.lr * y * xe
            w_new[i] = wn

        self.b = self.b + self.lr * y

        self.w = w_new

    def train(self, x, target):
        for _ in range(100):
            predicted = []

            for inp, tar in zip(x, target):
                y = self.pred(inp)
                predicted.append(y)
                if y != tar:
                    self.update(inp, tar)

            if predicted == target:
                break


def main():
    input_table = [
        [-1, -1],  # both no
        [-1, 1],  # one no, one yes
        [1, -1],  # one yes, one no
        [1, 1],  # bot yes
    ]

    and_out = [-1, -1, -1, 1]

    and_prec = Preptron(
        [0 for _ in range(2)],
        0,
        lr,
        activation_fn,
        theta=0,
    )

    and_prec.train(input_table, and_out)

    print("=== AND ===")
    for i, row in enumerate(input_table):
        y = and_prec.pred(row)
        print(f"{str(row):<8} -> {y}")

    or_out = [-1, 1, 1, 1]
    or_prec = Preptron(
        [0 for _ in range(2)],
        0,
        lr,
        activation_fn,
        theta=0,
    )

    or_prec.train(input_table, or_out)

    print("\n=== OR ===")
    for i, row in enumerate(input_table):
        y = or_prec.pred(row)
        print(f"{str(row):<8} -> {y}")


if __name__ == "__main__":
    main()
