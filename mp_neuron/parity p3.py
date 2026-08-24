from itertools import permutations

import numpy as np


def gen_weights(n):
    res = set()

    for i in range(1, n + 1, 2):
        w = [1 if j <= i else -1 for j in range(1, n + 1)]
        perms = list(permutations(w))
        for row in perms:
            res.add(row)

    return [(np.array(r), r.count(1)) for r in res]


def activation_fn(sum: int, thr: int):
    if sum >= thr:
        return 1
    return 0


def get_output(inp: np.ndarray, weights: np.ndarray, thr: int, act_fn):
    dot = inp @ weights
    out = act_fn(dot, thr)
    return out


input_table_2 = np.array(
    [
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1],
    ]
)


def parity(bits, inp):
    weights = gen_weights(bits)

    y = []
    for w, thr in weights:
        y.append(get_output(inp, w, thr, act_fn=activation_fn))

    wz = np.array([1 for _ in range(len(y))])
    z = get_output(np.array(y), wz, 1, act_fn=activation_fn)

    return z


print("=== 2-BIT PARITY ===")

for row in input_table_2:
    out = parity(2, row)
    print(f"{row} -> {out}")


input_table_3 = np.array(
    [
        [0, 0, 0],
        [0, 0, 1],
        [0, 1, 0],
        [0, 1, 1],
        [1, 0, 0],
        [1, 0, 1],
        [1, 1, 0],
        [1, 1, 1],
    ]
)

print("\n=== 3-BIT PARITY ===")

for row in input_table_3:
    out = parity(3, row)
    print(f"{row} -> {out}")


input_table_4 = np.array(
    [
        [0, 0, 0, 0],
        [0, 0, 0, 1],
        [0, 0, 1, 0],
        [0, 0, 1, 1],
        [0, 1, 0, 0],
        [0, 1, 0, 1],
        [0, 1, 1, 0],
        [0, 1, 1, 1],
        [1, 0, 0, 0],
        [1, 0, 0, 1],
        [1, 0, 1, 0],
        [1, 0, 1, 1],
        [1, 1, 0, 0],
        [1, 1, 0, 1],
        [1, 1, 1, 0],
        [1, 1, 1, 1],
    ]
)


print("\n=== 4-BIT PARITY ===")

for row in input_table_4:
    out = parity(4, row)
    print(f"{row} -> {out}")
