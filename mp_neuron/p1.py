import numpy as np


def activation_fn(sum: int, thr: int):
    if sum >= thr:
        return 1
    return 0


def get_output(inp: np.ndarray, weights: np.ndarray, thr: int, act_fn):
    dot = inp @ weights
    out = act_fn(dot, thr)
    return out


I = np.random.choice([0, 1], 3)
W = np.random.choice([0, 1], 3)
print(f"Input vector:{I}, Weight vector:{W}")

dot = I @ W
print(f"Dot product: {dot}")

out = get_output(I, W, 1, activation_fn)
print(f"Output: {out}")

input_table = np.array(
    [
        [0, 0],  # both no
        [0, 1],  # one no, one yes
        [1, 0],  # one yes, one no
        [1, 1],  # bot yes
    ]
)

# Weights for AND
and_weights = np.array([1, 1])
and_thr = 2

print("\n=== AND ===")
for row in input_table:
    out = get_output(row, and_weights, and_thr, activation_fn)
    print(f"{row} -> {out}")
