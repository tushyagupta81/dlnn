import numpy as np


def activation_fn(sum: int, thr: int):
    if sum >= thr:
        return 1
    return 0


def get_output(inp: np.ndarray, weights: np.ndarray, thr: int, act_fn):
    dot = inp @ weights
    out = act_fn(dot, thr)
    return out


input_table = np.array(
    [
        [0, 0],  # both no
        [0, 1],  # one no, one yes
        [1, 0],  # one yes, one no
        [1, 1],  # bot yes
    ]
)

# Weights for OR
or_weights = np.array([1, 1])
or_thr = 1

print("=== OR ===")
for row in input_table:
    out = get_output(row, or_weights, or_thr, activation_fn)
    print(f"{row} -> {out}")

# Weights for NOT
not_weights = np.array([-1])
not_thr = 0

not_input = np.array([[0], [1]])
print("\n=== NOT ===")
for row in not_input:
    out = get_output(row, not_weights, not_thr, activation_fn)
    print(f"{row} -> {out}")


# Weights for NOT
nor_weights = np.array([-1, -1])
nor_thr = 0

print("\n=== NOR ===")
for row in input_table:
    nor_out = get_output(row, nor_weights, nor_thr, activation_fn)
    print(f"{row} -> {nor_out}")

