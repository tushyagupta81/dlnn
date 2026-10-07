# import matplotlib.pyplot as plt
# import numpy as np
#
# from precptron.p4 import *
#
#
# def plot_decision_boundary(perceptron, X, y, title):
#     X = np.array(X)
#     y = np.array(y)
#
#     w1, w2 = perceptron.w
#     b = perceptron.b
#     theta = perceptron.thr
#
#     # x1 values for the boundary
#     x1 = np.linspace(-1.2, 1.2, 100)
#
#     # w1*x1 + w2*x2 + b = theta
#     x2 = (theta - b - w1 * x1) / w2
#
#     # Plot points
#     plt.figure(figsize=(6, 5))
#
#     plt.scatter(X[y == -1, 0], X[y == -1, 1], marker="o", label="-1")
#
#     plt.scatter(X[y == 1, 0], X[y == 1, 1], marker="x", label="1")
#
#     # Decision boundary
#     plt.plot(x1, x2, label="Decision boundary")
#
#     plt.xlabel("x₁")
#     plt.ylabel("x₂")
#     plt.title(title)
#
#     plt.xlim(-1.2, 1.2)
#     plt.ylim(-1.2, 1.2)
#
#     plt.grid(True)
#     plt.legend()
#     plt.show()
#
#
# plot_decision_boundary(and_prec, input_table, and_out, "AND Perceptron")
# plot_decision_boundary(or_prec, input_table, or_out, "OR Perceptron")

import matplotlib.pyplot as plt
import numpy as np

losses = {
    "AdaGaurd": [
        np.float64(30.985665351085515),
        np.float64(28.766574167090667),
        np.float64(27.313565552720647),
        np.float64(26.11189044365113),
        np.float64(25.10648836156678),
    ]
}

for name, loss in losses.items():
    plt.plot(range(1, len(loss) + 1), loss, label=name)

plt.xlabel("Epoch")
plt.ylabel("Loss (MSE)")
plt.legend()
plt.grid(True)
plt.show()
