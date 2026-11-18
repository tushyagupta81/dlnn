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
        np.float64(30.94693485177118),
        np.float64(28.809868971291838),
        np.float64(27.377679099396182),
        np.float64(26.11729672002754),
        np.float64(25.0684889046934),
    ],
    "RMSProp": [
        np.float64(22.442657161573557),
        np.float64(15.132465053929183),
        np.float64(12.335349716086654),
        np.float64(10.817392001305961),
        np.float64(9.915616123343673),
    ],
    "Adam": [
        np.float64(27.06948322436836),
        np.float64(18.216731125664),
        np.float64(15.223101812804963),
        np.float64(13.446390604699113),
        np.float64(12.071365444080401),
    ],
}

for name, loss in losses.items():
    plt.plot(range(1, len(loss) + 1), loss, label=name)

plt.xlabel("Epoch")
plt.ylabel("Loss (MSE)")
plt.legend()
plt.grid(True)
plt.show()
