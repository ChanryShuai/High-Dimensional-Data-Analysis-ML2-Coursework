import matplotlib.pyplot as plt
import numpy as np


def B_ij(x, i, j):
    x = np.asarray(x, dtype=float)

    if j == 0:
        return ((i <= x) & (x < i + 1)).astype(float)

    term1 = (x - i) / j * B_ij(x, i, j - 1)
    term2 = (i + j + 1 - x) / j * B_ij(x, i + 1, j - 1)
    
    return term1 + term2


x = np.linspace(0, 5, 1000)

B02 = B_ij(x, 0, 2)
B12 = B_ij(x, 1, 2)
B22 = B_ij(x, 2, 2)

print("B02 peaks:", B02.max())
print("B12 peaks:", B12.max())
print("B22 peaks:", B22.max())

plt.plot(x, B02, label="$B_{0,2}(x)$")
plt.plot(x, B12, label="$B_{1,2}(x)$")
plt.plot(x, B22, label="$B_{2,2}(x)$")

plt.xlabel("$x$")
plt.ylabel("basis value")
plt.title("Uniform quadratic B-spline basis functions")
plt.legend()
plt.grid(True)
plt.savefig("question2_basis.png", dpi=150)
plt.show()

