import numpy as np
import matplotlib.pyplot as plt

nu = 9.4 * 10 ** 9
omega = 2 * np.pi * nu
M0 = 160
gamma = 0.01761 * 10 ** 9
alpha = 0.051

H0 = np.linspace(0.0, 6000.0, 6000)
H_res = omega / gamma

left  = H0 < H_res
right = H0 > H_res
H0_left = H0[left]
H0_right = H0[right]
w0_left = gamma * H0_left
w0_right = gamma * H0_right
den_left  = w0_left ** 2 - omega ** 2
den_right = w0_right ** 2 - omega ** 2

chi_left = gamma * M0 * w0_left / den_left
chi_a_left = gamma * M0 * omega / den_left
chi_right = gamma * M0 * w0_right / den_right
chi_a_right = gamma * M0 * omega / den_right

fig, ax = plt.subplots(figsize=(7.2, 5.0))
ax.plot(H0_left, chi_left, color="red")
ax.plot(H0_left, chi_a_left, color="blue")
ax.plot(H0_right, chi_right, color="red", label=r"$\chi$")
ax.plot(H0_right, chi_a_right,color="blue", label=r"$\chi_a$")
ax.axvline(H_res, ls="--", color="red", lw=1, label=r"$H_0=\omega/\gamma$")
ax.set_xlabel(r"$H_0$, Э")
ax.set_ylabel(r"$\chi,\ \chi_a$")
ax.set_ylim(-1.0, 1.0)
ax.set_title("Восприимчивость без диссипации")
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig("1.png", dpi=200)
plt.show()

w0 = gamma * H0
D = ((w0 ** 2 - (1.0 + alpha ** 2) * omega ** 2) ** 2 + (2.0 * alpha * omega * w0) ** 2)
chi_1  = gamma ** 2 * M0 * H0 * (w0 ** 2 - (1.0 + alpha ** 2) * omega ** 2) / D
chi_2  = alpha * gamma * M0 * omega * (w0 ** 2 + (1.0 + alpha ** 2) * omega ** 2) / D
chi_1a = gamma * M0 * omega * (w0 ** 2 - (1.0 + alpha ** 2) * omega ** 2) / D
chi_2a = 2.0 * alpha * gamma ** 2 * M0 * H0 * omega ** 2 / D

fig, ax = plt.subplots(figsize=(7.2, 5.0))
ax.plot(H0, chi_1, color="green", label=r"$\chi'$")
ax.plot(H0, chi_2, color="grey", label=r"$\chi''$", lw=4)
ax.plot(H0, chi_1a, color="orange", label=r"$\chi_a'$")
ax.plot(H0, chi_2a, color="purple", label=r"$\chi_a''$", ls="--")
ax.axvline(H_res, ls="--", color="red", lw=1, label=r"$H_0=\omega/\gamma$")
ax.set_xlabel(r"$H_0$, Э")
ax.set_ylabel(r"Re, Im части $\chi,\ \chi_a$")
ax.set_title("Компоненты тензора высокочастотной восприимчивости при затуханиях")
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig("2.png", dpi=200)
plt.show()