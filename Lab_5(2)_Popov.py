import numpy as np
import matplotlib.pyplot as plt

M0 = 20
A = 2.0e-7
K = 2.5e4
alpha = 0.05
gamma = 1.76e7
q0 = 0.0
phi0 = 0.0
delta0 = (A / K) ** 0.5
Q = K / (2 * np.pi)
Hw = 2 * np.pi * alpha * M0
muD = gamma * delta0 / alpha
Vw = 2 * np.pi * M0 * gamma * delta0 * (1 + (2 * Q) ** -1) ** -(1 / 2)
omega_m = 4 * np.pi * gamma * M0

t0 = 0.0
t_end = 300e-9
N = 3000
h = (t_end - t0) / N
t = np.linspace(t0, t_end, N + 1)

t_set_frac = 0.5
i_set = int(t_set_frac * N)
t_set = t[i_set]
t_max = t[-1]

def delta(phi):
    return delta0 * (1 + Q ** (-1) * np.sin(phi) ** 2) ** (-1 / 2)

def dphi_dt(phi, H):
    return (gamma * Hw / (1 + alpha ** 2)) * (H / Hw - np.sin(2 * phi))

def dq_dt(phi, dphi):
    return (omega_m * np.sin(phi) * np.cos(phi) + alpha * dphi) * delta(phi)

def rhs(state, H):
    phi, q = state
    dphi = dphi_dt(phi, H)
    dq = dq_dt(phi, dphi)
    return np.array([dphi, dq])

def rk4(state, h, H):
    k1 = rhs(state, H)
    k2 = rhs(state + 0.5 * h * k1, H)
    k3 = rhs(state + 0.5 * h * k2, H)
    k4 = rhs(state + h * k3, H)
    return state + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

def V_avg_analytic(H):
    H = np.asarray(H, dtype=float)
    res = np.full_like(H, np.nan)
    mask = H > Hw
    h_ratio = H[mask] / Hw
    res[mask] = (2 * np.pi * gamma * M0 * delta0 * alpha**2 / (1 + alpha**2) * (h_ratio + (alpha**-2 * Hw) / (H[mask] + np.sqrt(H[mask]**2 - Hw**2))))
    return res

n_fields = 30
H_arr = np.linspace(0.0, 5.0 * Hw, n_fields)
V_mean_num = np.zeros(n_fields)

for j, H in enumerate(H_arr):
    state = np.array([phi0, q0], dtype=float)
    q_arr = np.zeros(N + 1)
    q_arr[0] = state[1]

    for i in range(N):
        state = rk4(state, h, H)
        q_arr[i + 1] = state[1]

    dq = q_arr[-1] - q_arr[i_set]
    dt = t_max - t_set
    V_mean_num[j] = dq / dt if dt > 0 else 0.0

H_fine = np.linspace(0.0, 5.0 * Hw, 1000)
V_avg_an = V_avg_analytic(H_fine)

plt.figure(figsize=(8, 5))
plt.plot(H_arr / Hw, V_mean_num / Vw, 'o-', label=r'Численный расчёт $\langle V\rangle / V_W$')
plt.plot(H_fine / Hw, V_avg_an / Vw, '--', label=r'Аналитика (3)')
plt.axvline(1.0, color='gray', linestyle=':', linewidth=1, label=r'$H=H_W$')
plt.xlabel(r'$H/H_W$')
plt.ylabel(r'$\langle V\rangle / V_W$')
plt.title(r'Зависимость средней скорости стенки от поля')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()