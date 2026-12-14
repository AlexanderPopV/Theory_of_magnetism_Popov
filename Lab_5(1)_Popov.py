import numpy as np
import matplotlib.pyplot as plt

M0 = 20
A = 2.0e-7
K = 2.5e4
alpha = 0.05
gamma = 1.76e7
q0 = 0
phi0 = 0
delta0 = (A/K)**(1/2)
Q = K / (2 * np.pi)
Hw = 2 * np.pi * alpha * M0
muD = gamma * delta0 / alpha
Vw = 2 * np.pi * M0 * gamma * delta0 * (1 + (2 * Q)**-1)**-(1/2)
omega_m = 4 * np.pi * gamma * M0

H_values = [0.2 * Hw, 0.6 * Hw, 0.95 * Hw]
labels   = [r'$H_1=0.2H_W$', r'$H_2=0.6H_W$', r'$H_3=0.95H_W$']
colors   = ['C0', 'C1', 'C2']

H_values_super = [1.5 * Hw, 3.0 * Hw]
labels_super   = [r'$H_4=1.5H_W$', r'$H_5=3.0H_W$']
colors_super   = ['C3', 'C4']

t0 = 0
t_end = 300e-9
N = 3000
h = (t_end - t0) / N
t = np.linspace(t0, t_end, N+1)

def delta(phi):
    return delta0 * (1 + Q**(-1) * np.sin(phi)**2)**(-1/2)

def dphi_dt(phi, H):
    return (gamma * Hw / (1 + alpha**2)) * (H/Hw - np.sin(2*phi))

def dq_dt(phi, dphi):
    return (omega_m * np.sin(phi) * np.cos(phi) + alpha * dphi) * delta(phi)

def rhs(state, H):
    phi, q = state
    dphi = dphi_dt(phi, H)
    dq   = dq_dt(phi, dphi)
    return np.array([dphi, dq])

def rk4(state, h, H):
    k1 = rhs(state, H)
    k2 = rhs(state + 0.5*h*k1, H)
    k3 = rhs(state + 0.5*h*k2, H)
    k4 = rhs(state + h*k3, H)
    return state + (h/6.0)*(k1 + 2*k2 + 2*k3 + k4)

def V_avg(H):
    return (2 * np.pi * gamma * M0 * delta0 * alpha**2 / (1 + alpha**2) * (H/Hw + (alpha**-2 * Hw) / (H + np.sqrt(H**2 - Hw**2))))

def integrate(H):
    phi = np.zeros(N+1)
    q   = np.zeros(N+1)
    V   = np.zeros(N+1)
    state = np.array([phi0, q0], dtype=float)
    phi[0], q[0] = state
    V[0] = dq_dt(state[0], dphi_dt(state[0], H))
    for i in range(N):
        state = rk4(state, h, H)
        phi[i+1] = state[0]
        q[i+1]   = state[1]
        V[i+1]   = dq_dt(state[0], dphi_dt(state[0], H))
    return phi, q, V

results = [integrate(H) for H in H_values]
results_super = [integrate(H) for H in H_values_super]

t_ns = t * 1e5

fig, axs = plt.subplots(2, 1, figsize=(9, 10), sharex=True)

for (phi, q, V), H, lab, c in zip(results, H_values, labels, colors):
    axs[0].plot(t_ns, phi, color=c, label=lab)
    axs[1].plot(t_ns, V,   color=c, label=lab)

    phi_inf = 0.5 * np.arcsin(H / Hw)
    axs[0].axhline(phi_inf, color=c, linestyle='--', linewidth=1.2)
    axs[0].text(t_ns[-1], phi_inf, rf'  $\varphi_\infty={phi_inf:.3f}$',
                color=c, va='center', fontsize=9)

axs[0].set_ylabel(r'$\varphi(t)$, рад')
axs[0].legend()
axs[0].grid(True)
axs[1].set_ylabel(r'$V(t)=\dot{q}$, м/с')
axs[1].set_xlabel('t, нс')
axs[1].grid(True)
plt.tight_layout()
plt.show()

fig, axs = plt.subplots(3, 1, figsize=(9, 12), sharex=True)

for (phi, q, V), H, lab, c in zip(results_super, H_values_super, labels_super, colors_super):
    axs[0].plot(t_ns, phi, color=c, label=lab)
    axs[1].plot(t_ns, q,   color=c, label=lab)
    axs[2].plot(t_ns, V,   color=c, label=lab, alpha=0.8)

axs[0].set_ylabel(r'$\varphi(t)$, рад')
axs[0].legend(loc='upper left')
axs[0].grid(True)

axs[1].set_ylabel(r'$q(t)$, м')
axs[1].legend(loc='upper left')
axs[1].grid(True)

axs[2].set_ylabel(r'$V(t)=\dot{q}$, м/с')
axs[2].set_xlabel('t, нс')
axs[2].legend(loc='upper right', fontsize=8)
axs[2].grid(True)

plt.tight_layout()
plt.show()