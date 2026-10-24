import numpy as np
import matplotlib.pyplot as plt


def de_dphi(phi, theta, h):
    return 0.5 * np.sin(2*phi) - h * np.sin(theta - phi)

def d2e_dphi2(phi, theta, h):
    return np.cos(2*phi) + h * np.cos(theta - phi)

def magnetization(phi, theta):
    return np.cos(theta - phi)

def h_crit(theta):
    s = np.abs(np.sin(theta))**(2/3) + np.abs(np.cos(theta))**(2/3)
    return 1.0 / s**1.5


def Newton(phi0, theta, h, eps=1e-6, max_iter=1000, dphi_shift=0.1):

    phi = phi0
    for _ in range(max_iter):
        f  = de_dphi(phi, theta, h)
        fp = d2e_dphi2(phi, theta, h)


        if fp <= 0.0:
            phi = phi + dphi_shift

            phi = (phi + np.pi) % (2*np.pi) - np.pi
            continue

        dphi = -f / fp
        phi_new = phi + dphi
        if abs(dphi) < eps:
            phi = phi_new
            break
        phi = phi_new

    stable = d2e_dphi2(phi, theta, h) > 0
    return phi, stable


# Гистерезис
def hysteresis_loop(theta, h_max=1.5, n_points=2000, dphi_shift=0.1):

    h_arr = np.linspace(-h_max, h_max, n_points)

    h_up, m_up = [], []
    phi = theta + np.pi
    phi = (phi + np.pi) % (2*np.pi) - np.pi

    for h in h_arr:
        phi, stable = Newton(phi, theta, h, dphi_shift=dphi_shift)
        h_up.append(h)
        m_up.append(magnetization(phi, theta))

    h_down, m_down = [], []
    phi = theta  # phi0 = theta при h_max (п. 3.4.2, п.1)
    for h in h_arr[::-1]:
        phi, stable = Newton(phi, theta, h, dphi_shift=dphi_shift)
        h_down.append(h)
        m_down.append(magnetization(phi, theta))

    return (np.array(h_up), np.array(m_up),
            np.array(h_down[::-1]), np.array(m_down[::-1]))

def h_direct(phi, theta):

    denom = 2.0 * np.sin(theta - phi)
    with np.errstate(divide='ignore', invalid='ignore'):
        h = np.sin(2*phi) / denom
    return h


angles = [0, 30, 60, 90]

fig1, ax1 = plt.subplots(figsize=(8, 6))
for ang in angles:
    th = np.radians(ang)
    h_up, m_up, h_down, m_down = hysteresis_loop(th)
    ax1.plot(h_up, m_up, lw=1.8, label=f'θ = {ang}°')
    ax1.plot(h_down, m_down, lw=1.8)

ax1.set_xlabel('h')
ax1.set_ylabel('m')
ax1.set_title('Петли гистерезиса m(h)')
ax1.legend()
ax1.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

phi_arr = np.linspace(0, 2*np.pi, 1000)
hx_ast = -np.sin(phi_arr)**3
hz_ast =  np.cos(phi_arr)**3

fig2, ax2 = plt.subplots(figsize=(6, 6))
ax2.plot(hx_ast, hz_ast, lw=2)
ax2.set_xlabel('$h_x$')
ax2.set_ylabel('$h_z$')
ax2.set_title('Астроида Стопера-Вольфарта')
ax2.set_aspect('equal')
ax2.grid(True, alpha=0.3)
ax2.set_xlim(-1.2, 1.2)
ax2.set_ylim(-1.2, 1.2)
plt.tight_layout()
plt.show()


# Коэрцитивная сила
def coercive_field_numeric(theta, h_max=1.5, n_points=1000):
    h_up, m_up, h_down, m_down = hysteresis_loop(theta, h_max, n_points)

    hc_up = None
    for i in range(len(m_up)-1):
        if m_up[i] <= 0 <= m_up[i+1] or m_up[i] >= 0 >= m_up[i+1]:
            if m_up[i+1] != m_up[i]:
                hc_up = h_up[i] + (0 - m_up[i]) * (h_up[i+1]-h_up[i]) / (m_up[i+1]-m_up[i])
                break

    hc_down = None
    for i in range(len(m_down)-1):
        if m_down[i] <= 0 <= m_down[i+1] or m_down[i] >= 0 >= m_down[i+1]:
            if m_down[i+1] != m_down[i]:
                hc_down = h_down[i] + (0 - m_down[i]) * (h_down[i+1]-h_down[i]) / (m_down[i+1]-m_down[i])
                break

    if hc_up is not None and hc_down is not None:
        return 0.5 * (hc_up - hc_down)
    return np.nan

theta_deg = np.arange(0, 91, 2)
hc_num   = []
hc_theor = []

for deg in theta_deg:
    th = np.radians(deg)
    hc_theor.append(h_crit(th))
    try:
        hc_num.append(coercive_field_numeric(th))
    except Exception:
        hc_num.append(np.nan)

hc_num   = np.array(hc_num)
hc_theor = np.array(hc_theor)

fig3, ax3 = plt.subplots(figsize=(8, 5))
ax3.plot(theta_deg, hc_num,   lw=2, label='Численный расчёт')
ax3.plot(theta_deg, hc_theor, '--', lw=2, label='Теория')
ax3.set_xlabel('θ, градусы')
ax3.set_ylabel('$h_c$')
ax3.set_title('Коэрцитивная сила')
ax3.legend()
ax3.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
