import math
import numpy as np
import matplotlib.pyplot as plt

A   = 2.0e-11
K   = 4.0e4
Ms  = 1.7e6
mu0 = 4*math.pi*1e-7

Delta0 = math.sqrt(A/K)
delta0 = math.pi*Delta0
HK = 2*K/(mu0*Ms)

def solve_fd(h_perp, N=800, L=5*math.pi, tol=1e-12, maxit=100):
    xi = np.linspace(-L, L, N)
    d  = xi[1] - xi[0]
    d2 = d*d
    th = np.pi*(xi > 0).astype(float)
    th[0], th[-1] = 0.0, math.pi

    for it in range(maxit):
        F = np.zeros(N)
        F[1:-1] = (2.0*(th[2:] - 2.0*th[1:-1] + th[:-2])/d2
                   - np.sin(2.0*th[1:-1])
                   + h_perp*np.cos(th[1:-1]))

        diag = (-4.0/d2
                - 2.0*np.cos(2.0*th[1:-1])
                - h_perp*np.sin(th[1:-1]))
        rhs = -F[1:-1]
        m   = N - 2

        a = np.full(m, 2.0/d2)
        c = np.full(m, 2.0/d2)
        b = diag.copy()
        cp = np.zeros(m); dp = np.zeros(m)
        cp[0] = c[0]/b[0]; dp[0] = rhs[0]/b[0]
        for i in range(1, m):
            denom  = b[i] - a[i]*cp[i-1]
            cp[i]  = c[i]/denom
            dp[i]  = (rhs[i] - a[i]*dp[i-1])/denom
        delta = np.zeros(m)
        delta[-1] = dp[-1]
        for i in range(m-2, -1, -1):
            delta[i] = dp[i] - cp[i]*delta[i+1]
        th[1:-1] += delta
        if np.max(np.abs(delta)) < tol:
            break
    return xi, th

def width_01_09(xi, th):

    i1 = np.argmax(th > 0.1*math.pi)
    i2 = np.argmax(th > 0.9*math.pi)

    x1 = np.interp(0.1*math.pi, th[i1-1:i1+1], xi[i1-1:i1+1])
    x2 = np.interp(0.9*math.pi, th[i2-1:i2+1], xi[i2-1:i2+1])
    return x2 - x1

def center(xi, th):

    i = np.argmax(th > 0.5*math.pi)
    return np.interp(0.5*math.pi, th[i-1:i+1], xi[i-1:i+1])


xi, th0 = solve_fd(0.0)
th_an = 2.0*np.arctan(np.exp(xi))

w_num = width_01_09(xi, th0) * Delta0
w_an  = width_01_09(xi, th_an) * Delta0
w_frm = delta0
print("1")
print(f"Delta0 = {Delta0*1e9:.2f} нм,  delta0 = pi*Delta0 = {delta0*1e9:.2f} нм")
print(f"Ширина (0.1pi..0.9pi), численно : {w_num*1e9:.2f} нм")
print(f"Ширина (0.1pi..0.9pi), аналит. : {w_an*1e9:.2f} нм")
print(f"Ширина по формуле (4) delta0    : {w_frm*1e9:.2f} нм")
print(f"max|theta_num - theta_an| = {np.max(np.abs(th0-th_an)):.2e}")

plt.figure()
plt.plot(xi*Delta0*1e9, th0, 'o', ms=2, label='числ. θ(x)')
plt.plot(xi*Delta0*1e9, th_an, '-', lw=1, label='аналит. (3)')
plt.xlabel('x, нм'); plt.ylabel('θ'); plt.legend(); plt.grid()
plt.title('Задание 1: профиль θ(x) без поля'); plt.tight_layout()

plt.figure()
plt.plot(xi*Delta0*1e9, np.cos(th0), label='Mz/Ms = cos θ')
plt.plot(xi*Delta0*1e9, np.sin(th0), label='Mx/Ms = sin θ')
plt.xlabel('x, нм'); plt.ylabel('M/Ms'); plt.legend(); plt.grid()
plt.title('Задание 1: компоненты намагниченности'); plt.tight_layout()


h_list = [0.05, 0.1, 0.2]

print("2, 3")
print(f"{'H⊥/HK':>8} {'δ/δ0 (0.1π..0.9π)':>22} {'центр, нм':>12}")
print("-"*46)

plt.figure()
plt.plot(xi*Delta0*1e9, th0, 'k-', lw=1, label='H⊥=0')
rows = []
for hp in h_list:
    xi_h, th_h = solve_fd(hp)
    w_h   = width_01_09(xi_h, th_h) * Delta0
    ratio = w_h / delta0
    c     = center(xi_h, th_h) * Delta0 * 1e9
    rows.append((hp, ratio, c))
    print(f"{hp:8.2f} {ratio:22.6f} {c:12.3e}")
    plt.plot(xi_h*Delta0*1e9, th_h, '--', lw=1, label=f'H⊥={hp}HK')
plt.xlabel('x, нм'); plt.ylabel('θ'); plt.legend(); plt.grid()
plt.title('Задание 2: деформация профиля поперечным полем'); plt.tight_layout()


plt.figure()
hs = np.array([r[0] for r in rows]); rs = np.array([r[1] for r in rows])
plt.plot(hs, rs, 'o-', label='числ.')
plt.plot(hs, 1 + 0.0*hs, 'k--', lw=1, label='1 (оценка O(h⊥²)≈0)')
plt.xlabel('H⊥/HK'); plt.ylabel('δ/δ0'); plt.legend(); plt.grid()
plt.title('Задание 3: δ(H⊥)/δ0'); plt.tight_layout()

plt.show()