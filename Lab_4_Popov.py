import numpy as np
import matplotlib.pyplot as plt

TC, TN = 300.0, 280.0
aP, bP = 5e-4, 5e-8
aM, bM = 30.0, 300.0
kappa = -1e-3
assert kappa**2 < bP * bM

def alpha_P(T): return aP * (T - TC)
def alpha_M(T): return aM * (T - TN)

def calc_PF(T): return 0.0, 0.0
def calc_FE(T):
    ap = alpha_P(T)
    return (None if ap >= 0 else (-ap/bP, 0.0))
def calc_FM(T):
    am = alpha_M(T)
    return (None if am >= 0 else (0.0, -am/bM))
def calc_ME(T):
    ap, am = alpha_P(T), alpha_M(T)
    D = bP*bM - kappa**2
    return ((-ap*bM + kappa*am)/D, (-am*bP + kappa*ap)/D)

def hessian(P2, M2, T):
    ap, am = alpha_P(T), alpha_M(T)
    P, M = np.sqrt(max(P2,0)), np.sqrt(max(M2,0))
    Fpp = ap + 3*bP*P2 + kappa*M2
    Fmm = am + 3*bM*M2 + kappa*P2
    Fpm = 2*kappa*P*M
    return Fpp, Fmm, Fpm

def is_stable(P2, M2, T):
    if P2 is None or M2 is None or P2 < 0 or M2 < 0:
        return False
    Fpp, Fmm, Fpm = hessian(P2, M2, T)
    return Fpp > 0 and Fpp*Fmm - Fpm**2 > 0

def susceptibilities(P2, M2, T):

    Fpp, Fmm, Fpm = hessian(P2, M2, T)
    Delta = Fpp*Fmm - Fpm**2
    if Delta <= 0:
        return np.nan, np.nan
    return Fmm/Delta, Fpp/Delta

T_arr = np.arange(0.0, 350.0 + 0.25, 0.25)
Pz_arr  = np.zeros_like(T_arr)
Mz_arr  = np.zeros_like(T_arr)
chi_e   = np.full_like(T_arr, np.nan)
chi_m   = np.full_like(T_arr, np.nan)
phase   = np.empty(len(T_arr), dtype=object)

phases = [("ПФ", calc_PF), ("СЭ", calc_FE), ("МФ", calc_FM), ("МФФ", calc_ME)]

for i, T in enumerate(T_arr):
    chosen = None
    for name, f in phases:
        r = f(T)
        if r is None: continue
        P2, M2 = r
        if is_stable(P2, M2, T):
            chosen = (name, P2, M2); break
    if chosen is None:
        chosen = ("ПФ", 0.0, 0.0)
    name, P2, M2 = chosen
    phase[i] = name
    Pz_arr[i] = np.sqrt(max(P2,0))
    Mz_arr[i] = np.sqrt(max(M2,0))
    ce, cm = susceptibilities(P2, M2, T)
    chi_e[i], chi_m[i] = ce, cm

Pz_plot = Pz_arr / 3000.0

fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(10, 8), sharex=True,
                                     gridspec_kw={'height_ratios':[1,1.4]})


ax_top.plot(T_arr, Pz_plot, 'b-', lw=2, label=r'$P_z$, мкКл/см$^2$')
ax_top.set_ylabel(r'$P_z$, мкКл/см$^2$', color='b')
ax_top.tick_params(axis='y', labelcolor='b')
ax2 = ax_top.twinx()
ax2.plot(T_arr, Mz_arr, 'r-', lw=2, label=r'$M_z$, Гс')
ax2.set_ylabel(r'$M_z$, Гс', color='r')
ax2.tick_params(axis='y', labelcolor='r')
for x, c, ls in [(TC,'b','--'),(TN,'r','--'),(285,'r',':')]:
    ax_top.axvline(x, color=c, ls=ls, alpha=0.6)
ax_top.set_title('Параметры порядка и восприимчивости')
ax_top.grid(alpha=0.3)

ax_bot.semilogy(T_arr, np.abs(chi_e), 'b-', lw=2, label=r'$|\chi_e|$')
ax_bot.semilogy(T_arr, np.abs(chi_m), 'r-', lw=2, label=r'$|\chi_m|$')
for x, c, ls in [(TC,'b','--'),(TN,'r','--'),(285,'r',':')]:
    ax_bot.axvline(x, color=c, ls=ls, alpha=0.6)
ax_bot.set_xlabel('T, K')
ax_bot.set_ylabel(r'$\chi$ (СГС, лог. шкала)')
ax_bot.legend(loc='upper right')
ax_bot.grid(alpha=0.3, which='both')

plt.tight_layout()
plt.savefig('susceptibilities.png', dpi=150)
plt.show()


print("Фазовая диаграмма:")
for name, _ in phases:
    m = (phase == name)
    if m.any():
        print(f"  {name}: T ∈ [{T_arr[m].min():.1f}, {T_arr[m].max():.1f}] K")

idx_peak = np.nanargmax(np.abs(chi_m))
print(f"Пик |chi_m| при T ≈ {T_arr[idx_peak]:.2f} K")
# Температура излома chi_e (максимум |d chi_e/dT|)
dchi = np.abs(np.gradient(chi_e, T_arr))
dchi[~np.isfinite(dchi)] = 0
idx_kink = np.argmax(dchi)
print(f"Излом chi_e при T ≈ {T_arr[idx_kink]:.2f} K")