import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm

N_theta = 200
N_phi   = 200

theta = np.linspace(0, np.pi, N_theta)
phi   = np.linspace(0, 2*np.pi, N_phi)
Theta, Phi = np.meshgrid(theta, phi)

W = np.sin(Theta)**2

C = 0.1
R = W + C

X = R * np.sin(Theta) * np.cos(Phi)
Y = R * np.sin(Theta) * np.sin(Phi)
Z = R * np.cos(Theta)

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

surf = ax.plot_surface(
    X, Y, Z,
    facecolors=cm.viridis(W / W.max()),   # цвет = значение энергии
    rstride=2, cstride=2,
    linewidth=0, antialiased=True, alpha=0.95
)


for th, lbl in [(0.0, r'min $\theta=0$'), (np.pi, r'min $\theta=\pi$')]:
    xm = C * np.sin(th) * np.cos(0)
    ym = C * np.sin(th) * np.sin(0)
    zm = C * np.cos(th)
    ax.scatter([xm], [ym], [zm], color='red', s=80,
               edgecolor='k', zorder=10, label=lbl)

xb = (1 + C) * np.cos(0)
yb = (1 + C) * np.sin(0)
zb = 0.0
ax.scatter([xb], [yb], [zb], color='yellow', s=80,
           edgecolor='k', zorder=10, label=r'barrier $\theta=\pi/2$')

ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title(
    r'Плотность энергии одноосной анизотропии: '
    r'$\tilde{w}=\sin^2\theta$  ($K_1>0,\;K_2=0$)'
)
ax.set_box_aspect([1, 1, 1])
ax.legend(loc='upper right', fontsize=9)

fig.colorbar(surf, ax=ax, shrink=0.6, pad=0.1,
             label=r'$\tilde{w}/\,\tilde{w}_{max}$')

plt.tight_layout()
plt.savefig('uniaxial_K1_positive_3D.png', dpi=200)
plt.show()