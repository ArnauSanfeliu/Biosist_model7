import numpy as np, matplotlib.pyplot as plt
from scipy.signal import find_peaks
from Solve import solve
from cEquations import CESC

p = CESC.params
phi_H = p['delta'] * (1 + p['eta']) / (1 - p['eta'])
tH = p['Ta'] * np.log(p['phi'] / phi_H) / 12
d = solve(CESC, t_final=720)
t, I = np.array(d['t']) / 12, np.array(d['I'])
t_last = t[find_peaks(I, prominence=0.05)[0][-1]]

fig, (a, b) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True, layout='constrained')
a.plot(t, p['phi'] * np.exp(-t * 12 / p['Ta']), lw=2)
a.axhline(phi_H, color='gray', ls='--', label=rf'Threshold $\varphi_H$ = {phi_H:g}')
a.set_ylabel(r'Inflammatory drive $\varphi(t)$')
a.set_title(rf'$\varphi_0$ = {p["phi"]:g}, $T_a$ = {p["Ta"]:g} months')
b.plot(t, I, color='C3')
b.set_ylabel('Inflammation I'); b.set_xlabel('Time (years)')
for ax in (a, b):
    ax.axvline(tH, color='k', ls='--', lw=1, label=rf'$t_H$ = {tH:.1f} years')
    ax.axvline(t_last, color='k', ls=':', lw=1.5, label=f'Last relapse = {t_last:.1f} years')
    ax.set_xlim(0, t[-1]); ax.grid(ls=':')
a.legend()
fig.savefig('figures/phi_decay.png', dpi=200)
