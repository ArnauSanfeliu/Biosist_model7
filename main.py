"""
Functions to graph different figure types: concentration over time,
concentration according to some parameter, steady state analysis,
bifurcation analysis, etc.
"""
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict
from typing import Callable
from scipy.signal import find_peaks

from cEquations import PAPER, CESC, CESCH
from Solve import solve, steady_state, limit_cycle, cycle_maxima, period_grid
from cUtilities import load_patients, DotBar
from cModelSpec import ModelSpec

def figure3(spec=PAPER.with_params(r=0.5, eta=0.7, delta=1.0),
            param_range=np.arange(0.01, 10, 0.01),
            phi_orbits=np.linspace(5, 10, 14),
            phi_inset=np.arange(5.8, 25.01, 0.4)):
    p = spec.params
    phi_star = p['delta'] * (1 + p['eta'])                 # BP
    phi_hb = p['delta'] * (1 + p['eta']) / (1 - p['eta'])   # HB
    colors = {'1,0': '#1f3fbf', '0,0': 'black', '*,*': '#1e6b2f'}

    # ---------- equilibris agrupats per branca ----------
    branches = defaultdict(list)
    for name, (M, I), stable, phi in steady_state(spec, param_range, param_name='phi'):
        if stable is None:
            continue
        if name == '*,*' and phi <= p['delta']:            # evita la singularitat a phi = delta
            continue
        branches[name].append((phi, M, I, stable))

    # ---------- cicles límit ----------
    # més dens a prop de la HB, on l'amplitud creix com sqrt(phi - phi_hb)
    phi_cycles = phi_hb + np.r_[np.geomspace(0.002, 0.3, 12), np.arange(0.4, 10 - phi_hb + 0.01, 0.2)]
    maxima = cycle_maxima(spec, 'phi', phi_cycles)
    max_M, max_I = maxima['M'], maxima['I']

    # ---------- figura ----------
    fig, ((axA, axB), (axC, axD)) = plt.subplots(2, 2, figsize=(13, 10))
    axB.set_prop_cycle(color=['k', 'g', 'b', 'r', 'gold', 'c'])
    axD.set_prop_cycle(color=['k', 'g', 'b', 'r', 'gold', 'c'])

    for ax, idx in ((axA, 1), (axC, 2)):
        for name, rows in branches.items():
            rows = np.array(rows)
            phi, y, stable = rows[:, 0], rows[:, idx], rows[:, 3].astype(bool)
            uns = ~stable
            uns[1:] |= uns[:-1].copy(); uns[:-1] |= uns[1:].copy()   # tanca el forat als canvis d'estabilitat
            ax.plot(phi, np.where(stable, y, np.nan), '-', color=colors[name], lw=1.5)
            ax.plot(phi, np.where(uns, y, np.nan), '--', color=colors[name], lw=1.5)

        # màxims dels cicles (vermell), començant al punt HB
        M_hb = p['delta'] * p['eta'] / (phi_hb - p['delta'])
        I_hb = p['r'] * p['eta'] * (phi_hb - phi_star) / (phi_hb - p['delta'])**2
        y_hb = M_hb if idx == 1 else I_hb
        ax.plot(np.r_[phi_hb, phi_cycles], np.r_[y_hb, max_M if idx == 1 else max_I], 'r-', lw=1.5)

        # marcadors BP i HB
        y_bp = 1 if idx == 1 else 0
        ax.plot(phi_star, y_bp, 's', mfc='white', mec='k', ms=5)
        ax.plot(phi_hb, y_hb, 's', color='darkred', ms=5)
        ax.annotate('BP', (phi_star, y_bp), xytext=(-18, -14), textcoords='offset points')
        ax.annotate('HB', (phi_hb, y_hb), xytext=(-18, -14), textcoords='offset points')

        ax.set_xlim(0, 10); ax.set_xlabel('φ')
        ax.grid(ls=':', color='gray')

    axA.set_ylim(-0.05, 1.05); axA.set_ylabel('M')
    axC.set_ylim(-0.05, 0.52); axC.set_ylabel('I')

    # ---------- B, D: un període normalitzat per cada phi ----------
    for phi in phi_orbits:
        out, T = limit_cycle(spec.with_params(phi=phi), t_final=1000, tail=200)
        t, M, I = out['t'], out['M'], out['I']
        i0 = np.argmax(M[:int(T / 0.05) + 1])            # primer màxim de M
        start = i0 - int(0.22 * T / 0.05)                 # col·loca'l a t/T = 0.22
        if start < 0:
            start += int(T / 0.05)
        sl = slice(start, start + int(T / 0.05) + 1)
        tt = (t[sl] - t[sl][0]) / T
        line, = axB.plot(tt, M[sl])
        axD.plot(tt, I[sl], color=line.get_color())

    for ax, lab in ((axB, 'M'), (axD, 'I')):
        ax.set_xlim(0, 1); ax.set_ylim(bottom=0)
        ax.set_xlabel('t / T'); ax.set_ylabel(lab)
        ax.grid(ls=':', color='gray')

    # ---------- inset: freqüència 1/T vs phi ----------
    ins = axA.inset_axes([0.4, 0.5, 0.45, 0.4])
    ins.plot(phi_inset, [1 / limit_cycle(spec.with_params(phi=ph), t_final=1000, tail=200)[1] for ph in phi_inset], 'r-')
    ins.set_xlabel('φ'); ins.set_ylabel('1/T')

    for ax, letter in zip((axA, axB, axC, axD), 'ABCD'):
        ax.text(0.97, 0.95, letter, transform=ax.transAxes, ha='right', va='top', fontsize=16)

    plt.tight_layout(); plt.show()
        

def figure4(spec=PAPER.with_params(r=0.5, eta=0.7, delta=1.0, phi=3),
            param_range=np.arange(-0.1, 2.1, 0.01),
            eta_orbits=np.linspace(0.48, 0.08, 18)):
    p = spec.params
    eta_star = p['phi']/p['delta'] - 1                              # BP
    eta_hb = (p['phi'] - p['delta']) / (p['phi'] + p['delta'])      # HB
    colors = {'1,0': '#37409A', '0,0': '#231F20', '*,*': '#186634'}

    # ---------- equilibris agrupats per branca ----------
    branches = defaultdict(list)
    for name, (M, I), stable, eta in steady_state(spec, param_range, param_name='eta'):
        if stable is None:
            continue
        branches[name].append((eta, M, I, stable))

    # ---------- cicles límit: per a eta < eta_hb ----------
    # més dens a prop de la HB; no baixis de ~0.04 (a eta -> 0 la simulació divergeix)
    eta_cycles = eta_hb - np.r_[np.geomspace(0.002, 0.1, 10), np.arange(0.12, eta_hb - 0.04, 0.02)]
    max_M = cycle_maxima(spec, 'eta', eta_cycles, tail=600)['M']

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13, 5))
    axB.set_prop_cycle(color=['k', 'g', 'b', 'r', 'gold', 'c'])

    # ---------- A: diagrama de bifurcació ----------
    for name, rows in branches.items():
        rows = np.array(rows)
        eta, y, stable = rows[:, 0], rows[:, 1], rows[:, 3].astype(bool)
        uns = ~stable
        uns[1:] |= uns[:-1].copy(); uns[:-1] |= uns[1:].copy()   # tanca el forat als canvis d'estabilitat
        axA.plot(eta, np.where(stable, y, np.nan), '-', color=colors[name], lw=1.5)
        axA.plot(eta, np.where(uns, y, np.nan), '--', color=colors[name], lw=1.5)

    # màxims dels cicles (vermell), començant al punt HB
    M_hb = p['delta'] / (p['phi'] + p['delta'])
    axA.plot(np.r_[eta_hb, eta_cycles], np.r_[M_hb, max_M], 'r-', lw=1.5, color='#ED1E24')

    # marcadors BP i HB
    axA.plot(eta_star, 1, 's', mfc='white', mec='k', ms=5)
    axA.plot(eta_hb, M_hb, 's', color='darkred', ms=5)
    axA.annotate('BP', (eta_star, 1), xytext=(-20, 6), textcoords='offset points')
    axA.annotate('HB', (eta_hb, M_hb), xytext=(0, -14), textcoords='offset points')

    axA.set_xlim(-0.1, 2.1); axA.set_xlabel('η')
    axA.set_ylim(-0.05, 1.05); axA.set_ylabel('M')
    axA.grid(ls=':', color='gray')

    # ---------- B: PNA (període normalitzat i alineat) ----------
    dt = 0.05
    for eta in eta_orbits:
        out, T = limit_cycle(spec.with_params(eta=eta), t_final=2000, tail=600)
        t, M = out['t'], out['M']
        nT = int(T / dt)                                  # mostres per període
        i0 = np.argmax(M[:nT + 1])                        # 1) primer màxim de M
        start = i0 - int(0.22 * nT)                       # 2) col·loca'l a t/T = 0.22
        if start < 0:
            start += nT
        sl = slice(start, start + nT + 1)                 # 3) retalla un període
        tt = (t[sl] - t[sl][0]) / T                       # 4) normalitza el temps
        axB.plot(tt, M[sl])

    axB.set_xlim(0, 1); axB.set_ylim(0, 1.02)
    axB.set_xlabel('t / T'); axB.set_ylabel('M')
    axB.grid(ls=':', color='gray')

    axA.text(0.97, 0.05, 'A', transform=axA.transAxes, ha='right', va='bottom', fontsize=16)
    axB.text(0.97, 0.95, 'B', transform=axB.transAxes, ha='right', va='top', fontsize=16)

    plt.tight_layout()
    plt.show()


def _contour_labels(ax, cs):
    """Contour labels drawn on top of the line with a tight white box,
    instead of cutting the line (avoids big gaps on coarse grids)."""
    for t in ax.clabel(cs, inline=False, fmt=lambda v: f'T={v:g}', fontsize=8):
        t.set_bbox(dict(fc='white', ec='none', pad=0.3))


def figure6(levels=(28.3, 32, 35.7, 38.4, 41.2, 46, 47.3), n=22, r=0.5,
            delta_A=1.0, eta_B=0.1, t_final=1500, dt=0.2):
    """Iso-period curves of the limit cycles (paper, figure 6).

    The grid follows the Hopf line: for each eta (A) or delta (B), phi goes from
    just above phi_HB with log spacing, where the period changes fastest. The
    Hopf line itself is added with its analytical period T_H = 2*pi/sqrt(r*delta*eta).
    """
    phi_hb = lambda delta, eta: delta * (1 + eta) / (1 - eta)
    T_hb = lambda delta, eta: 2 * np.pi / np.sqrt(r * delta * eta)
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13, 5))

    # ---------- A: pla (phi, eta), delta fix ----------
    d = delta_A
    etas = np.linspace(0.02, 0.12, n)
    ETA, OFF = np.meshgrid(etas, np.geomspace(1e-3, 0.4, n), indexing='ij')
    PHI = phi_hb(d, ETA) + OFF                                  # sempre per sobre de Hopf
    TA = period_grid(PAPER.with_params(r=r, delta=d), 'phi', PHI, 'eta', ETA,
                     t_final=t_final, dt=dt)
    # afegeix la línia de Hopf (desplaçament 0) amb el període analític
    ETA, PHI, TA = np.c_[etas, ETA], np.c_[phi_hb(d, etas), PHI], np.c_[T_hb(d, etas), TA]
    _contour_labels(axA, axA.contour(PHI, ETA, TA, levels=levels, cmap='turbo'))
    eta_bp = (2*np.pi/np.array(levels))**2 / (r*d)              # BP: on T_H = T
    axA.plot(phi_hb(d, eta_bp), eta_bp, 's', mfc='white', mec='k')
    axA.set_xlim(1.05, 1.35); axA.set_ylim(0.02, 0.12)
    axA.set_xlabel('φ'); axA.set_ylabel('η'); axA.set_title(f'δ = {d}')

    # ---------- B: pla (delta, phi), eta fix ----------
    eta = eta_B
    deltas = np.linspace(0.2, 1.4, n)
    DEL, OFF = np.meshgrid(deltas, np.geomspace(1e-3, 1.0, n), indexing='ij')
    PHI = phi_hb(DEL, eta) + OFF
    TB = period_grid(PAPER.with_params(r=r, eta=eta), 'delta', DEL, 'phi', PHI,
                     t_final=t_final, dt=dt)
    DEL, PHI, TB = np.c_[deltas, DEL], np.c_[phi_hb(deltas, eta), PHI], np.c_[T_hb(deltas, eta), TB]
    _contour_labels(axB, axB.contour(DEL, PHI, TB, levels=levels, cmap='turbo'))
    d_bp = (2*np.pi/np.array(levels))**2 / (r*eta)
    axB.plot(d_bp, phi_hb(d_bp, eta), 's', mfc='white', mec='k')
    axB.set_xlim(0, 1.4); axB.set_ylim(0, 1.4)
    axB.set_xlabel('δ'); axB.set_ylabel('φ'); axB.set_title(f'η = {eta}')

    for ax in (axA, axB):
        ax.grid(ls=':', color='gray')
    plt.tight_layout(); plt.show()


def figure2(spec=PAPER, phis=(0.2, 0.45, 0.7)):
    plt.figure(figsize=(13, 5))
    for i, phi in enumerate(phis):
        data = solve(spec.with_params(phi=phi))

        t = data.get('t')
        M = data.get('M')
        I = data.get('I')

        plt.subplot(1, 3, i+1)
        plt.plot(t, M, label='[M]', color='#053E80')
        plt.plot(t, I, label='[I]', color='#75C8C0')
        plt.title('M,I concentration through time')
        plt.xlabel('Time (months)')
        plt.ylabel('[M],[I]')
        plt.legend()

    plt.tight_layout()
    plt.show()


def figure7(path='12918_2010_719_MOESM3_ESM.XLS',
            fits={3: dict(r=0.94, phi=0.50, delta=0.10, eta=0.67, I0=0.38),
                  6: dict(r=0.90, phi=0.55, delta=0.12, eta=0.64, I0=0.63),
                  8: dict(r=0.83, phi=0.38, delta=0.13, eta=0.48, I0=0.61),
                  9: dict(r=0.61, phi=0.43, delta=0.30, eta=0.14, I0=0.42)},
            noise=0.2, seed=0, spec=PAPER):
    data = load_patients(path)
    months = np.arange(0, 48)                 # el primer mes de dades es col·loca a t = 0, com al paper
    rng = np.random.default_rng(seed)
    colors = {'CEL': '#1f77b4', 'EDSS': '#8DC63F', 'RELAPSES': '#A020F0'}
    C_MODEL, C_CEL = '#1f77b4', '0.55'

    # figura més ampla + marges i separació entre columnes perquè el text de paràmetres respiri
    fig = plt.figure(figsize=(19, 11), layout='constrained')
    fig.get_layout_engine().set(w_pad=0.25, h_pad=0.12, wspace=0.0, hspace=0.04)
    figA, figB = fig.subfigures(1, 2, width_ratios=[1.4, 1], wspace=0.08)

    def clean(ax):
        ax.set_xlim(0, 48)
        ax.set_xticks(range(0, 49, 12))
        ax.grid(alpha=0.25, lw=0.6)
        ax.spines[['top', 'right']].set_visible(False)

    # ---------- A: dades crues, 9 pacients x (CEL, EDSS, brots) ----------
    axesA = figA.subplots(len(data), 3)
    for i, p in enumerate(sorted(data)):
        for j, key in enumerate(('CEL', 'EDSS', 'RELAPSES')):
            ax = axesA[i, j]
            ax.plot(months, data[p][key], color=colors[key], lw=1.1)
            ax.set_title(f'Patient {p}', fontsize=8, pad=2, loc='left', fontweight='bold')
            ax.set_ylabel(key.lower() if key == 'RELAPSES' else key, fontsize=7)
            if key == 'RELAPSES':
                ax.set_ylim(-0.05, 1.05)          # pacients sense brots: eix 0-1 igualment
            clean(ax)
            ax.tick_params(labelsize=6)
            if i == len(data) - 1:
                ax.set_xlabel('Months', fontsize=8)
    figA.suptitle('A', fontsize=15, fontweight='bold', x=0.02, ha='left')

    # ---------- B: model ajustat vs CEL normalitzat ----------
    axesB = figB.subplots(len(fits), 1)
    for ax, (p, f) in zip(axesB, fits.items()):
        cel = data[p]['CEL'] / data[p]['CEL'].max()          # normalitza per pacient

        f = dict(f); I0 = f.pop('I0')
        # M0 = primer valor de CEL normalitzat (així comencen les corbes del paper); I0 ajustat
        d = solve(spec.with_params(**f).with_initial(M=cel[0], I=I0), t_final=48, dt=0.05)
        t, M = np.array(d['t']), np.array(d['M'])

        # soroll gaussià additiu als punts mensuals (sigma = 20% del màxim normalitzat)
        M_months = np.interp(months, t, M)
        M_noisy = M_months + rng.normal(0, noise * cel.max(), size=months.size)

        ax.plot(months, cel, 'o-', color=C_CEL, mfc='white', ms=3, lw=0.8, label='CEL')
        ax.plot(months, M_noisy, '-', color=C_MODEL, lw=1.1, alpha=0.75, label='M (noise)')
        ax.plot(t, M, '--', color=C_MODEL, lw=1.8, label='M (no noise)')

        ax.set_title(f'Patient {p}', fontsize=10, loc='left', fontweight='bold')
        ax.set_ylim(0, 1.05)
        clean(ax)
        ax.tick_params(labelsize=8)
        ax.text(1.04, 0.5, '\n'.join([f'r = {f["r"]:.2f}', f'φ = {f["phi"]:.2f}',
                                      f'δ = {f["delta"]:.2f}', f'η = {f["eta"]:.2f}',
                                      f'$I_0$ = {I0:.2f}']),
                transform=ax.transAxes, va='center', fontsize=8.5, linespacing=1.4,
                bbox=dict(boxstyle='round,pad=0.45', fc='0.97', ec='0.85', lw=0.6))
    axesB[-1].set_xlabel('Time (months)')
    axesB[-1].legend(loc='upper center', bbox_to_anchor=(0.5, -0.38), ncol=3,
                     fontsize=8, frameon=False)
    figB.supylabel('Myelin, CEL (normalised)', fontsize=10)
    figB.suptitle('B', fontsize=15, fontweight='bold', x=0.02, ha='left')

    plt.show()


def comparaison_7(path='12918_2010_719_MOESM3_ESM.XLS',
            fits={3: dict(r=0.94, phi=0.50, delta=0.10, eta=0.67, I0=0.38),
                  6: dict(r=0.90, phi=0.55, delta=0.12, eta=0.64, I0=0.63),
                  8: dict(r=0.83, phi=0.38, delta=0.13, eta=0.48, I0=0.61),
                  9: dict(r=0.61, phi=0.43, delta=0.30, eta=0.14, I0=0.42)},
            noise=0.2, seed=0, paper=PAPER, cesc=CESC):
    data = load_patients(path)
    t_final = 48
    months = np.arange(0, t_final)                 # el primer mes de dades es col·loca a t = 0, com al paper
    rng = np.random.default_rng(seed)

    C_PAPER, C_EXT, C_CEL = '#1f77b4', '#ec8633', '0.55'

    # figura més ampla + marges i separació entre columnes perquè el text de paràmetres respiri
    fig = plt.figure(figsize=(19, 11), layout='constrained')
    fig.get_layout_engine().set(w_pad=0.25, h_pad=0.12, wspace=0.0, hspace=0.04)
    figA, figB, figC = fig.subfigures(1, 3, width_ratios=[1, 1, 1.1], wspace=0.08)

    def style(ax, p, f, I0, t_final):
        ax.set_title(f'Patient {p}', fontsize=10, loc='left', fontweight='bold')
        ax.set_xlim(0, t_final); ax.set_ylim(0, 1.05)
        ax.set_xticks(range(0, 49, 12))
        ax.grid(alpha=0.25, lw=0.6)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.text(1.04, 0.5, '\n'.join([f'r = {f["r"]:.2f}', f'φ = {f["phi"]:.2f}',
                                      f'δ = {f["delta"]:.2f}', f'η = {f["eta"]:.2f}',
                                      f'$I_0$ = {I0:.2f}']),
                transform=ax.transAxes, va='center', fontsize=8.5, linespacing=1.4,
                bbox=dict(boxstyle='round,pad=0.45', fc='0.97', ec='0.85', lw=0.6))

    def finish(subfig, axes, title, ncol):
        axes[-1].set_xlabel('Time (months)')
        axes[-1].legend(loc='upper center', bbox_to_anchor=(0.5, -0.38), ncol=ncol,
                        fontsize=8, frameon=False)
        subfig.supylabel('Myelin, CEL (normalised)', fontsize=10)
        subfig.suptitle(title, fontsize=15, fontweight='bold', x=0.02, ha='left')

    # ---------- A: dades crues, 9 pacients x (CEL, EDSS, brots) ----------
    axesA = figA.subplots(len(fits), 1)
    for ax, (p, f) in zip(axesA, fits.items()):
        cel = data[p]['CEL'] / data[p]['CEL'].max()          # normalitza per pacient

        f = dict(f); I0 = f.pop('I0')
        # M0 = primer valor de CEL normalitzat (així comencen les corbes del paper); I0 ajustat
        d = solve(paper.with_params(**f).with_initial(M=cel[0], I=I0), t_final=48, dt=0.05)
        t, M = np.array(d['t']), np.array(d['M'])

        # soroll gaussià additiu als punts mensuals (sigma = 20% del màxim normalitzat)
        M_months = np.interp(months, t, M)
        M_noisy = M_months + rng.normal(0, noise * cel.max(), size=months.size)

        ax.plot(months, cel, 'o-', color=C_CEL, mfc='white', ms=3, lw=0.8, label='CEL')
        ax.plot(months, M_noisy, '-', color=C_PAPER, lw=1.1, alpha=0.75, label='M (noise)')
        ax.plot(t, M, '--', color=C_PAPER, lw=1.8, label='M (no noise)')
        style(ax, p, f, I0, t_final)
    finish(figA, axesA, 'Paper', ncol=3)

    # ---------- B: model ajustat vs CEL normalitzat ----------
    axesB = figB.subplots(len(fits), 1)
    for ax, (p, f) in zip(axesB, fits.items()):
        cel = data[p]['CEL'] / data[p]['CEL'].max()          # normalitza per pacient

        f = dict(f); I0 = f.pop('I0')
        d = solve(cesc.with_params(**f).with_initial(M=cel[0], I=I0), t_final=48, dt=0.05)
        t, M = np.array(d['t']), np.array(d['M'])

        M_months = np.interp(months, t, M)
        M_noisy = M_months + rng.normal(0, noise * cel.max(), size=months.size)

        ax.plot(months, cel, 'o-', color=C_CEL, mfc='white', ms=3, lw=0.8, label='CEL')
        ax.plot(months, M_noisy, '-', color=C_EXT, lw=1.1, alpha=0.75, label='M (noise)')
        ax.plot(t, M, '--', color=C_EXT, lw=1.8, label='M (no noise)')
        style(ax, p, f, I0, t_final)
    finish(figB, axesB, 'Extension', ncol=3)

    # ---------- C: model comparaisons ----------
    t_final = 48
    months = np.arange(0, t_final)
    axesC = figC.subplots(len(fits), 1)
    for ax, (p, f) in zip(axesC, fits.items()):
        cel = data[p]['CEL'] / data[p]['CEL'].max()       

        f = dict(f); I0 = f.pop('I0')
        d_paper = solve(paper.with_params(**f).with_initial(M=cel[0], I=I0), t_final=t_final, dt=0.05)
        d_cesc = solve(cesc.with_params(**f).with_initial(M=cel[0], I=I0), t_final=t_final, dt=0.05)
        t, M_paper = np.array(d_paper['t']), np.array(d_paper['M'])
        t, M_cesc = np.array(d_cesc['t']), np.array(np.array(d_cesc['M'])*(1-np.array(d_cesc['D'])))

        M_noisy_paper = np.interp(months, t, M_paper) + rng.normal(0, noise * cel.max(), size=months.size)
        M_noisy_cesc = np.interp(months, t, M_cesc) + rng.normal(0, noise * cel.max(), size=months.size)

        ax.plot(months, cel, 'o-', color=C_CEL, mfc='white', ms=3, lw=0.8, label='CEL')
        ax.plot(months, M_noisy_paper, '-', color=C_PAPER, lw=1.1, alpha=0.75, label='M paper (noise)')
        ax.plot(months, M_noisy_cesc, '-', color=C_EXT, lw=1.1, alpha=0.75, label='M extension (noise)')
        ax.plot(t, M_paper, '--', color=C_PAPER, lw=1.8, label='M paper (no noise)')
        ax.plot(t, M_cesc, '--', color=C_EXT, lw=1.8, label='M extension (no noise)')
        style(ax, p, f, I0, t_final)
    finish(figC, axesC, 'Comparison', ncol=2)

    plt.show()


def phi_bif(spec=CESC, t_final=600):
    phis = [0.5, 0.8, 1.5]
    fig = plt.figure(layout='constrained', figsize=(12,5))
    figA, figB = fig.subfigures(1,2)

    axA = figA.subplots()
    for phi in phis:
        data = solve(spec.with_params(phi=phi), t_final=t_final)

        t = np.array(data.get('t')) 
        M = np.array(data.get('M')) 
        D = np.array(data.get('D'))
        I = np.array(data.get('I'))

        G = M*(1 - D)
        B = 1 - G - D 
        OD = 1 - G

        peaks, _ = find_peaks(OD, prominence=0.05)        # ignora les oscil·lacions petites prop de HB
        t_last = t[peaks[-1]] if len(peaks) else np.nan

        idx = np.where(t == t_last)[0]
        y_last = OD[idx][0]  # Valor de OD en t_last
        axA.plot(t, OD, marker='o', markevery=idx, mfc='white', mec='k', ms=8)
        axA.vlines(t_last, ymin=0, ymax=y_last, ls=':', color='gray', alpha=0.5)

    axA.set_ylim(0, 1.02)
    axA.set_xlim(0, t_final)
    axA.set_xlabel('Time')
    axA.set_ylabel('OD')
    axA.set_title('Transient visualisation of the OD through time in different disease intensities')


    phis = np.linspace(0.5,2.5,60)
    t_vals = []
    y_vals = []

    for phi in phis:
        data = solve(spec.with_params(phi=phi), t_final=t_final)

        t = np.array(data.get('t')) 
        M = np.array(data.get('M')) 
        D = np.array(data.get('D'))
        OD = 1 - M*(1 - D)

        peaks, _ = find_peaks(OD, prominence=0.05)        # ignora les oscil·lacions petites prop de HB
        t_last = t[peaks[-1]] if len(peaks) else np.nan
        t_vals.append(t_last)

        idx = np.where(t == t_last)[0]
        y_last = OD[idx][0]  # Valor de OD en t_last
        y_vals.append(y_last)

    axB, axC = figB.subplots(2,1, sharex=True)
    
    axB.plot(phis, t_vals)
    axB.set_ylabel('Last oscillation time')
    axB.set_title('Last oscillation time values on phi')

    axC.plot(phis,y_vals)
    axC.set_xlabel('φ')
    axC.set_ylabel('Last remission peak value')
    axC.set_title('Last remission peak value on phi')

    plt.suptitle('Analysis of the effect of Phi on relapses')
    plt.show()


def transient(spec=CESC, phis=(0.2, 0.45, 0.7), debug=False):
    plt.figure(figsize=(13, 5))
    for i, phi in enumerate(phis):
        if debug:
            data = solve(spec.with_params(phi=phi, a=0, b=0, Ta=10**12), t_final=600)
        else:
            data = solve(spec.with_params(phi=phi), t_final=600)


        t = np.array(data.get('t'))                      # CHANGED: array, to index it with peaks
        M = data.get('M')
        I = np.array(data.get('I'))                      # CHANGED
        D = data.get('D')
        G = np.array(M)*(1-np.array(D))
        B = 1 - np.array(G) - np.array(D)

        peaks, _ = find_peaks(I, prominence=0.05)        # ignora les oscil·lacions petites prop de HB
        t_last = t[peaks[-1]] if len(peaks) else np.nan

        plt.subplot(1, 3, i+1)
        # plt.plot(t, G, label='[G]', color='#3E8A34')
        # plt.plot(t, B, label='[B]', color="#C27430")
        # plt.plot(t, D, label='[D]', color="#A71717")
        plt.plot(t, I, label='[I]', color="#A717A2")
        plt.plot(t[peaks], I[peaks], 'o', color='k', ms=4, label='Detected peaks')   # NEW
        if len(peaks):                                                                 # CHANGED
            plt.axvline(t_last, ls=':')
        plt.text(0.97, 0.95, f'Peaks: {len(peaks)}', transform=plt.gca().transAxes,   # NEW
                 ha='right', va='top', fontsize=11,
                 bbox=dict(boxstyle='round', fc='white', ec='gray'))

        plt.title(f'G,B,D,I fractions through time  (φ = {phi:g})')                  # CHANGED
        plt.xlabel('Time (months)')
        plt.ylabel('[G],[B],[D],[I]')
        plt.legend(loc='upper left')                                                   # CHANGED

    plt.tight_layout()
    plt.show()

def single_trans_default(spec=CESCH, input = 'I', t_final=600, prominence=0.05):

    data = solve(spec, t_final)

    t, M, I, D = data.get('t'), data.get('M'), data.get('I'), data.get('D')

    peaks, _ = find_peaks(I, prominence=0.05)        # ignora les oscil·lacions petites prop de HB
    t_last = t[peaks[-1]] if len(peaks) else np.nan

    p = spec.params
    phi_H = p['delta'] * (1 + p['eta']) / (1 - p['eta'])
    t_hopf = p['Ta'] * np.log(p['phi'] / phi_H)       
    
    plt.figure()

    if input == 'I':
        plt.plot(t, I, label='I')
        if t_hopf > 0:
            plt.axvline(t_hopf, ls='--', c='k', lw=1, label=r'$\phi(t)=\phi_H$')
        if not np.isnan(t_last):
            plt.axvline(t_last, ls=':', c='k', lw=1, label='Last relapse')
        plt.legend()
        plt.xlim(0, t_final)


    elif input == 'OD':
        OD = 1 - np.array(M)*(1 - np.array(D))
        plt.plot(t, OD, label='OD')
        if t_hopf > 0:
            plt.axvline(t_hopf, ls='--', c='k', lw=1, label=r'$\phi(t)=\phi_H$')
        if not np.isnan(t_last):
            plt.axvline(t_last, ls=':', c='k', lw=1, label='Last relapse')
        plt.legend()
        plt.xlim(0, t_final)


def ab_discression(spec=CESCH, t_final=600, prominence=0.05, margin=60):
    data = solve(spec, t_final=t_final)
    I, t = np.array(data['I']), np.array(data['t'])
    peaks, _ = find_peaks(I, prominence=prominence)        # ignora les oscil·lacions petites prop de HB
    if len(peaks) < 2:                                     # 0-1 pics: PPMS
        return 0
    if t[peaks[-1]] < t_final - margin:                    # els brots s'aturen abans del final: RRMS+SPMS
        return 1
    return 2                                               # brots fins al final: RRMS


def ab_scatter(spec=CESCH, t_final=600, prominence=0.05, margin=60, factor=30, n=25):
    COL_RRMS_SPMS, COL_RRMS, COL_PPMS = "#E88420", "#73D635", "#A228DB"
    colors = {0: COL_PPMS, 1: COL_RRMS_SPMS, 2: COL_RRMS}
    names = {0: 'PPMS', 1: 'RRMS+SPMS', 2: 'RRMS'}

    a0, b0 = spec.params['a'], spec.params['b']
    a_vals = np.geomspace(a0 / factor, a0 * factor, n)    # espaiat logarítmic
    b_vals = np.geomspace(b0 / factor, b0 * factor, n)

    # ---------- classificació de cada punt (a, b) ----------
    A, B = np.meshgrid(a_vals, b_vals)
    canon = np.zeros(A.shape, dtype=int)
    for i in DotBar(range(n), desc='b'):
        for j in range(n):
            canon[i, j] = ab_discression(spec.with_params(a=A[i, j], b=B[i, j]),
                                         t_final, prominence, margin)

    # ---------- scatter ----------
    plt.figure(figsize=(7, 6))
    plt.scatter(A, B, c=[colors[k] for k in canon.ravel()], s=40)
    for k in names:
        plt.scatter([], [], color=colors[k], label=names[k])   # entrades de la llegenda
    plt.plot(a0, b0, 'kx', ms=10, label='default')
    plt.xscale('log'); plt.yscale('log')
    plt.xlabel('a'); plt.ylabel('b'); plt.title('MS type')
    plt.grid(ls=':', color='gray')
    plt.legend(fontsize=8, loc='upper left', bbox_to_anchor=(1.01, 1))
    plt.tight_layout(); plt.show()
    return A, B, canon


def ab_maps(spec=CESCH, t_final=600, prominence=0.05, margin=60, min_peaks=2,
            factor=30, n=15, t_share=360, pira_ref=None):
    """Effect of a and b on the disease course, on an (a, b) grid (log axes).

    A: years with relapses L = t_last - t_first.
    B: share of D due to PIRA at t_share (months).
    Black line: boundary of the PPMS region (fewer than min_peaks relapses).
    pira_ref: if given (e.g. the PIRA share from Kappos et al.), drawn as a contour on B.
    """
    a0, b0 = spec.params['a'], spec.params['b']
    a_vals = np.geomspace(a0 / factor, a0 * factor, n)    # espaiat logarítmic
    b_vals = np.geomspace(b0 / factor, b0 * factor, n)
    A, B = np.meshgrid(a_vals, b_vals)

    # ---------- una simulació per punt: L, fracció PIRA i tipus ----------
    L = np.zeros(A.shape)
    share = np.zeros(A.shape)
    canon = np.zeros(A.shape, dtype=int)                   # 0 PPMS, 1 RRMS+SPMS, 2 RRMS
    for i in DotBar(range(n), desc='b'):
        for j in range(n):
            d = solve(spec.with_params(a=A[i, j], b=B[i, j]), t_final=t_final)
            t, I = np.array(d['t']), np.array(d['I'])
            D, PIRA = np.array(d['D']), np.array(d['PIRA'])

            k = np.searchsorted(t, t_share)                # índex de t = t_share
            share[i, j] = PIRA[k] / D[k]

            peaks, _ = find_peaks(I, prominence=prominence)
            if len(peaks) < min_peaks:                     # PPMS: sense fase de brots
                continue
            L[i, j] = (t[peaks[-1]] - t[peaks[0]]) / 12    # mesos -> anys
            canon[i, j] = 1 if t[peaks[-1]] < t_final - margin else 2

    # ---------- figura ----------
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(14, 6), layout='constrained')

    pcA = axA.pcolormesh(A, B, L, shading='nearest', cmap='viridis')
    fig.colorbar(pcA, ax=axA, label='Years with relapses L')
    axA.set_title('Duration of the relapsing phase')

    pcB = axB.pcolormesh(A, B, share, shading='nearest', cmap='coolwarm', vmin=0, vmax=1)
    fig.colorbar(pcB, ax=axB, label=f'$D_{{PIRA}}/D$ at {t_share / 12:g} years')
    axB.set_title('Share of disability due to background damage (PIRA)')
    if pira_ref is not None:
        cs = axB.contour(A, B, share, levels=[pira_ref], colors='w', linewidths=1.5)
        axB.clabel(cs, fmt=lambda v: f'{v:.0%} (clinical)', fontsize=8)

    for ax, letter in ((axA, 'A'), (axB, 'B')):
        if (canon == 0).any():                             # frontera de la regió PPMS
            ax.contour(A, B, (canon == 0).astype(float), levels=[0.5], colors='k', linewidths=1.5)
        if (canon == 2).any():                             # frontera de la regió RRMS
            ax.contour(A, B, (canon == 2).astype(float), levels=[0.5], colors='k',
                       linestyles='--', linewidths=1.5)
        ax.plot(a0, b0, 'wx', ms=10, mew=2)                # valors per defecte
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_xlabel('a'); ax.set_ylabel('b')
        ax.text(0.97, 0.05, letter, transform=ax.transAxes, ha='right', va='bottom',
                fontsize=16, color='w')

    fig.suptitle('Effect of a and b (black line: PPMS boundary, ×: default values)')
    plt.show()
    return A, B, L, share, canon


def stackplot_RAW_PIRA(spec=CESCH, t_final=600, prominence=0.05):
    """Split of the accumulated damage D into its two sources (methods, step 3).

    A: D_RAW + D_PIRA stacked (= D).          B: rate of each contribution.
    C: myelinated (G), demyelinated (B) and dead (D) axon fractions.
    Vertical lines: phi(t) = phi_H (analytical) and last relapse (simulated).
    """
    p = spec.params
    phi_H = p['delta'] * (1 + p['eta']) / (1 - p['eta'])
    t_hopf = p['Ta'] * np.log(p['phi'] / phi_H)            # mesos; < 0 si phi0 < phi_H
    C_RAW, C_PIRA = '#d95f02', '#7570b3'

    d = solve(spec, t_final=t_final)
    t = np.array(d['t'])
    ty = t / 12                                            # mesos -> anys
    M, I, D = np.array(d['M']), np.array(d['I']), np.array(d['D'])
    RAW, PIRA = np.array(d['RAW']), np.array(d['PIRA'])

    # ---------- últim brot: últim pic de I prou gran ----------
    peaks, _ = find_peaks(I, prominence=prominence)        # ignora les oscil·lacions petites prop de HB
    t_last = t[peaks[-1]] if len(peaks) else np.nan

    # A i B a dalt, C ocupa tota la fila de baix
    fig, axs = plt.subplot_mosaic([['A', 'B'], ['C', 'C']], figsize=(13, 10))
    axA, axB, axC = axs['A'], axs['B'], axs['C']

    # ---------- A: D = D_RAW + D_PIRA ----------
    axA.stackplot(ty, RAW, PIRA, colors=[C_RAW, C_PIRA], alpha=0.8,
                  labels=['Demyelination-driven (a)', 'Background (b)'])
    axA.set_ylabel('D')
    axA.set_title('Accumulated damage split by source')

    # ---------- B: velocitat de cada contribució ----------
    axB.plot(ty, d['dRAW'], color=C_RAW, label='dRAW/dt')
    axB.plot(ty, d['dPIRA'], color=C_PIRA, label='dPIRA/dt')
    axB.set_ylabel('dD/dt contribution')
    axB.set_title('Damage rate of each source')

    # ---------- C: axons mielinitzats (G), desmielinitzats (B) i morts (D) ----------
    G = M * (1 - D)                                        # G + B + D = 1
    B = 1 - G - D
    axC.plot(ty, G, label='Myelinated (G)', color='#053E80')
    axC.plot(ty, B, label='Demyelinated (B)', color='#75C8C0')
    axC.plot(ty, D, label='Dead axons (D)', color='#3E8A34')
    axC.set_ylabel('G, B, D')
    axC.set_title('Myelin, Demyelin, Dead axons')

    # ---------- format comú: línies de referència, eixos, lletres ----------
    for letter, ax in axs.items():
        if t_hopf > 0:
            ax.axvline(t_hopf / 12, ls='--', c='k', lw=1, label=r'$\phi(t)=\phi_H$')
        if not np.isnan(t_last):
            ax.axvline(t_last / 12, ls=':', c='k', lw=1, label='Last relapse')
        ax.set_xlim(0, ty[-1])
        ax.set_xlabel('Time (years)')
        ax.grid(ls=':', color='gray')
        ax.legend(loc='upper left', fontsize=8)
        ax.text(0.97, 0.95, letter, transform=ax.transAxes, ha='right', va='top', fontsize=16)

    plt.tight_layout(); plt.show()


def relapse_timing_combined(spec=CESC, phis=np.linspace(0.5, 1.5, 11), Tas=np.linspace(200, 800, 7),
                   t_final=1200, prominence=0.05, margin=60, min_peaks=2):
    """Simulated last relapse t_last against the analytical crossing time
    t_H = Ta ln(phi0/phi_H), for a grid of (phi0, Ta).

    Points on the diagonal: relapses stop when phi(t) crosses phi_H.
    Height above it: delay after the Hopf crossing.
    Up-triangles: still relapsing at t_final - margin (RRMS, censored).
    Runs with fewer than min_peaks peaks (PPMS) are counted, not plotted.
    """
    p = spec.params
    phi_H = p['delta'] * (1 + p['eta']) / (1 - p['eta'])

    # ---------- simulacions: t_H analític i t_last simulat per a cada (phi0, Ta) ----------
    rows = []                                              # (Ta, t_H, t_last, rrms)
    n_ppms = 0
    for phi in DotBar(phis, desc='phi'):
        for Ta in Tas:
            d = solve(spec.with_params(phi=phi, Ta=Ta), t_final=t_final)
            t, I = np.array(d['t']), np.array(d['I'])
            peaks, _ = find_peaks(I, prominence=prominence)
            if len(peaks) < min_peaks or phi <= phi_H:     # sense brots sostinguts: PPMS
                n_ppms += 1
                continue
            t_last = t[peaks[-1]]
            rows.append((Ta, Ta * np.log(phi / phi_H), t_last, t_last >= t_final - margin))
    Ta_, tH, tl, rrms = (np.array(c) for c in zip(*rows))
    tH, tl = tH / 12, tl / 12                              # mesos -> anys

    # ---------- figura ----------
    fig, ax = plt.subplots(figsize=(8, 6.5))
    norm = plt.Normalize(Tas.min(), Tas.max())
    ax.scatter(tH[~rrms], tl[~rrms], c=Ta_[~rrms], cmap='viridis', norm=norm,
               marker='o', s=40, label='RRMS+SPMS')
    sc = ax.scatter(tH[rrms], tl[rrms], c=Ta_[rrms], cmap='viridis', norm=norm,
                    marker='^', s=60, edgecolors='k', lw=0.5, label='RRMS (still relapsing)')

    lim = max(tH.max(), tl.max()) * 1.05
    ax.plot([0, lim], [0, lim], 'k-', lw=1, label=r'$t_{last} = t_H$')
    if rrms.any():                                         # línia de censura només si hi ha RRMS
        ax.axhline((t_final - margin) / 12, ls='--', c='gray', lw=1, label='End of observation')

    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel(r'$t_H = T_a \ln(\varphi_0/\varphi_H)$  (years)')
    ax.set_ylabel(r'Last relapse $t_{last}$  (years)')
    ax.set_title(f'When relapses stop: simulation vs theory  ({n_ppms} PPMS runs not shown)')
    ax.grid(ls=':', color='gray')
    ax.legend(loc='upper left', fontsize=8)
    fig.colorbar(sc, ax=ax, label='$T_a$ (months)')
    plt.tight_layout(); plt.show()


def relapse_timing(spec=CESC, Tas=np.linspace(200, 1200, 50), phis=np.linspace(0.5, 1.5, 50),
                   t_final=1200, prominence=0.05, margin=60, min_peaks=2):
    """When relapses stop, simulation vs theory, varying one parameter at a time.

    A: Ta varies, phi0 fixed at spec's value.     B: phi0 varies, Ta fixed at spec's value.
    Line: analytical crossing time t_H = Ta ln(phi0/phi_H).
    Points: simulated last relapse t_last. Gap between them = delay after the Hopf crossing.
    Up-triangles: still relapsing at t_final - margin (RRMS, censored).
    Grey band: phi0 <= phi_H, no sustained relapses (PPMS).
    """
    p = spec.params
    phi_H = p['delta'] * (1 + p['eta']) / (1 - p['eta'])
    C_SIM = '#d95f02'

    def last_relapse(s):
        """(t_last en anys, encara hi ha brots al final?), o None si és PPMS."""
        d = solve(s, t_final=t_final)
        t, I = np.array(d['t']), np.array(d['I'])
        peaks, _ = find_peaks(I, prominence=prominence)
        if len(peaks) < min_peaks or s.params['phi'] <= phi_H:   # els pics esmorteïts inicials no compten
            return None
        return t[peaks[-1]] / 12, t[peaks[-1]] >= t_final - margin

    def points(ax, xs, res):
        """Cercles si els brots s'aturen, triangles si continuen fins al final (RRMS)."""
        stop = [(x, r[0]) for x, r in zip(xs, res) if r is not None and not r[1]]
        cens = [(x, r[0]) for x, r in zip(xs, res) if r is not None and r[1]]
        if stop:
            ax.plot(*zip(*stop), 'o', color=C_SIM, label='Last relapse (simulated)')
        if cens:
            ax.plot(*zip(*cens), '^', color=C_SIM, mec='k', label='Still relapsing (RRMS)')
            ax.axhline((t_final - margin) / 12, ls='--', c='gray', lw=1, label='End of observation')
        return np.array(stop).reshape(-1, 2).T                 # només els que s'aturen, per al fit

    def trend(ax, x, y, X, f, label):
        """Recta per mínims quadrats de y contra X = f(x); dibuixada contra x, amb R²."""
        m, c = np.polyfit(f(x), y, 1)
        r2 = 1 - np.sum((y - (m * f(x) + c))**2) / np.sum((y - y.mean())**2)
        ax.plot(X, m * f(X) + c, '--', color=C_SIM, lw=1.5,
                label=label.format(m=m, c=c) + f'  ($R^2$ = {r2:.3f})')

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(14, 5.5), layout='constrained')

    # ---------- A: varia Ta, phi0 fix ----------
    res = [last_relapse(spec.with_params(Ta=Ta)) for Ta in DotBar(Tas, desc='Ta')]
    axA.plot(Tas, Tas * np.log(p['phi'] / phi_H) / 12, 'k-', lw=1, label='$t_H$ (theory)')
    x, y = points(axA, Tas, res)
    trend(axA, x, y, np.linspace(x.min(), x.max(), 200), lambda T: T, 'Fit: {m:.4f}$\\,T_a$ + {c:.1f}')       # lineal
    axA.set_xlabel('$T_a$ (months)')
    axA.set_title(rf'Varying $T_a$  ($\varphi_0$ = {p["phi"]:g})')

    # ---------- B: varia phi0, Ta fix ----------
    res = [last_relapse(spec.with_params(phi=phi)) for phi in DotBar(phis, desc='phi')]
    phi_line = np.linspace(phi_H, phis.max(), 200)
    axB.plot(phi_line, p['Ta'] * np.log(phi_line / phi_H) / 12, 'k-', lw=1, label='$t_H$ (theory)')
    x, y = points(axB, phis, res)
    trend(axB, x, y, np.linspace(x.min(), x.max(), 200), lambda f: np.log(f / phi_H),                  # logarítmic
          'Fit: {m:.1f}$\\,\\ln(\\varphi_0/\\varphi_H)$ + {c:.1f}')
    if phis.min() < phi_H:                                 # sense brots sostinguts
        axB.axvspan(phis.min(), phi_H, color='gray', alpha=0.2, label=r'PPMS ($\varphi_0 \leq \varphi_H$)')
    axB.set_xlabel(r'$\varphi_0$')
    axB.set_title(rf'Varying $\varphi_0$  ($T_a$ = {p["Ta"]:g} months)')

    # ---------- format comú ----------
    for ax, letter in ((axA, 'A'), (axB, 'B')):
        ax.set_ylim(bottom=0)
        ax.set_ylabel('Time (years)')
        ax.grid(ls=':', color='gray')
        ax.legend(loc='upper left', fontsize=8)
        ax.text(0.97, 0.05, letter, transform=ax.transAxes, ha='right', va='bottom', fontsize=16)
    fig.suptitle('When relapses stop: simulation vs theory')
    plt.show()


def relapse_timing_grid(spec=CESC, phis=np.linspace(0.5, 1.5, 11), Tas=np.linspace(200, 800, 7),
                        t_final=1200, prominence=0.05, margin=60, min_peaks=2):
    """Simulated last relapse t_last against the crossing time t_H = Ta ln(phi0/phi_H),
    for a grid of (phi0, Ta).

    Lines join runs with the same Ta (coloured by Ta); points are coloured by phi0.
    Height above the diagonal = delay after the Hopf crossing.
    Up-triangles: still relapsing at t_final - margin (RRMS, censored).
    Runs with phi0 <= phi_H or fewer than min_peaks peaks (PPMS) are counted, not plotted.
    """
    p = spec.params
    phi_H = p['delta'] * (1 + p['eta']) / (1 - p['eta'])

    # ---------- simulacions: t_H analític i t_last simulat per a cada (phi0, Ta) ----------
    rows = []                                              # (phi0, Ta, t_H, t_last, rrms)
    n_ppms = 0
    for phi in DotBar(phis, desc='phi'):
        for Ta in Tas:
            d = solve(spec.with_params(phi=phi, Ta=Ta), t_final=t_final)
            t, I = np.array(d['t']), np.array(d['I'])
            peaks, _ = find_peaks(I, prominence=prominence)
            if len(peaks) < min_peaks or phi <= phi_H:     # sense brots sostinguts: PPMS
                n_ppms += 1
                continue
            t_last = t[peaks[-1]]
            rows.append((phi, Ta, Ta * np.log(phi / phi_H) / 12, t_last / 12, t_last >= t_final - margin))
    phi_, Ta_, tH, tl, rrms = (np.array(c) for c in zip(*rows))
    rrms = rrms.astype(bool)

    fig, ax = plt.subplots(figsize=(9, 7), layout='constrained')

    # ---------- línies de Ta constant, colorejades per Ta ----------
    cmap_Ta = plt.get_cmap('viridis')
    norm_Ta = plt.Normalize(Tas.min(), Tas.max())
    for Ta in np.unique(Ta_):
        k = Ta_ == Ta
        ax.plot(tH[k], tl[k], '-', color=cmap_Ta(norm_Ta(Ta)), lw=1.5, zorder=1,
                label=f'$T_a$ = {Ta:g} months')

    # ---------- punts, colorejats per phi0 ----------
    norm_phi = plt.Normalize(phi_.min(), phi_.max())
    sc = ax.scatter(tH[~rrms], tl[~rrms], c=phi_[~rrms], cmap='plasma', norm=norm_phi,
                    marker='o', s=45, edgecolors='k', lw=0.4, zorder=2)
    if rrms.any():
        ax.scatter(tH[rrms], tl[rrms], c=phi_[rrms], cmap='plasma', norm=norm_phi,
                   marker='^', s=60, edgecolors='k', lw=0.5, zorder=2, label='RRMS (still relapsing)')
        ax.axhline((t_final - margin) / 12, ls='--', c='gray', lw=1, label='End of observation')

    # ---------- línia de tendència: t_last = m t_H + c (només els que s'aturen) ----------
    m, c = np.polyfit(tH[~rrms], tl[~rrms], 1)
    r2 = 1 - np.sum((tl[~rrms] - (m * tH[~rrms] + c))**2) / np.sum((tl[~rrms] - tl[~rrms].mean())**2)
    xs = np.linspace(tH.min(), tH.max(), 100)
    ax.plot(xs, m * xs + c, '--', color='#d95f02', lw=2, zorder=3,
            label=rf'Fit: {m:.2f}$\,t_H$ + {c:.1f}  ($R^2$ = {r2:.3f})')

    lim = max(tH.max(), tl.max()) * 1.05
    ax.plot([0, lim], [0, lim], 'k-', lw=1, label=r'$t_{last} = t_H$')
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel(r'$t_H = T_a \ln(\varphi_0/\varphi_H)$  (years)')
    ax.set_ylabel(r'Last relapse $t_{last}$  (years)')
    ax.set_title(f'When relapses stop: simulation vs theory  ({n_ppms} PPMS runs not shown)')
    ax.grid(ls=':', color='gray')
    ax.legend(loc='upper left', fontsize=8)
    fig.colorbar(sc, ax=ax, label=r'$\varphi_0$')
    plt.show()


def sig(c_vals=(0.2, 1, 5)):
    D = np.linspace(0, 1, 500)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    for c in c_vals:
        ax.plot(D, 0.9 * (1 - D)**c, lw=1.5, label=f'c = {c}')

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel('D')
    ax.set_ylabel('r')
    ax.grid(True, color='gray', ls=':', lw=0.8)
    ax.legend(loc='upper right')
    fig.tight_layout()
    plt.show()


def both_transient(spec=CESC, t_final=480):
    """M of the paper's model and G = M(1 - D) of the extended model over t_final months.
    The shared parameters (r, phi, eta, delta) are taken from spec, so both models match."""
    p = spec.params
    paper = PAPER.with_params(r=p['r'], phi=p['phi'], eta=p['eta'], delta=p['delta'])

    dP = solve(paper, t_final=t_final)
    dE = solve(spec, t_final=t_final)
    tP, tE = np.array(dP['t']) / 12, np.array(dE['t']) / 12    # mesos -> anys
    G = np.array(dE['M']) * (1 - np.array(dE['D']))

    plt.figure(figsize=(11, 5))
    plt.plot(tP, dP['M'], label='M (paper model)')
    plt.plot(tE, G, label='G = M(1 − D) (extended model)')
    plt.xlim(0, t_final / 12); plt.ylim(0, 1.05)
    plt.xlabel('Time (years)'); plt.ylabel('Myelin fraction')
    plt.title(rf'Paper vs extended model  ($r$ = {p["r"]:g}, $\varphi_0$ = {p["phi"]:g}, '
              rf'$\eta$ = {p["eta"]:g}, $\delta$ = {p["delta"]:g})')
    plt.grid(ls=':', color='gray')
    plt.legend(loc='upper right')
    plt.tight_layout(); plt.show()

def main():
#------------------------------ PAPER --------------------------------
    # figure2()
    # figure3()
    # figure4()
    # figure6(n=30, dt=0.1, t_final=2000)
    # figure7()

#------------------------------  CESC  --------------------------------
    # transient(phis=(0.82, 0.87, 0.9))
    # single_trans_default(CESCH.with_params(a=0, b=0.05), prominence=0.05)
    # comparaison_7()
    # stackplot_RAW_PIRA(CESCH.with_params(phi=0.6))
    # ab_scatter()
    # phi_bif()
    # relapse_timing_grid()
    # relapse_timing_combined()
    # ab_maps(n=50)
    # both_transient()
    single_trans_default(CESC.with_params(phi=0.6), input='OD')
    plt.show()

    # sig()




if __name__ == '__main__':
    main()
