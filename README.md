# Biosist_model7

Minimal ODE model of multiple sclerosis (myelin `M`, inflammation `I`), reproducing Jenner, Weatherley & Frascoli, and an extension with accumulated irreversible damage `D` to model the transition from relapsing–remitting to progressive disease.

Systems Biology Lab Projects, Universitat Pompeu Fabra.

---

## Contents

1. [Models](#models)
2. [Repository layout](#repository-layout)
3. [Code structure](#code-structure)
4. [Figures](#figures)
   - [Reproduction of the paper](#reproduction-of-the-paper)
   - [Extended model](#extended-model)
5. [Running](#running)
6. [Data, presentation and license](#data-and-presentation)

---

## Models

All three models live in `cEquations.py`. Time is in **months**.

### `PAPER`: original model

```
dM/dt = r M (1 − M) − φ M I / (M + η)
dI/dt = φ M I / (M + η) − δ I
```

Default parameters: `r = 0.5, φ = 0.45, η = 0.5, δ = 0.2`; initial state `M = 1, I = 0.2`.
Analytical equilibria `(0,0)`, `(1,0)` and `(M*, I*)`, plus the Jacobian, are provided for the stability analysis.

### `CESC`: extended model with damage

```
dM/dt = r(D) M (1 − M) − φ(t) M I / (M + η)
dI/dt = φ(t) M I / (M + η) − δ I
dD/dt = [a (1 − M) + b] (1 − D)

r(D)   = r0 (1 − D)^c          remyelination fails as damage accumulates
φ(t)   = φ0 e^(−t/Ta)          inflammatory drive declines with age
```

Default parameters: `r = 0.5, c = 1, φ = 0.9, Ta = 600 (50 years), η = 0.5, δ = 0.2, a = 0.0018, b = 0.0017`; initial state `M = 1, I = 0.2, D = 0`.

- `a` sets damage driven by demyelination (relapse-associated worsening, **RAW**).
- `b` sets background damage independent of relapses (progression independent of relapse activity, **PIRA**).
- Relapses stop when `φ(t)` falls below the Hopf threshold `φ_H = δ(1 + η)/(1 − η)`, at the analytical time `t_H = Ta ln(φ0/φ_H)`.
- Derived quantities used in the figures: myelinated axons `G = M(1 − D)`, demyelinated axons `B = 1 − G − D`, overall damage `OD = 1 − G`.
- Stability uses a slow–fast approach: `D` and `φ` are frozen (`D_frozen`) and the fast `(M, I)` subsystem is analysed.

### `CESCH`: extended model with damage split

Same equations as `CESC`, plus two helper variables that integrate each source of damage separately, so that `D = RAW + PIRA`:

```
dRAW/dt  = a (1 − M)(1 − D)
dPIRA/dt = b (1 − D)
```

---

## Repository layout

```
Biosist_model7/
├── main.py                          All figure functions (entry point)
├── phi_decay.py                     Stand-alone script for figures/phi_decay.png
├── Solve.py                         solve(), steady_state(), limit_cycle(), cycle_maxima(), period_grid()
├── cEquations.py                    Model definitions: PAPER, CESC, CESCH
├── cModelSpec.py                    ModelSpec: immutable description of a model
├── cStability.py                    Generic Jacobian / steady-state helpers
├── cModel.py                        Numerical engine: variables, parameters, Euler & RK4
├── cBareBones.py                    Stack operators the equations are written with
├── cUtilities.py                    Patient-data loader (XLS) and DotBar progress bar
├── 12918_2010_719_MOESM3_ESM.XLS    Patient MRI/EDSS data (Vélez de Mendizábal et al., 2011)
├── figures/                         Figures of the extended model
│   └── paper/                       Figures reproducing the paper
├── presentation/                    Presentation plan and slides
└── LICENSE
```

---

## Code structure

The code is split into three layers: a small numerical engine, the model definitions, and the analysis/plotting scripts.

### 1. Numerical engine (`cModel.py`, `cBareBones.py`)

- Each model's equations are compiled into `Model.step_list`, a flat list of **stack operators** in reverse Polish notation (`Op_get`, `Op_const`, `Op_sum`, `Op_subs`, `Op_prod`, `Op_div`, `Op_pow`, `Op_exp`, `Op_sign`, `Op_time`, …).
- Running the list once writes the derivative of every state variable with `Op_set_der`.
- `Model` stores state variables, parameters and probes, and integrates them with `Euler` or `RK4`. The solvers only call the operator list, so they don't depend on the model.
- `model.repr_steps()` prints the compiled operations for debugging.

### 2. Model definitions (`cModelSpec.py`, `cEquations.py`, `cStability.py`)

- `ModelSpec` is a frozen dataclass that bundles a model's initial state, parameters, equation builder, Jacobian and steady states. On creation it checks that no name is defined twice, that every name the equations use is defined, and that every state variable has an equation.
- `spec.with_params(...)` and `spec.with_initial(...)` return modified copies and reject unknown names, e.g. `PAPER.with_params(phi=0.7)`.
- `cStability.py` turns each model's Jacobian and steady-state definitions into the callables `ModelSpec` expects, and classifies stability from the eigenvalues (`True` stable, `False` unstable, `None` undefined).

### 3. Analysis (`Solve.py`, `cUtilities.py`)

| Function | Purpose |
|---|---|
| `solve(spec, t_final, dt, solver)` | Integrates a model. Returns a dict of time series: `t`, each variable, its derivative `d<var>`, and the probes. |
| `steady_state(spec, param_range, param_name)` | Sweeps one parameter and returns every equilibrium with its stability. |
| `limit_cycle(spec, t_final, dt, tail, var)` | Simulates past the transient; returns the final window and the mean period `T`. |
| `cycle_maxima(spec, param_name, values)` | Maximum of each variable on the limit cycle for each parameter value (red branch of the bifurcation diagrams). |
| `period_grid(spec, x_name, X, y_name, Y)` | Limit-cycle period on a 2D parameter grid (used for iso-period curves). |
| `load_patients(path)` | Reads CEL, EDSS and relapses for the 9 patients from the XLS file. |
| `DotBar` | `tqdm` progress bar used in the long parameter sweeps. |

### 4. Figure functions (`main.py`, `phi_decay.py`)

Paper reproduction (`PAPER` model):

| Function | Content | Output |
|---|---|---|
| `figure2()` | Time courses of `M`, `I` for φ = 0.2, 0.45, 0.7 | `figures/paper/Figure_2.png` |
| `figure3()` | Bifurcation diagram in φ (BP, Hopf, limit-cycle maxima, 1/T inset) and normalised orbits | `figures/paper/Figure_3.png` |
| `figure4()` | Bifurcation diagram in η and normalised orbits | `figures/paper/Figure_4.png` |
| `figure6()` | Iso-period curves of the limit cycles in the (φ, η) and (δ, φ) planes | `figures/paper/Figure_6.png` |
| `figure7()` | Patient data (CEL, EDSS, relapses) and model fits | `figures/paper/Figure_7.png` |

Extended model (`CESC` / `CESCH`):

| Function | Content | Output |
|---|---|---|
| `sig()` | Remyelination rate `r(D) = r0(1 − D)^c` for c = 0.2, 1, 5 | `figures/Figure_1.png` |
| `both_transient()` | `M` of the paper model vs `G = M(1 − D)` of the extended model | `figures/transient_comparaison.png` |
| `transient(phis, debug)` | Inflammation `I` with detected relapse peaks, for three values of φ0 | `figures/artifact.png` |
| `phi_decay.py` | Decay of φ(t) across φ_H and the resulting end of relapses | `figures/phi_decay.png` |
| `phi_bif()` | Effect of φ0 on `OD`, last oscillation time and last remission peak | `figures/phi_study.png` |
| `relapse_timing()` | Last relapse vs `t_H`, varying `Ta` and φ0 one at a time | `figures/Relapse_timing.png` |
| `relapse_timing_grid()` | Last relapse vs `t_H` on a (φ0, Ta) grid, with linear fit | `figures/Relapse_timing_combined.png` |
| `relapse_timing_combined()` | Same comparison as a plain scatter coloured by `Ta` | — |
| `stackplot_RAW_PIRA()` | Damage split into RAW and PIRA; myelinated / demyelinated / dead axons | `figures/PIRAvsRAW.png` |
| `ab_maps()` | Duration of the relapsing phase and PIRA share on an (a, b) grid | `figures/ehem.png` |
| `ab_scatter()` | MS type (PPMS / RRMS+SPMS / RRMS) on an (a, b) grid | — |
| `single_trans_default(spec, input)` | Single run of `I` or `OD` with φ_H crossing and last relapse marked | — |
| `comparaison_7()` | Patient fits with the paper model, the extended model and both overlaid | `figures/f7_comparaison.png` |

Use `transient(debug=True)` to recover the original model: it sets `a = b = 0` and makes φ constant (`Ta = 10^12`).

Relapses are detected as peaks of `I` with `scipy.signal.find_peaks(prominence=0.05)`, which ignores the small damped oscillations near the Hopf point. Runs are classified as **PPMS** (fewer than 2 peaks), **RRMS+SPMS** (relapses stop before `t_final − margin`) or **RRMS** (still relapsing at the end).

---

## Figures

The functions in `main.py` open the figures with `plt.show()`; the PNGs in `figures/` were saved from that window. Only `phi_decay.py` writes its file directly.

### Reproduction of the paper

**Figure 2: time courses** · `figure2()`
Healthy equilibrium (φ = 0.2), damped oscillations to a chronic state (φ = 0.45) and sustained relapsing oscillations (φ = 0.7).

![Figure 2](figures/paper/Figure_2.png)

**Figure 3: bifurcation in φ** · `figure3()`
(A, C) Equilibria of `M` and `I` against φ: branch point (BP) at φ* = δ(1 + η), Hopf bifurcation (HB) at φ_H = δ(1 + η)/(1 − η), limit-cycle maxima in red; inset: frequency 1/T. (B, D) One normalised period of the orbit for φ between 5 and 10. Parameters `r = 0.5, η = 0.7, δ = 1`.

![Figure 3](figures/paper/Figure_3.png)

**Figure 4: bifurcation in η** · `figure4()`
(A) Equilibria of `M` against η with BP and HB. (B) Normalised orbits for η from 0.48 to 0.08, which become relaxation oscillations as η → 0. Parameters `r = 0.5, δ = 1, φ = 3`.

![Figure 4](figures/paper/Figure_4.png)

**Figure 6: iso-period curves** · `figure6(n=30, dt=0.1, t_final=2000)`
Period of the limit cycle in the (φ, η) plane at δ = 1 and in the (δ, φ) plane at η = 0.1. The grid follows the Hopf line; squares mark where the Hopf period `T_H = 2π/√(rδη)` equals each level.

![Figure 6](figures/paper/Figure_6.png)

**Figure 7: patient data and fits** · `figure7()`
(A) Monthly CEL, EDSS and relapses for the 9 patients. (B) Model fits to the normalised CEL of patients 3, 6, 8 and 9, with and without 20 % Gaussian noise.

![Figure 7](figures/paper/Figure_7.png)

### Extended model

**Remyelination failure** · `sig()`
Shape of `r(D)` for different values of `c`.

![r(D)](figures/Figure_1.png)

**Paper vs extended model** · `both_transient()`
With the same shared parameters, the paper model keeps relapsing indefinitely while the extended model's myelin `G` oscillates less and less as φ(t) decays and damage accumulates.

![Paper vs extended model](figures/transient_comparaison.png)

**Relapse detection** · `transient(phis=(0.82, 0.87, 0.9))`
Inflammation `I` over 50 years with detected relapse peaks and the last relapse (dotted line).

![Relapse detection](figures/artifact.png)

**Decay of the inflammatory drive** · `phi_decay.py`
φ(t) crosses the Hopf threshold φ_H at `t_H`; the last relapse comes later because of the delay after the crossing.

![phi decay](figures/phi_decay.png)

**Effect of φ0 on relapses** · `phi_bif()`
Overall damage `OD` for three disease intensities, and how the last oscillation time and the last remission peak depend on φ0.

![phi study](figures/phi_study.png)

**When relapses stop: simulation vs theory** · `relapse_timing()`
(A) Varying `Ta` at φ0 = 0.9. (B) Varying φ0 at `Ta` = 600 months; the grey band (φ0 ≤ φ_H) has no sustained relapses (PPMS). The simulated last relapse follows the analytical `t_H` with a near-constant offset.

![Relapse timing](figures/Relapse_timing.png)

**Relapse timing on a (φ0, Ta) grid** · `relapse_timing_grid()`
Each line joins runs with the same `Ta`; points are coloured by φ0. Fit: `t_last ≈ 1.27 t_H + 7.5` years.

![Relapse timing grid](figures/Relapse_timing_combined.png)

**RAW vs PIRA** · `stackplot_RAW_PIRA(CESCH.with_params(phi=0.6))`
(A) Accumulated damage split by source. (B) Rate of each contribution. (C) Myelinated (`G`), demyelinated (`B`) and dead (`D`) axon fractions.

![RAW vs PIRA](figures/PIRAvsRAW.png)

**Effect of a and b** · `ab_maps(n=50)`
(A) Years with relapses. (B) Share of damage due to PIRA after 30 years. Black line: PPMS boundary; ×: default values.

![a, b maps](figures/ehem.png)

**Patient fits: paper vs extension** · `comparaison_7()`
Fits to patients 3, 6, 8 and 9 with the paper model, the extended model (`G = M(1 − D)`) and both overlaid, over the 48 months of data.

![Figure 7 comparison](figures/f7_comparaison.png)

**Patient fits over 500 months**
Same as above with the comparison panel extended to 500 months, showing the long-term divergence between the two models. Produced with an earlier version of `comparaison_7()` (panel C with `t_final = 500`).

![Figure 7 comparison, 500 months](figures/f7_comparaison_500months.png)

**Long-term fractions (6000 months)**
`G`, `B` and `D` over 500 years for three values of φ0: damage eventually reaches 1. Produced with an earlier version of `transient()` that plotted `G, B, D` (those lines are now commented out).

![Transient, 6000 months](figures/transient_cesc_6000.png)

---

## Running

Requires Python 3.10+ with `numpy`, `scipy`, `matplotlib`, `pandas`, `xlrd` (to read the `.XLS` file) and `tqdm`.

```bash
pip install numpy scipy matplotlib pandas xlrd tqdm
python main.py
```

Choose which figures to draw by uncommenting the calls in `main()`. Some sweeps (`figure6`, `ab_maps`, `relapse_timing*`) run thousands of simulations and take several minutes.

**Working directory:**

- `load_patients()` looks for the XLS at `./Biosist_model7/<file>`, so `figure7()` and `comparaison_7()` must be run from the folder that **contains** the repository.
- `phi_decay.py` saves to `figures/phi_decay.png`, so run it from **inside** the repository:
  ```bash
  python phi_decay.py
  ```

**Quick example:**

```python
from cEquations import PAPER, CESC
from Solve import solve

out = solve(PAPER.with_params(phi=0.7), t_final=300)       # relapsing oscillations
ext = solve(CESC.with_params(phi=0.9, Ta=600), t_final=600) # relapses fade as φ(t) decays
G = [m * (1 - d) for m, d in zip(ext['M'], ext['D'])]       # myelinated fraction
```

---

## Data and presentation

- `12918_2010_719_MOESM3_ESM.XLS`: monthly MRI/EDSS data for 9 patients over 48 months (Vélez de Mendizábal et al., 2011, Additional file 3). Used only by `figure7()` and `comparaison_7()`.
- `presentation/`: [presentation plan (PDF)](presentation/Systems%20biology%20presentation%20plan.pdf), [plan (DOCX)](presentation/Systems%20biology%20presentation%20plan.docx) and [placeholder slides (PPTX)](presentation/Systems%20biology%20presentation%20%E2%80%93%20placeholder%20slides.pptx).

## License

Apache 2.0.
