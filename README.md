# Capped Spectral Barriers for World Models (CSB)

Code repository accompanying our ICWM 2027 submission *Capped Spectral Barriers for World Models*.

## Repository Structure

- `src/jepa.py` — JEPA latent world model architectures and spectral regularizers (VICReg, Log-det, Capped Spectral Barrier / CSB, SIGReg, and baselines).
- `src/envs.py` — Pixel world-model navigation/control environments (`TwoRoomMaze`, `DistractorMaze`, `PixelPendulum`) and MuJoCo wrappers (`Reacher-v5`, `HalfCheetah-v5`, `Hopper-v5`).
- `src/train_eval.py` — Training loop, linear-probe evaluation, multi-step NMSE, and closed-loop CEM MPC planning evaluation.
- `scripts/modal_bench.py`, `scripts/modal_upgrade.py`, `scripts/modal_d128_fix.py` — Main 6-benchmark, stress, barrier-sweep, and high-dimensional scaling GPU suites.
- `scripts/modal_sigreg.py`, `scripts/modal_sigreg_tuned.py`, `scripts/modal_sigreg_lewm.py` — SIGReg (LeJEPA) and LeWorldModel-style (1,024 projections + BatchNorm) comparison suites.
- `scripts/modal_icwm1_polish.py`, `scripts/modal_icwm1_pca_fix.py`, `scripts/modal_icwm1_stress_matched.py`, `scripts/modal_icwm1_rebuttal.py` — Equal-budget tuning, matched PCA subspace planning, matched-weight 200x stress tests, VICReg stress weight sweep, and true-dynamics CEM ceiling.
- `scripts/make_figures.py`, `scripts/make_polish_assets.py` — Reproduce all figures (`figures/*.pdf`) and LaTeX tables (`results/tables/*.tex`) from `results/*.json`.
- `scripts/modal_compile_pdf.py`, `scripts/modal_render_check.py` — LaTeX PDF compilation and visual verification utilities.
- `THEORY.md` — Theoretical derivations and proofs.

## Reproducing Figures & Tables

```bash
python scripts/make_figures.py
python scripts/make_polish_assets.py
```
