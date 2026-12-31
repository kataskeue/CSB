# Capped Spectral Barriers for World Models

Code repository accompanying our ICWM 2027 submission *Capped Spectral Barriers for World Models*.

## Repository Structure

- `src/jepa.py` — JEPA latent world model architectures and spectral regularizers (VICReg, Log-det, Capped Spectral Barrier / CSB, SIGReg, and baselines).
- `src/envs.py` — Pixel world-model navigation/control environments (`TwoRoomMaze`, `DistractorMaze`, `Pendulum`) and MuJoCo wrappers (`Reacher-v5`, `HalfCheetah-v5`, `Hopper-v5`).
- `src/train_eval.py` — Training loop, linear-probe evaluation, multi-step NMSE, and closed-loop MPC planning evaluation.
- `scripts/modal_bench.py`, `scripts/modal_upgrade.py`, `scripts/modal_sigreg.py`, `scripts/modal_sigreg_tuned.py`, `scripts/modal_d128_fix.py` — GPU experiment suites across all environments, regularizers, and latent dimensions.
- `scripts/make_figures.py` — Reproduces all figures (`figures/*.pdf`) and LaTeX tables directly from `results/*.json`.
- `THEORY.md` — Theoretical derivations and proofs.

## Reproducing Figures & Tables

```bash
python scripts/make_figures.py
```
