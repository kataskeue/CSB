"""Modal GPU runner for the final ICWM 2027 benchmark suite (186 runs across 4 envs, 6 methods).

Splits cleanly across two Modal workspaces in parallel:
  MODAL_PROFILE=1    modal run scripts/modal_bench.py --part A   # default (90 jobs)
  MODAL_PROFILE=john modal run scripts/modal_bench.py --part B   # default (96 jobs)
"""

from __future__ import annotations

import json
import os
import sys
from typing import Dict, List

import modal

app = modal.App("jepa-csb-final")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglfw3", "libglew2.2", "libosmesa6")
    .pip_install("torch", "numpy", "scipy", "gymnasium[mujoco]")
    .add_local_dir(
        "./",
        remote_path="/root/src",
    )
)


@app.function(image=image, gpu="L4", timeout=600, max_containers=10)
def run_job(cfg: Dict) -> Dict:
    sys.path.insert(0, "/root/src")
    from train_eval import train_one

    res = train_one(
        env_name=cfg["env"],
        method=cfg["method"],
        seed=cfg["seed"],
        epochs=cfg.get("epochs", 45),
        pred_weight=cfg.get("pred_weight", 1.0),
        lam=cfg.get("lam", 0.01),
        mu=cfg.get("mu", 0.02),
        tau=cfg.get("tau", 0.05),
        eval_mpc=cfg.get("eval_mpc", True),
    )
    res["tag"] = cfg.get("tag", "main")
    print(
        f"[{res['tag']:15s} | {res['env']:10s} | {res['method']:9s} | s={res['seed']} | pw={res['pred_weight']:5.1f} | lam={res['lam']:5.3f}] "
        f"smin={res['sigma_min']:.4f} erank={res['erank']:5.2f} "
        f"R2={res['probe_r2']:.4f} nmse4={res['nmse_h4']:.4f} "
        f"kappa={res['kappa']:.3f} mpc={res.get('mpc_success_rate', -1):.2f} ({res['train_secs']}s)",
        flush=True,
    )
    return res


def default_cfg(tag: str, env: str, method: str, seed: int, **overrides) -> Dict:
    cfg = dict(tag=tag, env=env, method=method, seed=seed, epochs=45, pred_weight=1.0)
    if method == "csb":
        cfg.update(lam=0.05, mu=0.01, tau=0.05)
    else:
        cfg.update(lam=0.01, mu=0.02, tau=0.05)
    cfg.update(overrides)
    return cfg


@app.local_entrypoint()
def main(part: str = "A"):
    methods = ["naive", "ema_tuned", "scalar", "vicreg", "sdb", "csb"]
    jobs: List[Dict] = []

    if part == "A":
        # 1. TwoRoomMaze (6 methods x 5 seeds = 30)
        for m in methods:
            for s in range(5):
                jobs.append(default_cfg("main_tworoom", "tworoom", m, s))
        # 2. DistractorTwoRoom (6 methods x 5 seeds = 30)
        for m in methods:
            for s in range(5):
                jobs.append(default_cfg("main_distractor", "distractor", m, s))
        # 3. Over-whitening ablation: SDB (isotropic) vs CSB (capped tau=0.05) across 250x range of lam (30)
        for lam in [0.002, 0.01, 0.05, 0.15, 0.5]:
            for s in range(3):
                jobs.append(default_cfg("ablation_ow", "tworoom", "sdb", s, lam=lam, mu=2.0 * lam))
                jobs.append(default_cfg("ablation_ow", "tworoom", "csb", s, lam=lam, mu=0.01, tau=0.05))
        out_path = "results/final_partA.json"

    elif part == "B":
        # 1. PixelPendulum with H=22 MPC (6 methods x 5 seeds = 30)
        for m in methods:
            for s in range(5):
                jobs.append(default_cfg("main_pendulum", "pendulum", m, s))
        # 2. Real MuJoCo Reacher-v5 (6 methods x 5 seeds = 30)
        for m in methods:
            for s in range(5):
                jobs.append(default_cfg("main_reacher", "reacher", m, s))
        # 3. Prediction-weight stress test: VICReg vs SDB vs CSB (3 seeds x 3 x 4 = 36)
        for pw in [1.0, 10.0, 50.0, 200.0]:
            for m in ["vicreg", "sdb", "csb"]:
                for s in range(3):
                    jobs.append(default_cfg("stress_pw", "tworoom", m, s, pred_weight=pw))
        out_path = "results/final_partB.json"
    else:
        raise ValueError(f"Unknown part: {part}")

    print(f"Launching {len(jobs)} jobs on Modal (part={part})...", flush=True)
    results = list(run_job.map(jobs))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {len(results)} results to {out_path}")
