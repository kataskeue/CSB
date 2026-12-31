"""ICWM1 Matched-Weight 200x Prediction-Weight Stress Ablation on TwoRoomMaze (9 L4 runs, ~$0.06, ~45s).

Tests strictly matched barrier weights lambda in {0.01, 0.05} at alpha_pred = 200:
  - Log-det (lam=0.05, mu=0.02) and Log-det (lam=0.05, mu=0.10, fixed 2*lam/mu=1) vs CSB (lam=0.05, tau=0.05, mu=0.01)
  - CSB (lam=0.01, tau=0.05, mu=0.01) vs Log-det (lam=0.01, mu=0.02)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import modal

app = modal.App("icwm1-stress-matched")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglfw3", "libglew2.2", "libosmesa6", "libegl1")
    .pip_install("torch", "numpy", "scipy", "gymnasium[mujoco]", "pillow")
    .add_local_dir(str(Path(__file__).resolve().parent.parent / "src"), remote_path="/root/src")
)


@app.function(image=image, gpu="L4", timeout=300, max_containers=9)
def run_one(cfg: dict) -> dict:
    sys.path.insert(0, "/root/src")
    import numpy as np
    import torch
    import torch.nn.functional as F
    from envs import TwoRoomMaze
    from jepa import (
        JEPAWorldModel,
        capped_spectral_barrier_loss,
        evaluate_rollout_error,
        linear_probe_r2,
        representation_metrics,
        spectral_barrier_loss,
    )
    from train_eval import evaluate_mpc_tworoom

    t0 = time.perf_counter()
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = torch.device("cuda")
    d = 16
    pw = 200.0

    env = TwoRoomMaze(distractors=False)
    obs_tr, act_tr, st_tr = env.generate_dataset(300, 16, seed=1000 + cfg["seed"])
    obs_te, act_te, st_te = env.generate_dataset(60, 16, seed=2000 + cfg["seed"])
    obs_tr_t, act_tr_t = torch.from_numpy(obs_tr), torch.from_numpy(act_tr)
    obs_te_t, act_te_t = torch.from_numpy(obs_te), torch.from_numpy(act_te)

    model = JEPAWorldModel(True, env.obs_channels, env.obs_dim, env.action_dim, latent_dim=d, hidden_dim=256).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(1000 + cfg["seed"])
    h_off, a_off = torch.arange(5), torch.arange(4)

    for _ in range(45):
        model.train()
        for _ in range(40):
            ep_idx = torch.from_numpy(rng.integers(0, 300, size=64))
            t_idx = torch.from_numpy(rng.integers(0, 13, size=64))
            o_seq = obs_tr_t[ep_idx[:, None], t_idx[:, None] + h_off[None, :]].to(device, non_blocking=True)
            a_seq = act_tr_t[ep_idx[:, None], t_idx[:, None] + a_off[None, :]].to(device, non_blocking=True)
            B, H1 = o_seq.shape[:2]
            z = model.encoder(o_seq.reshape(B * H1, *o_seq.shape[2:])).reshape(B, H1, d)
            pred_loss = F.mse_loss(model.rollout(z[:, 0], a_seq), z[:, 1:])
            z_flat = z.reshape(B * H1, d)
            if cfg["method"] == "csb":
                reg_loss, _ = capped_spectral_barrier_loss(z_flat, lam=cfg["lam"], tau=cfg["tau"], mu=cfg["mu"])
            else:
                reg_loss, _ = spectral_barrier_loss(z_flat, lam=cfg["lam"], mu=cfg["mu"])
            opt.zero_grad(set_to_none=True)
            (pw * pred_loss + reg_loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()

    model.eval()
    with torch.no_grad():
        o_tr_sub = obs_tr_t[:100, ::2].reshape(-1, *obs_tr_t.shape[2:])
        o_te_sub = obs_te_t[:, ::2].reshape(-1, *obs_te_t.shape[2:])
        Z_tr = np.concatenate([model.encoder(o_tr_sub[i:i+128].to(device)).cpu().numpy() for i in range(0, len(o_tr_sub), 128)])
        Z_te = np.concatenate([model.encoder(o_te_sub[i:i+128].to(device)).cpu().numpy() for i in range(0, len(o_te_sub), 128)])

    rep = representation_metrics(torch.from_numpy(Z_te))
    r2 = linear_probe_r2(Z_tr, st_tr[:100, ::2].reshape(-1, env.state_dim), Z_te, st_te[:, ::2].reshape(-1, env.state_dim))
    roll = evaluate_rollout_error(model, obs_te_t, act_te_t, horizon=8, device=device)
    mpc = evaluate_mpc_tworoom(model, env, device, 20, 24, 12, 100 + cfg["seed"])
    elapsed = time.perf_counter() - t0
    out = {**cfg, "pred_weight": pw, "probe_r2": r2, **rep, **roll, **mpc, "elapsed_s": round(elapsed, 1)}
    print(f"[{cfg['cfg_id']:18s} s={cfg['seed']}] smin={rep['sigma_min']:.5f} er={rep['erank']:4.1f} R2={r2:.3f} mpc={100*mpc['mpc_success_rate']:5.1f}% ({elapsed:.0f}s)", flush=True)
    return out


@app.local_entrypoint()
def main():
    specs = [
        ("logdet_l05_m02", "logdet", dict(lam=0.05, mu=0.02)),
        ("logdet_l05_m10", "logdet", dict(lam=0.05, mu=0.10)),
        ("csb_l01_t05_m01", "csb", dict(lam=0.01, tau=0.05, mu=0.01)),
    ]
    jobs = [dict(cfg_id=cid, method=m, seed=s, **p) for cid, m, p in specs for s in range(3)]
    res = list(run_one.map(jobs))
    out_p = Path(__file__).resolve().parent.parent / "results" / "icwm1_stress_matched.json"
    with open(out_p, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved {len(res)} matched-weight 200x stress runs to {out_p}")
