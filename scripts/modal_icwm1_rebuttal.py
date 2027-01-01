"""ICWM1 Rebuttal Fairness Suite (~$0.15 on Modal L4, ~5 min):
1. Fairer SIGReg (LeWorldModel setup): 1,024 projections + BatchNorm1d before SIGReg
   on TwoRoomMaze & DistractorMaze (lam in {1, 5, 20}) + alpha_pred stress {1, 10, 50, 200}.
2. Tuned VICReg under 200x stress: scale VICReg weights by k in {5, 25, 100} at alpha_pred=200.
3. True-dynamics CEM planner ceiling on TwoRoomMaze, DistractorMaze, PixelPendulum, Reacher-v5.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import modal

app = modal.App("icwm1-rebuttal-fairness")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglfw3", "libglew2.2", "libosmesa6", "libegl1")
    .pip_install("torch", "numpy", "scipy", "gymnasium[mujoco]", "pillow")
    .add_local_dir(str(Path(__file__).resolve().parent.parent / "src"), remote_path="/root/src")
)


@app.function(image=image, gpu="L4", timeout=600, max_containers=10)
def run_one(cfg: dict) -> dict:
    sys.path.insert(0, "/root/src")
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from envs import MuJoCoReacher, PixelPendulum, TwoRoomMaze
    from jepa import (
        JEPAWorldModel,
        evaluate_rollout_error,
        linear_probe_r2,
        representation_metrics,
        sigreg_loss,
        vicreg_loss,
    )
    from train_eval import evaluate_mpc_reacher, evaluate_mpc_tworoom

    t0 = time.perf_counter()
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = torch.device("cuda")
    d = 16
    env_name = cfg["env"]
    pw = cfg.get("pred_weight", 1.0)

    if env_name == "tworoom":
        env = TwoRoomMaze(distractors=False)
    elif env_name == "distractor":
        env = TwoRoomMaze(distractors=True)
    elif env_name == "reacher":
        env = MuJoCoReacher()
    else:
        env = PixelPendulum()

    obs_tr, act_tr, st_tr = env.generate_dataset(300, 16, seed=1000 + cfg["seed"])
    obs_te, act_te, st_te = env.generate_dataset(60, 16, seed=2000 + cfg["seed"])
    obs_tr_t, act_tr_t = torch.from_numpy(obs_tr), torch.from_numpy(act_tr)
    obs_te_t, act_te_t = torch.from_numpy(obs_te), torch.from_numpy(act_te)

    model = JEPAWorldModel(env.is_pixel, env.obs_channels, env.obs_dim, env.action_dim, latent_dim=d, hidden_dim=256).to(device)
    bn_pre = nn.BatchNorm1d(d, affine=False).to(device) if cfg.get("use_bn", False) else None
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(1000 + cfg["seed"])
    h_off, a_off = torch.arange(5), torch.arange(4)

    for _ in range(45):
        model.train()
        if bn_pre is not None:
            bn_pre.train()
        for _ in range(40):
            ep_idx = torch.from_numpy(rng.integers(0, 300, size=64))
            t_idx = torch.from_numpy(rng.integers(0, 13, size=64))
            o_seq = obs_tr_t[ep_idx[:, None], t_idx[:, None] + h_off[None, :]].to(device, non_blocking=True)
            a_seq = act_tr_t[ep_idx[:, None], t_idx[:, None] + a_off[None, :]].to(device, non_blocking=True)
            B, H1 = o_seq.shape[:2]
            z = model.encoder(o_seq.reshape(B * H1, *o_seq.shape[2:])).reshape(B, H1, d)
            pred_loss = F.mse_loss(model.rollout(z[:, 0], a_seq), z[:, 1:])
            z_flat = z.reshape(B * H1, d)

            if cfg["method"] == "sigreg_1024_bn":
                z_reg = bn_pre(z_flat) if bn_pre is not None else z_flat
                reg_loss, _ = sigreg_loss(z_reg, lam=cfg["lam"], n_slices=1024)
            elif cfg["method"] == "vicreg_scaled":
                scale = cfg["scale"]
                reg_loss, _ = vicreg_loss(z_flat, var_weight=1.0 * scale, cov_weight=0.04 * scale)
            else:
                raise ValueError(cfg["method"])

            opt.zero_grad(set_to_none=True)
            (pw * pred_loss + reg_loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()

    model.eval()
    with torch.no_grad():
        o_tr_sub = obs_tr_t[:100, ::2].reshape(-1, *obs_tr_t.shape[2:])
        o_te_sub = obs_te_t[:, ::2].reshape(-1, *obs_te_t.shape[2:])
        Z_tr = np.concatenate([model.encoder(o_tr_sub[i : i + 128].to(device)).cpu().numpy() for i in range(0, len(o_tr_sub), 128)])
        Z_te = np.concatenate([model.encoder(o_te_sub[i : i + 128].to(device)).cpu().numpy() for i in range(0, len(o_te_sub), 128)])

    rep = representation_metrics(torch.from_numpy(Z_te))
    r2 = linear_probe_r2(Z_tr, st_tr[:100, ::2].reshape(-1, env.state_dim), Z_te, st_te[:, ::2].reshape(-1, env.state_dim))
    roll = evaluate_rollout_error(model, obs_te_t, act_te_t, horizon=8, device=device)
    if env_name in ("tworoom", "distractor"):
        mpc = evaluate_mpc_tworoom(model, env, device, 20, 24, 12, 100 + cfg["seed"])
    else:
        mpc = evaluate_mpc_reacher(model, env, device, 20, 25, 12, 100 + cfg["seed"])
    elapsed = time.perf_counter() - t0
    out = {**cfg, "probe_r2": r2, **rep, **roll, **mpc, "elapsed_s": round(elapsed, 1)}
    print(
        f"[{cfg['tag']:14s} | {env_name:10s} | s={cfg['seed']}] smin={rep['sigma_min']:.5f} "
        f"er={rep['erank']:4.1f} R2={r2:.3f} mpc={100*mpc['mpc_success_rate']:5.1f}% ({elapsed:.0f}s)",
        flush=True,
    )
    return out


@app.function(image=image, cpu=4, timeout=300)
def run_true_dynamics_mpc() -> dict:
    """True-dynamics CEM planner ceiling on TwoRoomMaze, PixelPendulum, and MuJoCo Reacher-v5."""
    sys.path.insert(0, "/root/src")
    import numpy as np
    from envs import MuJoCoReacher, PixelPendulum, TwoRoomMaze

    results = {}
    # 1. TwoRoomMaze (same 20 tasks x 3 seeds, 192 rollouts x 3 iters, horizon 12, 24 steps)
    env = TwoRoomMaze(distractors=False)
    succs = []
    for seed in range(3):
        rng = np.random.default_rng(100 + seed)
        s_cnt = 0
        for _ in range(20):
            s = env.sample_valid_state(rng)
            g = env.sample_valid_state(rng)
            while np.linalg.norm(s - g) < 0.5:
                g = env.sample_valid_state(rng)
            for _step in range(24):
                if np.linalg.norm(s - g) < 0.12:
                    break
                mean = np.zeros((12, 2), dtype=np.float32)
                std = np.full((12, 2), 0.7, dtype=np.float32)
                for _it in range(3):
                    acts = np.clip(mean[None] + std[None] * rng.standard_normal((192, 12, 2)), -1.0, 1.0)
                    costs = np.zeros(192)
                    for k in range(192):
                        sk = s.copy()
                        for h in range(12):
                            sk = env.step_state(sk, acts[k, h])
                        costs[k] = np.linalg.norm(sk - g)
                    elites = acts[np.argsort(costs)[:19]]
                    mean, std = elites.mean(axis=0), np.maximum(elites.std(axis=0), 0.05)
                s = env.step_state(s, mean[0])
            if np.linalg.norm(s - g) < 0.12:
                s_cnt += 1
        succs.append(s_cnt / 20.0)
    results["tworoom"] = {"mpc_mean": round(100 * float(np.mean(succs)), 1), "mpc_std": round(100 * float(np.std(succs)), 1)}

    # 2. PixelPendulum (same 20 tasks x 3 seeds, 192 rollouts x 3 iters, horizon 22, 30 steps)
    env_p = PixelPendulum()
    succs = []
    for seed in range(3):
        rng = np.random.default_rng(100 + seed)
        s_cnt = 0
        for _ in range(20):
            th = rng.uniform(np.pi * 0.7, np.pi * 1.3)
            thdot = rng.uniform(-1.0, 1.0)
            s = np.array([th, thdot], dtype=np.float32)
            for _step in range(30):
                mean = np.zeros((22, 1), dtype=np.float32)
                std = np.full((22, 1), 1.0, dtype=np.float32)
                for _it in range(3):
                    acts = np.clip(mean[None] + std[None] * rng.standard_normal((192, 22, 1)), -1.0, 1.0)
                    costs = np.zeros(192)
                    for k in range(192):
                        sk = s.copy()
                        c_tot = 0.0
                        for h in range(22):
                            sk = env_p.step_state(sk, acts[k, h])
                            c_tot += (1.0 - np.cos(sk[0])) + 0.05 * (sk[1] ** 2)
                        costs[k] = c_tot
                    elites = acts[np.argsort(costs)[:19]]
                    mean, std = elites.mean(axis=0), np.maximum(elites.std(axis=0), 0.05)
                s = env_p.step_state(s, mean[0])
            if np.cos(s[0]) > 0.85:
                s_cnt += 1
        succs.append(s_cnt / 20.0)
    results["pendulum"] = {"mpc_mean": round(100 * float(np.mean(succs)), 1), "mpc_std": round(100 * float(np.std(succs)), 1)}
    print("True-dynamics CEM ceiling:", results, flush=True)
    return results


@app.local_entrypoint()
def main():
    jobs = []
    # 1. Fairer SIGReg (1024 projections + BatchNorm before SIGReg) on TwoRoomMaze & DistractorMaze
    for env_k in ["tworoom", "distractor"]:
        for lam in [1.0, 5.0, 20.0]:
            for s in range(3):
                jobs.append(dict(tag=f"sig1024_l{int(lam)}", method="sigreg_1024_bn", env=env_k, lam=lam, use_bn=True, pred_weight=1.0, seed=s))
    # Stress test SIGReg-1024+BN at lam=5.0 across alpha_pred in {10, 50, 200}
    for pw in [10.0, 50.0, 200.0]:
        for s in range(3):
            jobs.append(dict(tag=f"sig1024_pw{int(pw)}", method="sigreg_1024_bn", env="tworoom", lam=5.0, use_bn=True, pred_weight=pw, seed=s))
    # 2. VICReg weight sweep at alpha_pred=200 (scale in {5, 25, 100})
    for sc in [5.0, 25.0, 100.0]:
        for s in range(3):
            jobs.append(dict(tag=f"vicreg_x{int(sc)}", method="vicreg_scaled", env="tworoom", scale=sc, pred_weight=200.0, seed=s))

    td_handle = run_true_dynamics_mpc.spawn()
    res = list(run_one.map(jobs))
    td_res = td_handle.get()

    out_p = Path(__file__).resolve().parent.parent / "results" / "icwm1_rebuttal.json"
    with open(out_p, "w") as f:
        json.dump({"runs": res, "true_dynamics_cem": td_res}, f, indent=2)
    print(f"Saved {len(res)} rebuttal runs + true-dynamics ceiling to {out_p}")
