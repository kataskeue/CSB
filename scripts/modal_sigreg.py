"""Run SIGReg (LeJEPA, Balestriero & LeCun 2025) baseline across all benchmarks, stress test, and over-whitening sweep."""

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Dict, List

import modal

app = modal.App("jepa-sigreg-bench")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglfw3", "libglew2.2", "libosmesa6", "libegl1")
    .pip_install("torch", "numpy", "scipy", "gymnasium[mujoco]", "pillow")
    .add_local_dir(
        "./",
        remote_path="/root/src",
    )
)


@app.function(image=image, gpu="L4", timeout=600, max_containers=10)
def run_sigreg_job(cfg: Dict) -> Dict:
    sys.path.insert(0, "/root/src")
    import gymnasium as gym
    import numpy as np
    import torch
    import torch.nn.functional as F

    from envs import MuJoCoReacher, PixelPendulum, TwoRoomMaze
    from jepa import (
        JEPAWorldModel,
        cem_plan_action,
        evaluate_rollout_error,
        linear_probe_r2,
        measure_gradient_transfer_kappa,
        representation_metrics,
        sigreg_loss,
    )
    from train_eval import evaluate_mpc_pendulum, evaluate_mpc_reacher

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = torch.device("cuda")

    env_name = cfg["env"]
    d = cfg.get("latent_dim", 16)
    epochs = cfg.get("epochs", 45)
    pred_weight = cfg.get("pred_weight", 1.0)
    lam = cfg.get("lam", 0.05)
    batch_size = 64
    rollout_h = 4
    rng = np.random.default_rng(1000 + cfg["seed"])

    if env_name in ("tworoom", "distractor"):
        env = TwoRoomMaze(distractors=(env_name == "distractor"))
        obs_tr, act_tr, st_tr = env.generate_dataset(300, 16, seed=1000 + cfg["seed"])
        obs_te, act_te, st_te = env.generate_dataset(60, 16, seed=2000 + cfg["seed"])
        is_pixel, in_ch, obs_dim, act_dim, state_dim = True, 3, env.obs_dim, 2, 2
    elif env_name == "pendulum":
        env = PixelPendulum()
        obs_tr, act_tr, st_tr = env.generate_dataset(300, 16, seed=1000 + cfg["seed"])
        obs_te, act_te, st_te = env.generate_dataset(60, 16, seed=2000 + cfg["seed"])
        is_pixel, in_ch, obs_dim, act_dim, state_dim = True, 6, env.obs_dim, 1, 3
    elif env_name == "reacher":
        env = MuJoCoReacher()
        obs_tr, act_tr, st_tr = env.generate_dataset(300, 16, seed=1000 + cfg["seed"])
        obs_te, act_te, st_te = env.generate_dataset(60, 16, seed=2000 + cfg["seed"])
        is_pixel, in_ch, obs_dim, act_dim, state_dim = False, 0, 8, 2, 4
    elif env_name in ("cheetah_state", "hopper_state"):
        gid = "HalfCheetah-v5" if env_name == "cheetah_state" else "Hopper-v5"
        gym_env = gym.make(gid)
        is_pixel, in_ch = False, 0
        obs_dim = int(gym_env.observation_space.shape[0])
        act_dim = int(gym_env.action_space.shape[0])
        state_dim = obs_dim

        def gen_loco(n_eps, seed_off):
            r = np.random.default_rng(seed_off)
            o = np.empty((n_eps, 17, obs_dim), dtype=np.float32)
            a = np.empty((n_eps, 16, act_dim), dtype=np.float32)
            for ep in range(n_eps):
                raw, _ = gym_env.reset(seed=int(r.integers(0, 10**7)))
                o[ep, 0] = raw.astype(np.float32)
                pa = r.uniform(-1, 1, size=act_dim).astype(np.float32)
                for t in range(16):
                    ac = np.clip(0.7 * pa + 0.3 * r.uniform(-1, 1, size=act_dim).astype(np.float32), -1, 1)
                    pa = ac
                    a[ep, t] = ac
                    raw, _, _, _, _ = gym_env.step(ac)
                    o[ep, t + 1] = raw.astype(np.float32)
            return o, a

        o_tr_raw, act_tr = gen_loco(350, 1000 + cfg["seed"])
        o_te_raw, act_te = gen_loco(60, 2000 + cfg["seed"])
        m_o, s_o = o_tr_raw.mean((0, 1), keepdims=True), o_tr_raw.std((0, 1), keepdims=True) + 1e-6
        obs_tr, obs_te = (o_tr_raw - m_o) / s_o, (o_te_raw - m_o) / s_o
        st_tr, st_te = obs_tr.copy(), obs_te.copy()
        env = None
    else:
        raise ValueError(env_name)

    obs_tr_t, act_tr_t = torch.from_numpy(obs_tr), torch.from_numpy(act_tr)
    obs_te_t, act_te_t = torch.from_numpy(obs_te), torch.from_numpy(act_te)

    model = JEPAWorldModel(is_pixel, in_ch, obs_dim, act_dim, latent_dim=d, hidden_dim=256).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    h_off, a_off = torch.arange(rollout_h + 1), torch.arange(rollout_h)

    t0 = time.time()
    for _ in range(epochs):
        model.train()
        for _ in range(40):
            ep_idx = torch.from_numpy(rng.integers(0, len(obs_tr_t), size=batch_size))
            t_idx = torch.from_numpy(rng.integers(0, 16 - rollout_h + 1, size=batch_size))
            o_seq = obs_tr_t[ep_idx[:, None], t_idx[:, None] + h_off[None, :]].to(device, non_blocking=True)
            a_seq = act_tr_t[ep_idx[:, None], t_idx[:, None] + a_off[None, :]].to(device, non_blocking=True)
            B, H1 = o_seq.shape[:2]
            z = model.encoder(o_seq.reshape(B * H1, *o_seq.shape[2:])).reshape(B, H1, d)
            pred_loss = F.mse_loss(model.rollout(z[:, 0], a_seq), z[:, 1:])
            reg_loss, _ = sigreg_loss(z.reshape(B * H1, d), lam=lam)
            opt.zero_grad(set_to_none=True)
            (pred_weight * pred_loss + reg_loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()

    train_secs = time.time() - t0
    model.eval()
    with torch.no_grad():
        o_tr_sub = obs_tr_t[:100, ::2].reshape(-1, *obs_tr_t.shape[2:])
        s_tr_sub = st_tr[:100, ::2].reshape(-1, state_dim)
        Z_tr = np.concatenate([model.encoder(o_tr_sub[i : i + 128].to(device)).cpu().numpy() for i in range(0, len(o_tr_sub), 128)], axis=0)
        o_te_sub = obs_te_t[:, ::2].reshape(-1, *obs_te_t.shape[2:])
        s_te_sub = st_te[:, ::2].reshape(-1, state_dim)
        Z_te = np.concatenate([model.encoder(o_te_sub[i : i + 128].to(device)).cpu().numpy() for i in range(0, len(o_te_sub), 128)], axis=0)

    rep = representation_metrics(torch.from_numpy(Z_te))
    r2 = linear_probe_r2(Z_tr, s_tr_sub, Z_te, s_te_sub)
    roll = evaluate_rollout_error(model, obs_te_t, act_te_t, horizon=8, device=device)
    kappa = measure_gradient_transfer_kappa(model.encoder, obs_te_t[:32, :4].reshape(-1, *obs_te_t.shape[2:]).to(device), lam=0.01)

    mpc_res = {}
    if env_name in ("tworoom", "distractor"):
        from train_eval import evaluate_mpc_tworoom
        mpc_res = evaluate_mpc_tworoom(model, env, device, n_tasks=20, max_steps=24, horizon=12, seed=100 + cfg["seed"])
    elif env_name == "pendulum":
        mpc_res = evaluate_mpc_pendulum(model, env, device, n_tasks=20, max_steps=40, horizon=22, seed=100 + cfg["seed"])
    elif env_name == "reacher":
        mpc_res = evaluate_mpc_reacher(model, env, device, n_tasks=20, max_steps=25, horizon=12, seed=100 + cfg["seed"])

    out = {
        "tag": cfg["tag"],
        "env": env_name,
        "method": "sigreg",
        "seed": cfg["seed"],
        "latent_dim": d,
        "pred_weight": pred_weight,
        "lam": lam,
        "train_secs": round(train_secs, 2),
        "probe_r2": r2,
        "kappa": kappa,
        **rep,
        **roll,
        **mpc_res,
    }
    print(
        f"[{cfg['tag']:15s} | {env_name:13s} | sigreg | pw={pred_weight:5.1f} | lam={lam:5.3f} | s={cfg['seed']}] "
        f"smin={rep['sigma_min']:.4f} erank={rep['erank']:5.1f} R2={r2:.3f} nmse4={roll['nmse_h4']:.3f} "
        f"mpc={mpc_res.get('mpc_success_rate', -1):.2f} ({train_secs:.1f}s)",
        flush=True,
    )
    return out


@app.local_entrypoint()
def main():
    jobs: List[Dict] = []
    # 1. Main 4 planning benchmarks (5 seeds each = 20 runs)
    for env_k, tag in [
        ("tworoom", "main_tworoom"),
        ("distractor", "main_distractor"),
        ("pendulum", "main_pendulum"),
        ("reacher", "main_reacher"),
    ]:
        for s in range(5):
            jobs.append(dict(tag=tag, env=env_k, seed=s, latent_dim=16, lam=0.05))

    # 2. MuJoCo locomotion (3 seeds each = 6 runs)
    for env_k in ["cheetah_state", "hopper_state"]:
        for s in range(3):
            jobs.append(dict(tag=f"loco_{env_k}", env=env_k, seed=s, latent_dim=32, lam=0.05))

    # 3. Prediction-weight stress test (3 seeds x 4 = 12 runs)
    for pw in [1.0, 10.0, 50.0, 200.0]:
        for s in range(3):
            jobs.append(dict(tag="stress_pw", env="tworoom", seed=s, latent_dim=16, pred_weight=pw, lam=0.05))

    # 4. Over-whitening sweep (3 seeds x 5 = 15 runs)
    for lam in [0.002, 0.01, 0.05, 0.15, 0.5]:
        for s in range(3):
            jobs.append(dict(tag="ablation_ow", env="tworoom", seed=s, latent_dim=16, lam=lam))

    print(f"Launching {len(jobs)} SIGReg (LeJEPA) jobs on Modal (default)...", flush=True)
    res = list(run_sigreg_job.map(jobs))
    out_p = "./"
    with open(out_p, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved {len(res)} SIGReg runs to {out_p}")
