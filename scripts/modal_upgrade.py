"""Upgraded Modal GPU benchmark suite for 80%+ ICWM 2027 acceptance:

A. Real 3D MuJoCo Pixel World Models: PixelReacher-v5 (with closed-loop 3D-pixel CEM MPC + 256x256 rollout strip)
   and PixelHalfCheetah-v5 (64x64 3D RGB frames).
B. High-Dimensional Latent Scaling: d in {16, 64, 128} on MuJoCo Reacher-v5 (plus full 64D eigenvalue spectrum).
C. CSB Floor tau-Sweep on MuJoCo Reacher-v5: tau in {0.002, 0.005, 0.01, 0.05, 0.15, 0.30}.
D. MuJoCo Locomotion World Models: HalfCheetah-v5 (17D, 6D act) and Hopper-v5 (11D, 3D act).
"""

from __future__ import annotations

import io
import json
import math
import os
import sys
import time
from typing import Dict, List

import modal

app = modal.App("jepa-csb-upgrade")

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
def run_upgrade_job(cfg: Dict) -> Dict:
    os.environ["MUJOCO_GL"] = "egl"
    sys.path.insert(0, "/root/src")

    import gymnasium as gym
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image

    from jepa import (
        JEPAWorldModel,
        capped_spectral_barrier_loss,
        cem_plan_action,
        evaluate_rollout_error,
        linear_probe_r2,
        measure_gradient_transfer_kappa,
        representation_metrics,
        scalar_barrier_loss,
        spectral_barrier_loss,
        vicreg_loss,
    )

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = torch.device("cuda")

    env_kind = cfg["env"]
    method = cfg["method"]
    d = cfg.get("latent_dim", 16)
    epochs = cfg.get("epochs", 45)
    lam = cfg.get("lam", 0.05 if method == "csb" else 0.01)
    mu = cfg.get("mu", 0.01 if method == "csb" else 0.02)
    tau = cfg.get("tau", 0.05)
    batch_size = cfg.get("batch_size", 64 if d <= 64 else 160)  # ensure n = B*(H+1) >> d
    rollout_h = 4
    rng = np.random.default_rng(1000 + cfg["seed"])

    # --- Build dataset ---
    if env_kind == "pixel_reacher":
        gym_env = gym.make("Reacher-v5", render_mode="rgb_array", width=64, height=64)
        is_pixel, in_ch, obs_dim, act_dim, state_dim = True, 3, 3 * 64 * 64, 2, 4
        n_tr, n_te, ep_len = 220, 40, 14

        def gen_pix_reacher(n_eps, seed_offset):
            r = np.random.default_rng(seed_offset)
            obs = np.empty((n_eps, ep_len + 1, 3, 64, 64), dtype=np.float32)
            acts = np.empty((n_eps, ep_len, 2), dtype=np.float32)
            sts = np.empty((n_eps, ep_len + 1, 4), dtype=np.float32)
            for ep in range(n_eps):
                gym_env.reset(seed=int(r.integers(0, 10**7)))
                qp = gym_env.unwrapped.data.qpos.copy()
                qv = np.zeros_like(gym_env.unwrapped.data.qvel)
                qp[0], qp[1] = r.uniform(-math.pi, math.pi), r.uniform(-2.4, 2.4)
                qv[0], qv[1] = r.uniform(-1.5, 1.5), r.uniform(-1.5, 1.5)
                gym_env.unwrapped.set_state(qp, qv)
                raw = gym_env.unwrapped._get_obs()
                tip = raw[8:10] + raw[4:6]
                sts[ep, 0] = [tip[0], tip[1], raw[0], raw[2]]
                obs[ep, 0] = np.transpose(gym_env.render(), (2, 0, 1)).astype(np.float32) / 255.0
                pa = r.uniform(-1, 1, size=2).astype(np.float32)
                for t in range(ep_len):
                    a = np.clip(0.65 * pa + 0.35 * r.uniform(-1, 1, size=2).astype(np.float32), -1, 1)
                    pa = a
                    acts[ep, t] = a
                    raw, _, _, _, _ = gym_env.step(a)
                    tip = raw[8:10] + raw[4:6]
                    sts[ep, t + 1] = [tip[0], tip[1], raw[0], raw[2]]
                    obs[ep, t + 1] = np.transpose(gym_env.render(), (2, 0, 1)).astype(np.float32) / 255.0
            return obs, acts, sts

        obs_tr, act_tr, st_tr = gen_pix_reacher(n_tr, 1000 + cfg["seed"])
        obs_te, act_te, st_te = gen_pix_reacher(n_te, 2000 + cfg["seed"])

    elif env_kind == "pixel_cheetah":
        gym_env = gym.make("HalfCheetah-v5", render_mode="rgb_array", width=64, height=64)
        is_pixel, in_ch, obs_dim, act_dim, state_dim = True, 3, 3 * 64 * 64, 6, 8
        n_tr, n_te, ep_len = 220, 40, 14

        def gen_pix_cheetah(n_eps, seed_offset):
            r = np.random.default_rng(seed_offset)
            obs = np.empty((n_eps, ep_len + 1, 3, 64, 64), dtype=np.float32)
            acts = np.empty((n_eps, ep_len, 6), dtype=np.float32)
            sts = np.empty((n_eps, ep_len + 1, 8), dtype=np.float32)
            for ep in range(n_eps):
                raw, _ = gym_env.reset(seed=int(r.integers(0, 10**7)))
                sts[ep, 0] = raw[:8].astype(np.float32)
                obs[ep, 0] = np.transpose(gym_env.render(), (2, 0, 1)).astype(np.float32) / 255.0
                pa = r.uniform(-1, 1, size=6).astype(np.float32)
                for t in range(ep_len):
                    a = np.clip(0.7 * pa + 0.3 * r.uniform(-1, 1, size=6).astype(np.float32), -1, 1)
                    pa = a
                    acts[ep, t] = a
                    raw, _, _, _, _ = gym_env.step(a)
                    sts[ep, t + 1] = raw[:8].astype(np.float32)
                    obs[ep, t + 1] = np.transpose(gym_env.render(), (2, 0, 1)).astype(np.float32) / 255.0
            return obs, acts, sts

        obs_tr, act_tr, st_tr = gen_pix_cheetah(n_tr, 1000 + cfg["seed"])
        obs_te, act_te, st_te = gen_pix_cheetah(n_te, 2000 + cfg["seed"])

    elif env_kind in ("reacher_state", "cheetah_state", "hopper_state"):
        from envs import MuJoCoReacher
        if env_kind == "reacher_state":
            env_obj = MuJoCoReacher()
            is_pixel, in_ch, obs_dim, act_dim, state_dim = False, 0, 8, 2, 4
            n_tr, n_te, ep_len = 350, 60, 16
            obs_tr, act_tr, st_tr = env_obj.generate_dataset(n_tr, ep_len, seed=1000 + cfg["seed"])
            obs_te, act_te, st_te = env_obj.generate_dataset(n_te, ep_len, seed=2000 + cfg["seed"])
        else:
            gid = "HalfCheetah-v5" if env_kind == "cheetah_state" else "Hopper-v5"
            gym_env = gym.make(gid)
            is_pixel, in_ch = False, 0
            obs_dim = int(gym_env.observation_space.shape[0])
            act_dim = int(gym_env.action_space.shape[0])
            state_dim = obs_dim
            n_tr, n_te, ep_len = 350, 60, 16

            def gen_loco(n_eps, seed_offset):
                r = np.random.default_rng(seed_offset)
                obs = np.empty((n_eps, ep_len + 1, obs_dim), dtype=np.float32)
                acts = np.empty((n_eps, ep_len, act_dim), dtype=np.float32)
                for ep in range(n_eps):
                    raw, _ = gym_env.reset(seed=int(r.integers(0, 10**7)))
                    obs[ep, 0] = raw.astype(np.float32)
                    pa = r.uniform(-1, 1, size=act_dim).astype(np.float32)
                    for t in range(ep_len):
                        a = np.clip(0.7 * pa + 0.3 * r.uniform(-1, 1, size=act_dim).astype(np.float32), -1, 1)
                        pa = a
                        acts[ep, t] = a
                        raw, _, _, _, _ = gym_env.step(a)
                        obs[ep, t + 1] = raw.astype(np.float32)
                return obs, acts

            obs_tr_raw, act_tr = gen_loco(n_tr, 1000 + cfg["seed"])
            obs_te_raw, act_te = gen_loco(n_te, 2000 + cfg["seed"])
            # Standardize observations using training stats
            m_obs = obs_tr_raw.mean(axis=(0, 1), keepdims=True)
            s_obs = obs_tr_raw.std(axis=(0, 1), keepdims=True) + 1e-6
            obs_tr = (obs_tr_raw - m_obs) / s_obs
            obs_te = (obs_te_raw - m_obs) / s_obs
            st_tr, st_te = obs_tr.copy(), obs_te.copy()
    else:
        raise ValueError(env_kind)

    obs_tr_t, act_tr_t = torch.from_numpy(obs_tr), torch.from_numpy(act_tr)
    obs_te_t, act_te_t = torch.from_numpy(obs_te), torch.from_numpy(act_te)

    is_ema = method == "ema_tuned"
    model = JEPAWorldModel(
        is_pixel=is_pixel,
        in_channels=in_ch,
        obs_dim=obs_dim,
        action_dim=act_dim,
        latent_dim=d,
        hidden_dim=256,
        use_ema=is_ema,
        bottleneck_predictor=is_ema,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    n_eps = obs_tr_t.shape[0]
    max_start = ep_len - rollout_h
    steps_per_epoch = 40
    total_steps = epochs * steps_per_epoch
    h_offsets = torch.arange(rollout_h + 1)
    a_offsets = torch.arange(rollout_h)

    t0 = time.time()
    step = 0
    for ep in range(1, epochs + 1):
        model.train()
        for _ in range(steps_per_epoch):
            step += 1
            ep_idx = torch.from_numpy(rng.integers(0, n_eps, size=batch_size))
            t_idx = torch.from_numpy(rng.integers(0, max_start + 1, size=batch_size))
            o_seq = obs_tr_t[ep_idx[:, None], t_idx[:, None] + h_offsets[None, :]].to(device, non_blocking=True)
            a_seq = act_tr_t[ep_idx[:, None], t_idx[:, None] + a_offsets[None, :]].to(device, non_blocking=True)

            B, H1 = o_seq.shape[:2]
            flat_o = o_seq.reshape(B * H1, *o_seq.shape[2:])
            z_on = model.encoder(flat_o).reshape(B, H1, d)
            if is_ema:
                with torch.no_grad():
                    z_tg = model.target_encoder(flat_o).reshape(B, H1, d)
            else:
                z_tg = z_on

            z_pred = model.rollout(z_on[:, 0], a_seq)
            pred_loss = F.mse_loss(z_pred, z_tg[:, 1:])

            Z_batch = z_on.reshape(B * H1, d)
            if method in ("naive", "ema_tuned"):
                reg_loss = torch.tensor(0.0, device=device)
            elif method == "vicreg":
                reg_loss, _ = vicreg_loss(Z_batch)
            elif method == "scalar":
                reg_loss, _ = scalar_barrier_loss(Z_batch, lam=lam, mu=mu)
            elif method == "sdb":
                reg_loss, _ = spectral_barrier_loss(Z_batch, lam=lam, mu=mu)
            elif method == "csb":
                reg_loss, _ = capped_spectral_barrier_loss(Z_batch, lam=lam, tau=tau, mu=mu)
            else:
                raise ValueError(method)

            loss = pred_loss + reg_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()

            if is_ema:
                prog = step / max(1, total_steps)
                m = 0.999 - 0.009 * 0.5 * (1.0 + math.cos(math.pi * prog))
                model.update_ema(momentum=m)

    train_secs = time.time() - t0

    # Eval
    model.eval()
    with torch.no_grad():
        o_tr_sub = obs_tr_t[:100, ::2].reshape(-1, *obs_tr_t.shape[2:])
        s_tr_sub = st_tr[:100, ::2].reshape(-1, state_dim)
        Z_tr_np = np.concatenate([model.encoder(o_tr_sub[i : i + 128].to(device)).cpu().numpy() for i in range(0, len(o_tr_sub), 128)], axis=0)
        o_te_sub = obs_te_t[:, ::2].reshape(-1, *obs_te_t.shape[2:])
        s_te_sub = st_te[:, ::2].reshape(-1, state_dim)
        Z_te_np = np.concatenate([model.encoder(o_te_sub[i : i + 128].to(device)).cpu().numpy() for i in range(0, len(o_te_sub), 128)], axis=0)

    Z_te_t = torch.from_numpy(Z_te_np)
    rep = representation_metrics(Z_te_t)
    r2 = linear_probe_r2(Z_tr_np, s_tr_sub, Z_te_np, s_te_sub)
    roll = evaluate_rollout_error(model, obs_te_t, act_te_t, horizon=8, device=device)

    # Full sorted eigenvalue spectrum (descending) for Appendix B!
    Z64 = Z_te_t.double()
    Zc64 = Z64 - Z64.mean(0, keepdim=True)
    eigs_desc = sorted(((torch.linalg.svdvals(Zc64) ** 2) / len(Z64)).tolist(), reverse=True)
    while len(eigs_desc) < d:
        eigs_desc.append(0.0)

    # MPC evaluation where applicable
    mpc_res = {}
    rollout_strip_pngs = None
    if env_kind == "reacher_state":
        from train_eval import evaluate_mpc_reacher
        mpc_res = evaluate_mpc_reacher(model, env_obj, device, n_tasks=20, max_steps=25, horizon=12, seed=100 + cfg["seed"])
    elif env_kind == "pixel_reacher":
        # Closed-loop 3D-pixel CEM MPC on Reacher-v5!
        r_eval = np.random.default_rng(100 + cfg["seed"])
        succ = 0
        fdists = []
        save_strip = cfg.get("save_strip", False)
        strip_env = gym.make("Reacher-v5", render_mode="rgb_array", width=256, height=256) if save_strip else None
        for task_i in range(16):
            gym_env.reset(seed=int(r_eval.integers(0, 10**7)))
            qpg = gym_env.unwrapped.data.qpos.copy()
            qvg = np.zeros_like(gym_env.unwrapped.data.qvel)
            qpg[0], qpg[1] = r_eval.uniform(-math.pi, math.pi), r_eval.uniform(-2.0, 2.0)
            gym_env.unwrapped.set_state(qpg, qvg)
            raw_g = gym_env.unwrapped._get_obs()
            goal_tip = (raw_g[8:10] + raw_g[4:6]).copy()
            og = torch.from_numpy(np.transpose(gym_env.render(), (2, 0, 1)).astype(np.float32) / 255.0).unsqueeze(0).to(device)
            zg = model.encoder(og).squeeze(0)

            # Start pose
            qp0 = gym_env.unwrapped.data.qpos.copy()
            qv0 = np.zeros_like(gym_env.unwrapped.data.qvel)
            qp0[0], qp0[1] = r_eval.uniform(-math.pi, math.pi), r_eval.uniform(-2.0, 2.0)
            gym_env.unwrapped.set_state(qp0, qv0)
            raw_c = gym_env.unwrapped._get_obs()
            tip_c = raw_c[8:10] + raw_c[4:6]

            frames_256 = []
            if save_strip and task_i == 0:
                strip_env.reset(seed=0)
                strip_env.unwrapped.set_state(qpg, qvg)
                goal_img256 = strip_env.render()
                strip_env.unwrapped.set_state(qp0, qv0)
                frames_256.append(strip_env.render())

            for st_i in range(22):
                if np.linalg.norm(tip_c - goal_tip) < 0.035:
                    break
                oc = torch.from_numpy(np.transpose(gym_env.render(), (2, 0, 1)).astype(np.float32) / 255.0).unsqueeze(0).to(device)
                zc = model.encoder(oc).squeeze(0)
                a = cem_plan_action(model, zc, zg, action_dim=2, horizon=10, n_samples=160, n_iters=3)
                raw_c, _, _, _, _ = gym_env.step(a)
                tip_c = raw_c[8:10] + raw_c[4:6]
                if save_strip and task_i == 0 and st_i in (4, 10, 21):
                    strip_env.unwrapped.set_state(gym_env.unwrapped.data.qpos.copy(), gym_env.unwrapped.data.qvel.copy())
                    frames_256.append(strip_env.render())

            df = float(np.linalg.norm(tip_c - goal_tip))
            fdists.append(df)
            if df < 0.06:
                succ += 1
            if save_strip and task_i == 0:
                strip_env.unwrapped.set_state(gym_env.unwrapped.data.qpos.copy(), gym_env.unwrapped.data.qvel.copy())
                if len(frames_256) < 4:
                    frames_256.append(strip_env.render())
                frames_256.append(goal_img256)
                rollout_strip_pngs = []
                for im in frames_256:
                    buf = io.BytesIO()
                    Image.fromarray(im).save(buf, format="PNG")
                    rollout_strip_pngs.append(buf.getvalue())
                strip_env.close()

        mpc_res = {"mpc_success_rate": float(succ / 16.0), "mpc_final_dist": float(np.mean(fdists))}
        gym_env.close()
    elif env_kind == "pixel_cheetah":
        gym_env.close()

    out = {
        "tag": cfg["tag"],
        "env": env_kind,
        "method": method,
        "seed": cfg["seed"],
        "latent_dim": d,
        "lam": lam,
        "mu": mu,
        "tau": tau,
        "train_secs": round(train_secs, 2),
        "probe_r2": r2,
        **rep,
        **roll,
        **mpc_res,
        "eigs_desc": eigs_desc[:64],
    }
    if rollout_strip_pngs is not None:
        out["rollout_strip_pngs"] = rollout_strip_pngs
    print(
        f"[{cfg['tag']:14s} | {env_kind:13s} | {method:9s} | d={d:3d} | tau={tau:5.3f} | s={cfg['seed']}] "
        f"smin={rep['sigma_min']:.4f} erank={rep['erank']:5.1f} R2={r2:.3f} nmse4={roll['nmse_h4']:.3f} "
        f"mpc={mpc_res.get('mpc_success_rate', -1):.2f} ({train_secs:.1f}s)",
        flush=True,
    )
    return out


@app.local_entrypoint()
def main(part: str = "state"):
    jobs: List[Dict] = []

    if part == "pixel":
        # A1. Real 3D MuJoCo PixelReacher-v5 (5 methods x 3 seeds = 15 runs; save 256x256 rollout strip on csb seed 0)
        for m in ["naive", "ema_tuned", "vicreg", "sdb", "csb"]:
            for s in range(3):
                jobs.append(dict(
                    tag="pix_reacher", env="pixel_reacher", method=m, seed=s, latent_dim=16, epochs=40,
                    tau=0.01, lam=0.05 if m == "csb" else 0.01, mu=0.005 if m == "csb" else 0.02,
                    save_strip=(m == "csb" and s == 0),
                ))

        # A2. Real 3D MuJoCo PixelHalfCheetah-v5 (5 methods x 3 seeds = 15 runs)
        for m in ["naive", "ema_tuned", "vicreg", "sdb", "csb"]:
            for s in range(3):
                jobs.append(dict(
                    tag="pix_cheetah", env="pixel_cheetah", method=m, seed=s, latent_dim=32, epochs=35,
                    tau=0.02, lam=0.05 if m == "csb" else 0.01, mu=0.005 if m == "csb" else 0.02,
                ))
        out_path = "./"

    elif part == "state":
        # B. High-dimensional latent scaling d in {16, 64, 128} on MuJoCo Reacher-v5 (3 methods x 3 dims x 3 seeds = 27)
        for d in [16, 64, 128]:
            for m in ["vicreg", "sdb", "csb"]:
                for s in range(3):
                    jobs.append(dict(
                        tag="d_scaling", env="reacher_state", method=m, seed=s, latent_dim=d, epochs=45,
                        tau=0.01, lam=0.05 if m == "csb" else 0.01, mu=0.005 if m == "csb" else 0.02,
                    ))

        # C. CSB tau-sensitivity sweep on MuJoCo Reacher-v5 (6 taus x 3 seeds = 18)
        for tau in [0.002, 0.005, 0.01, 0.05, 0.15, 0.30]:
            for s in range(3):
                jobs.append(dict(
                    tag="tau_sweep", env="reacher_state", method="csb", seed=s, latent_dim=16, epochs=45,
                    tau=tau, lam=0.05, mu=0.005,
                ))

        # D. MuJoCo Locomotion (HalfCheetah-v5 & Hopper-v5, 6 methods x 3 seeds = 36)
        for env_k in ["cheetah_state", "hopper_state"]:
            for m in ["naive", "ema_tuned", "scalar", "vicreg", "sdb", "csb"]:
                for s in range(3):
                    jobs.append(dict(
                        tag=f"loco_{env_k}", env=env_k, method=m, seed=s, latent_dim=32, epochs=45,
                        tau=0.02, lam=0.05 if m == "csb" else 0.01, mu=0.005 if m == "csb" else 0.02,
                    ))
        out_path = "./"
    else:
        raise ValueError(part)

    print(f"Launching {len(jobs)} upgraded jobs (part={part}) on Modal (default)...", flush=True)
    results = list(run_upgrade_job.map(jobs))

    strip_dir = "./"
    os.makedirs(strip_dir, exist_ok=True)
    clean_results = []
    for r in results:
        if "rollout_strip_pngs" in r:
            for idx, b in enumerate(r.pop("rollout_strip_pngs")):
                with open(os.path.join(strip_dir, f"frame_{idx}.png"), "wb") as f:
                    f.write(b)
            print(f"Saved 256x256 3D PixelReacher MPC rollout strip to {strip_dir}")
        clean_results.append(r)

    with open(out_path, "w") as f:
        json.dump(clean_results, f, indent=2)
    print(f"Saved {len(clean_results)} results to {out_path}")
