"""ICWM1 Corrected PCA-Projected CEM Experiment (MODAL_PROFILE=2, ~$0.08 on L4).

Uses the EXACT evaluate_mpc_reacher protocol (qpos[0]~U(-pi,pi), qpos[1]~U(-2.2,2.2),
set_qpos_qvel, 0.03 early-stop, 0.05 success threshold, identical CEM cost 0.3*mean + 0.7*final,
std=0.8, n_samples=192, n_iters=3, elite_frac=0.1) AND explicitly verifies the zero-action baseline
on the identical tasks and seeds.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import modal

app = modal.App("icwm1-pca-fix")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglfw3", "libglew2.2", "libosmesa6", "libegl1")
    .pip_install("torch", "numpy", "scipy", "gymnasium[mujoco]", "pillow")
    .add_local_dir(str(Path(__file__).resolve().parent.parent / "src"), remote_path="/root/src")
)


def _cem_plan_exact(model, z0, z_goal, action_dim=2, horizon=12, n_samples=192, n_iters=3, elite_frac=0.1,
                    proj_V=None, z_mean=None):
    """Exact replica of src/jepa.py:cem_plan_action, with optional PCA projection on latent distances."""
    import torch
    device = z0.device
    mean = torch.zeros(horizon, action_dim, device=device)
    std = torch.ones(horizon, action_dim, device=device) * 0.8
    n_elite = max(4, int(n_samples * elite_frac))

    z0_rep = z0.unsqueeze(0).expand(n_samples, -1)
    if proj_V is not None:
        zg_p = ((z_goal - z_mean) @ proj_V).unsqueeze(0)  # (1, k)
    else:
        zg_rep = z_goal.unsqueeze(0).expand(n_samples, -1)

    for _ in range(n_iters):
        eps = torch.randn(n_samples, horizon, action_dim, device=device)
        acts = (mean.unsqueeze(0) + std.unsqueeze(0) * eps).clamp(-1.0, 1.0)
        z_roll = model.rollout(z0_rep, acts)
        if proj_V is not None:
            zr_p = (z_roll - z_mean.unsqueeze(0).unsqueeze(0)) @ proj_V  # (N, H, k)
            dists = ((zr_p - zg_p.unsqueeze(1)) ** 2).sum(dim=-1)
        else:
            dists = ((z_roll - zg_rep.unsqueeze(1)) ** 2).sum(dim=-1)
        cost = 0.3 * dists.mean(dim=1) + 0.7 * dists[:, -1]
        elite_idx = torch.topk(cost, k=n_elite, largest=False).indices
        elites = acts[elite_idx]
        mean = elites.mean(dim=0)
        std = elites.std(dim=0).clamp(min=0.05)

    return mean[0].cpu().numpy()


def _eval_reacher_identical(model, env, device, n_tasks=20, max_steps=25, horizon=12, seed=100,
                            proj_V=None, z_mean=None, zero_action=False):
    """Exact replica of src/train_eval.py:evaluate_mpc_reacher on identical start/goal pairs."""
    import numpy as np
    import torch

    model.eval()
    rng = np.random.default_rng(seed)
    init_dists = []
    final_dists = []
    init_within = 0
    successes = 0

    for _ in range(n_tasks):
        env._env.reset(seed=int(rng.integers(0, 10**7)))
        qpos_g = env._env.unwrapped.data.qpos.copy()
        qvel_g = np.zeros_like(env._env.unwrapped.data.qvel)
        qpos_g[0] = rng.uniform(-math.pi, math.pi)
        qpos_g[1] = rng.uniform(-2.2, 2.2)
        og_np, sg_np = env.set_qpos_qvel(qpos_g, qvel_g)
        goal_tip = sg_np[:2].copy()
        zg = model.encoder(torch.from_numpy(og_np).unsqueeze(0).to(device)).squeeze(0)

        qpos_0 = env._env.unwrapped.data.qpos.copy()
        qvel_0 = np.zeros_like(env._env.unwrapped.data.qvel)
        qpos_0[0] = rng.uniform(-math.pi, math.pi)
        qpos_0[1] = rng.uniform(-2.2, 2.2)
        o_np, s_np = env.set_qpos_qvel(qpos_0, qvel_0)

        d0 = float(np.linalg.norm(s_np[:2] - goal_tip))
        init_dists.append(d0)
        if d0 < 0.05:
            init_within += 1

        for _ in range(max_steps):
            if np.linalg.norm(s_np[:2] - goal_tip) < 0.03:
                break
            if zero_action:
                a = np.zeros(2, dtype=np.float32)
            else:
                z = model.encoder(torch.from_numpy(o_np).unsqueeze(0).to(device)).squeeze(0)
                a = _cem_plan_exact(
                    model, z, zg, action_dim=2, horizon=horizon,
                    n_samples=192, n_iters=3, elite_frac=0.1,
                    proj_V=proj_V, z_mean=z_mean,
                )
            o_np, s_np = env.step_env(a)

        d_final = float(np.linalg.norm(s_np[:2] - goal_tip))
        final_dists.append(d_final)
        if d_final < 0.05:
            successes += 1

    return {
        "success_rate": float(successes / n_tasks),
        "final_dist": float(np.mean(final_dists)),
        "init_dist": float(np.mean(init_dists)),
        "init_within": int(init_within),
    }


@app.function(image=image, gpu="L4", timeout=300, max_containers=10)
def run_one(cfg: dict) -> dict:
    sys.path.insert(0, "/root/src")
    import numpy as np
    import torch
    import torch.nn.functional as F
    from envs import MuJoCoReacher
    from jepa import (
        JEPAWorldModel,
        capped_spectral_barrier_loss,
        linear_probe_r2,
        representation_metrics,
        spectral_barrier_loss,
        vicreg_loss,
    )

    t0 = time.perf_counter()
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = torch.device("cuda")
    d = cfg["latent_dim"]
    method = cfg["method"]

    env = MuJoCoReacher()
    n_tr, n_te = 350, 60
    batch_size = 160 if d >= 128 else 64
    obs_tr, act_tr, st_tr = env.generate_dataset(n_tr, 16, seed=1000 + cfg["seed"])
    obs_te, act_te, st_te = env.generate_dataset(n_te, 16, seed=2000 + cfg["seed"])
    obs_tr_t, act_tr_t = torch.from_numpy(obs_tr), torch.from_numpy(act_tr)
    obs_te_t = torch.from_numpy(obs_te)

    model = JEPAWorldModel(False, 0, 8, 2, latent_dim=d, hidden_dim=256).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(1000 + cfg["seed"])
    h_off, a_off = torch.arange(5), torch.arange(4)

    for _ in range(45):
        model.train()
        for _ in range(40):
            ep_idx = torch.from_numpy(rng.integers(0, n_tr, size=batch_size))
            t_idx = torch.from_numpy(rng.integers(0, 13, size=batch_size))
            o_seq = obs_tr_t[ep_idx[:, None], t_idx[:, None] + h_off[None, :]].to(device, non_blocking=True)
            a_seq = act_tr_t[ep_idx[:, None], t_idx[:, None] + a_off[None, :]].to(device, non_blocking=True)
            B, H1 = o_seq.shape[:2]
            z = model.encoder(o_seq.reshape(B * H1, 8)).reshape(B, H1, d)
            pred_loss = F.mse_loss(model.rollout(z[:, 0], a_seq), z[:, 1:])
            z_flat = z.reshape(B * H1, d)
            if method == "csb":
                reg_loss, _ = capped_spectral_barrier_loss(z_flat, lam=cfg["lam"], tau=cfg["tau"], mu=cfg["mu"])
            elif method == "logdet":
                reg_loss, _ = spectral_barrier_loss(z_flat, lam=cfg["lam"], mu=cfg["mu"])
            elif method == "vicreg":
                reg_loss, _ = vicreg_loss(z_flat, var_weight=cfg["var_w"], cov_weight=cfg["cov_w"])
            else:
                raise ValueError(method)
            opt.zero_grad(set_to_none=True)
            (pred_loss + reg_loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()

    model.eval()
    with torch.no_grad():
        Z_tr = model.encoder(obs_tr_t[:100, ::2].reshape(-1, 8).to(device))
        Z_te = model.encoder(obs_te_t[:, ::2].reshape(-1, 8).to(device))

    r2 = linear_probe_r2(Z_tr.cpu().numpy(), st_tr[:100, ::2].reshape(-1, 4), Z_te.cpu().numpy(), st_te[:, ::2].reshape(-1, 4))
    rep = representation_metrics(Z_te)

    # Fit PCA on training latents Z_tr
    z_mean = Z_tr.mean(dim=0)
    _, _, Vh = torch.linalg.svd(Z_tr - z_mean, full_matrices=False)

    task_seed = 100 + cfg["seed"]
    # 1. Zero-action baseline on IDENTICAL tasks
    res_zero = _eval_reacher_identical(model, env, device, n_tasks=20, max_steps=25, horizon=12, seed=task_seed, zero_action=True)
    # 2. Full-space CEM on IDENTICAL tasks
    res_full = _eval_reacher_identical(model, env, device, n_tasks=20, max_steps=25, horizon=12, seed=task_seed, proj_V=None)
    # 3. PCA-projected CEM for k in {4, 6, 8} on IDENTICAL tasks
    pca_res = {}
    for k in [4, 6, 8]:
        proj_V = Vh[:k].T.contiguous()
        pca_res[f"k{k}"] = _eval_reacher_identical(model, env, device, n_tasks=20, max_steps=25, horizon=12, seed=task_seed, proj_V=proj_V, z_mean=z_mean)

    elapsed = time.perf_counter() - t0
    out = {
        **cfg,
        "probe_r2": r2,
        **rep,
        "zero_action": res_zero,
        "full_space": res_full,
        "pca": pca_res,
        "elapsed_s": round(elapsed, 1),
    }
    print(
        f"[{cfg['cfg_id']:12s} d={d:3d} s={cfg['seed']}] init_d={res_full['init_dist']:.3f} zero={100*res_zero['success_rate']:4.1f}% "
        f"| full={100*res_full['success_rate']:5.1f}% | pca4={100*pca_res['k4']['success_rate']:5.1f}% "
        f"pca6={100*pca_res['k6']['success_rate']:5.1f}% pca8={100*pca_res['k8']['success_rate']:5.1f}% ({elapsed:.0f}s)",
        flush=True,
    )
    return out


@app.local_entrypoint()
def main():
    jobs = []
    specs = [
        ("logdet_d16", "logdet", 16, dict(lam=0.20, mu=0.02)),
        ("csb_d16", "csb", 16, dict(lam=0.05, tau=0.05, mu=0.01)),
        ("logdet_d128", "logdet", 128, dict(lam=0.01 * 16.0 / 128.0, mu=0.02)),
        ("csb_d128", "csb", 128, dict(lam=0.05 * 16.0 / 128.0, tau=0.005 * (16.0 / 128.0) ** 2, mu=0.005)),
        ("vicreg_d128", "vicreg", 128, dict(var_w=1.0, cov_w=0.04)),
    ]
    for cid, m, d, params in specs:
        for s in range(3):
            jobs.append(dict(cfg_id=cid, method=m, latent_dim=d, seed=s, **params))
    res = list(run_one.map(jobs))
    out_p = Path(__file__).resolve().parent.parent / "results" / "icwm1_pca_fix.json"
    with open(out_p, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved {len(res)} corrected PCA runs to {out_p}")
