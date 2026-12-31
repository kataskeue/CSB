"""ICWM1 Reviewer-Polish Suite on NVIDIA L4 (MODAL_PROFILE=2):
1. Equal-budget hyperparameter tuning (4 configs x 3 seeds per method: CSB, Log-det, VICReg, SIGReg)
   on TwoRoomMaze (pixel) and MuJoCo Reacher-v5 (state), with latent-vs-physical distance correlation
   and PCA-projected CEM planning diagnostics.
2. Over-whitening mechanism test (TwoRoomMaze at lam=0.5, Log-det vs CSB: full-space vs PCA-projected MPC).
3. Dimension-adaptive scaling at d in {64, 128, 256} on MuJoCo Reacher-v5 (CSB-adaptive vs Log-det-adaptive vs VICReg).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

app = modal.App("icwm1-csb-polish")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglfw3", "libglew2.2", "libosmesa6", "libegl1")
    .pip_install("torch", "numpy", "scipy", "gymnasium[mujoco]", "pillow")
    .add_local_dir(str(Path(__file__).resolve().parent.parent / "src"), remote_path="/root/src")
)


def _distance_correlation(Z: "np.ndarray", S: "np.ndarray", max_pts: int = 250) -> dict:
    """Compute Spearman & Pearson correlation between pairwise latent Euclidean distance and physical state distance."""
    import numpy as np
    from scipy.spatial.distance import pdist
    from scipy.stats import pearsonr, spearmanr

    n = min(len(Z), max_pts)
    idx = np.linspace(0, len(Z) - 1, n, dtype=int)
    dz = pdist(Z[idx], metric="euclidean")
    ds = pdist(S[idx], metric="euclidean")
    if dz.std() < 1e-12 or ds.std() < 1e-12:
        return {"dist_spearman": 0.0, "dist_pearson": 0.0}
    sp = float(spearmanr(dz, ds).statistic)
    pe = float(pearsonr(dz, ds).statistic)
    return {"dist_spearman": sp if np.isfinite(sp) else 0.0, "dist_pearson": pe if np.isfinite(pe) else 0.0}


def _cem_plan_pca(model, z0, z_goal, proj_V, z_mean, horizon, act_dim, act_low, act_high,
                  n_samples=192, n_iters=3, elite_frac=0.125):
    """CEM planning in top-k PCA subspace: minimizes ||(z_H - z_goal) @ V_k||_2^2."""
    import torch
    device = z0.device
    mean = torch.zeros(horizon, act_dim, device=device)
    std = torch.ones(horizon, act_dim, device=device) * (0.5 * (act_high - act_low))
    n_elite = max(4, int(n_samples * elite_frac))
    z0_b = z0.unsqueeze(0).expand(n_samples, -1)
    zg_p = (z_goal - z_mean) @ proj_V  # (k,)

    for _ in range(n_iters):
        eps = torch.randn(n_samples, horizon, act_dim, device=device)
        acts = (mean.unsqueeze(0) + std.unsqueeze(0) * eps).clamp(act_low, act_high)
        with torch.no_grad():
            z_roll = model.rollout(z0_b, acts)
            z_fin_p = (z_roll[:, -1] - z_mean) @ proj_V  # (N, k)
            costs = ((z_fin_p - zg_p.unsqueeze(0)) ** 2).sum(dim=-1)
        elite_idx = torch.topk(costs, k=n_elite, largest=False).indices
        elites = acts[elite_idx]
        mean = elites.mean(dim=0)
        std = elites.std(dim=0).clamp(min=0.05)
    return mean[0].detach().cpu().numpy()


def _eval_pca_mpc_tworoom(model, env, device, proj_V, z_mean, n_tasks=20, max_steps=24, horizon=12, seed=100):
    import numpy as np
    import torch
    rng = np.random.default_rng(seed)
    succ = 0
    for _ in range(n_tasks):
        s = env.sample_valid_state(rng)
        g = env.sample_valid_state(rng)
        while np.linalg.norm(s - g) < 0.45:
            g = env.sample_valid_state(rng)
        with torch.no_grad():
            zg = model.encoder(torch.from_numpy(env.render(g, rng)).unsqueeze(0).to(device))[0]
        hit = False
        for _ in range(max_steps):
            with torch.no_grad():
                z0 = model.encoder(torch.from_numpy(env.render(s, rng)).unsqueeze(0).to(device))[0]
            a = _cem_plan_pca(model, z0, zg, proj_V, z_mean, horizon, 2, -1.0, 1.0)
            s = env.step(s, a)
            if np.linalg.norm(s - g) < 0.14:
                hit = True
                break
        if hit:
            succ += 1
    return succ / n_tasks


def _eval_pca_mpc_reacher(model, env, device, proj_V, z_mean, n_tasks=20, max_steps=25, horizon=12, seed=100):
    import numpy as np
    import torch
    rng = np.random.default_rng(seed)
    succ = 0
    for ti in range(n_tasks):
        # Sample goal configuration
        g_obs, g_st = env.reset_random(seed=seed * 1000 + ti * 2 + 1)
        g_tip = g_st[:2].copy()
        s_obs, s_st = env.reset_random(seed=seed * 1000 + ti * 2)
        with torch.no_grad():
            zg = model.encoder(torch.from_numpy(g_obs).unsqueeze(0).to(device))[0]
        hit = False
        for _ in range(max_steps):
            with torch.no_grad():
                z0 = model.encoder(torch.from_numpy(s_obs).unsqueeze(0).to(device))[0]
            a = _cem_plan_pca(model, z0, zg, proj_V, z_mean, horizon, 2, -1.0, 1.0)
            s_obs, s_st = env.step_env(a)
            if np.linalg.norm(s_st[:2] - g_tip) < 0.05:
                hit = True
                break
        if hit:
            succ += 1
    return succ / n_tasks


@app.function(image=image, gpu="L4", timeout=360, max_containers=10)
def run_one(cfg: dict) -> dict:
    sys.path.insert(0, "/root/src")
    import numpy as np
    import torch
    import torch.nn.functional as F
    from envs import MuJoCoReacher, TwoRoomMaze
    from jepa import (
        JEPAWorldModel,
        capped_spectral_barrier_loss,
        evaluate_rollout_error,
        linear_probe_r2,
        representation_metrics,
        sigreg_loss,
        spectral_barrier_loss,
        vicreg_loss,
    )
    from train_eval import evaluate_mpc_reacher, evaluate_mpc_tworoom

    t0 = time.perf_counter()
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = torch.device("cuda")

    env_name = cfg["env"]
    method = cfg["method"]
    d = cfg["latent_dim"]
    pw = cfg.get("pred_weight", 1.0)

    if env_name == "tworoom":
        env = TwoRoomMaze(distractors=False)
        n_tr, n_te, batch_size = 300, 60, 64
    else:
        env = MuJoCoReacher()
        n_tr, n_te = 350, 60
        batch_size = 160 if d >= 128 else 64  # n = batch_size * 5 > d (e.g., 800 > 256)

    obs_tr, act_tr, st_tr = env.generate_dataset(n_tr, 16, seed=1000 + cfg["seed"])
    obs_te, act_te, st_te = env.generate_dataset(n_te, 16, seed=2000 + cfg["seed"])
    obs_tr_t, act_tr_t = torch.from_numpy(obs_tr), torch.from_numpy(act_tr)
    obs_te_t, act_te_t = torch.from_numpy(obs_te), torch.from_numpy(act_te)

    model = JEPAWorldModel(
        env.is_pixel, env.obs_channels, env.obs_dim, env.action_dim,
        latent_dim=d, hidden_dim=256,
    ).to(device)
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
            z = model.encoder(o_seq.reshape(B * H1, *o_seq.shape[2:])).reshape(B, H1, d)
            pred_loss = F.mse_loss(model.rollout(z[:, 0], a_seq), z[:, 1:])
            z_flat = z.reshape(B * H1, d)

            if method == "csb":
                reg_loss, _ = capped_spectral_barrier_loss(
                    z_flat, lam=cfg["lam"], tau=cfg["tau"], mu=cfg.get("mu", 0.01)
                )
            elif method == "logdet":
                reg_loss, _ = spectral_barrier_loss(
                    z_flat, lam=cfg["lam"], mu=cfg.get("mu", 0.02)
                )
            elif method == "vicreg":
                reg_loss, _ = vicreg_loss(
                    z_flat, var_weight=cfg["var_w"], cov_weight=cfg.get("cov_w", 0.04 * cfg["var_w"])
                )
            elif method == "sigreg":
                reg_loss, _ = sigreg_loss(z_flat, lam=cfg["lam"])
            else:
                raise ValueError(f"Unknown method: {method}")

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

    S_tr = st_tr[:100, ::2].reshape(-1, env.state_dim)
    S_te = st_te[:, ::2].reshape(-1, env.state_dim)
    rep = representation_metrics(torch.from_numpy(Z_te))
    r2 = linear_probe_r2(Z_tr, S_tr, Z_te, S_te)
    roll = evaluate_rollout_error(model, obs_te_t, act_te_t, horizon=8, device=device)
    dcorr = _distance_correlation(Z_te, S_te)

    if env.is_pixel:
        mpc = evaluate_mpc_tworoom(model, env, device, 20, 24, 12, 100 + cfg["seed"])
    else:
        mpc = evaluate_mpc_reacher(model, env, device, 20, 25, 12, 100 + cfg["seed"])

    pca_mpc = None
    if cfg.get("eval_pca_mpc", False):
        k_pca = cfg.get("pca_k", 4 if env.is_pixel else 6)
        Z_tr_t = torch.from_numpy(Z_tr).float().to(device)
        z_mean = Z_tr_t.mean(dim=0)
        Zc = Z_tr_t - z_mean
        _, _, Vh = torch.linalg.svd(Zc, full_matrices=False)
        proj_V = Vh[:k_pca].T.contiguous()  # (d, k_pca)
        if env.is_pixel:
            pca_mpc = _eval_pca_mpc_tworoom(model, env, device, proj_V, z_mean, 20, 24, 12, 100 + cfg["seed"])
        else:
            pca_mpc = _eval_pca_mpc_reacher(model, env, device, proj_V, z_mean, 20, 25, 12, 100 + cfg["seed"])

    elapsed = time.perf_counter() - t0
    out = {
        **cfg,
        "probe_r2": r2,
        **rep,
        **roll,
        **dcorr,
        **mpc,
        "mpc_pca_success_rate": pca_mpc,
        "elapsed_s": round(elapsed, 1),
    }
    pca_str = f" pca_mpc={100*pca_mpc:5.1f}%" if pca_mpc is not None else ""
    print(
        f"[{cfg['tag']:10s} | {env_name:7s} | {method:6s} | {cfg['cfg_id']:14s} | d={d:3d} | s={cfg['seed']}] "
        f"smin={rep['sigma_min']:.5f} er={rep['erank']:5.1f} R2={r2:.3f} sp={dcorr['dist_spearman']:.3f} "
        f"mpc={100*mpc['mpc_success_rate']:5.1f}%{pca_str} ({elapsed:.0f}s)",
        flush=True,
    )
    return out


@app.local_entrypoint()
def main():
    jobs = []

    # 1. Equal-budget hyperparameter tuning (4 configs x 3 seeds per method) on TwoRoomMaze & Reacher
    equal_configs = {
        "csb": [
            ("lam01_t005", dict(lam=0.01, tau=0.005, mu=0.01)),
            ("lam05_t005", dict(lam=0.05, tau=0.005, mu=0.01)),
            ("lam05_t02", dict(lam=0.05, tau=0.02, mu=0.01)),
            ("lam05_t05", dict(lam=0.05, tau=0.05, mu=0.01)),
        ],
        "logdet": [
            ("lam002", dict(lam=0.002, mu=0.02)),
            ("lam01", dict(lam=0.01, mu=0.02)),
            ("lam05", dict(lam=0.05, mu=0.02)),
            ("lam20", dict(lam=0.20, mu=0.02)),
        ],
        "vicreg": [
            ("vw01", dict(var_w=0.1, cov_w=0.004)),
            ("vw05", dict(var_w=0.5, cov_w=0.02)),
            ("vw10", dict(var_w=1.0, cov_w=0.04)),
            ("vw50", dict(var_w=5.0, cov_w=0.20)),
        ],
        "sigreg": [
            ("lam05", dict(lam=0.5)),
            ("lam10", dict(lam=1.0)),
            ("lam50", dict(lam=5.0)),
            ("lam20", dict(lam=20.0)),
        ],
    }

    for env_k in ["tworoom", "reacher"]:
        for method, cfgs in equal_configs.items():
            for cid, params in cfgs:
                for s in range(3):
                    jobs.append(dict(
                        tag="eq_tune", env=env_k, method=method, cfg_id=cid,
                        latent_dim=16, seed=s, eval_pca_mpc=(method in ("logdet", "csb") and cid in ("lam20", "lam05_t05")),
                        **params,
                    ))

    # 2. Over-whitening mechanism: TwoRoomMaze at strong lam=0.5 (Log-det vs CSB, full vs PCA-projected MPC)
    for method, cid, params in [
        ("logdet", "ow_lam50", dict(lam=0.50, mu=0.02)),
        ("csb", "ow_lam50_t05", dict(lam=0.50, tau=0.05, mu=0.01)),
    ]:
        for s in range(3):
            jobs.append(dict(
                tag="ow_mech", env="tworoom", method=method, cfg_id=cid,
                latent_dim=16, seed=s, eval_pca_mpc=True, pca_k=4, **params,
            ))

    # 3. Dimension-adaptive scaling at d in {64, 128, 256} on Reacher-v5
    for d in [64, 128, 256]:
        scale = 16.0 / d
        # CSB dimension-adaptive: tau ~ (16/d)^2, lam ~ 16/d (keeps excess variance budget (d-d_phys)*tau constant!)
        csb_tau = 0.005 * (scale ** 2)
        csb_lam = 0.05 * scale
        # Log-det dimension-adaptive: lam ~ 16/d so target variance 2*lam/mu ~ 16/d (constant total trace)
        ld_lam = 0.01 * scale
        for method, cid, params in [
            ("csb", f"adapt_d{d}", dict(lam=csb_lam, tau=csb_tau, mu=0.005)),
            ("logdet", f"adapt_d{d}", dict(lam=ld_lam, mu=0.02)),
            ("vicreg", f"base_d{d}", dict(var_w=1.0, cov_w=0.04)),
        ]:
            for s in range(3):
                jobs.append(dict(
                    tag="dim_adapt", env="reacher", method=method, cfg_id=cid,
                    latent_dim=d, seed=s, eval_pca_mpc=(d == 128), pca_k=6, **params,
                ))

    print(f"Launching {len(jobs)} ICWM1 polish runs on Modal L4 (max_containers=10)...", flush=True)
    res = list(run_one.map(jobs))
    out_p = Path(__file__).resolve().parent.parent / "results" / "icwm1_polish.json"
    with open(out_p, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved {len(res)} runs to {out_p}")
