"""Train & evaluate JEPA world models across 4 environments and 6 methods."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

from envs import MuJoCoReacher, PixelPendulum, TwoRoomMaze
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


def get_device(prefer_mps: bool = True) -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_mps and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_env(env_name: str):
    if env_name == "tworoom":
        return TwoRoomMaze(distractors=False)
    elif env_name == "distractor":
        return TwoRoomMaze(distractors=True)
    elif env_name == "pendulum":
        return PixelPendulum()
    elif env_name == "reacher":
        return MuJoCoReacher()
    raise ValueError(f"Unknown env: {env_name}")


@torch.no_grad()
def evaluate_mpc_tworoom(
    model: JEPAWorldModel,
    env: TwoRoomMaze,
    device: torch.device,
    n_tasks: int = 20,
    max_steps: int = 24,
    horizon: int = 12,
    seed: int = 123,
) -> Dict[str, float]:
    model.eval()
    rng = np.random.default_rng(seed)
    final_dists = []
    successes = 0
    for i in range(n_tasks):
        if i < n_tasks // 2:
            while True:
                s0 = env.sample_valid_state(rng)
                if s0[0] < 0.40:
                    break
            while True:
                sg = env.sample_valid_state(rng)
                if sg[0] > 0.60:
                    break
        else:
            s0 = env.sample_valid_state(rng)
            sg = env.sample_valid_state(rng)

        og = torch.from_numpy(env.render(sg, rng)).unsqueeze(0).to(device)
        zg = model.encoder(og).squeeze(0)
        st = s0.copy()
        for _ in range(max_steps):
            if np.linalg.norm(st - sg) < 0.10:
                break
            o = torch.from_numpy(env.render(st, rng)).unsqueeze(0).to(device)
            z = model.encoder(o).squeeze(0)
            a = cem_plan_action(model, z, zg, action_dim=2, horizon=horizon, n_samples=192, n_iters=3)
            st = env.step(st, a)
        d_final = float(np.linalg.norm(st - sg))
        final_dists.append(d_final)
        if d_final < 0.12:
            successes += 1
    return {"mpc_success_rate": float(successes / n_tasks), "mpc_final_dist": float(np.mean(final_dists))}


@torch.no_grad()
def evaluate_mpc_pendulum(
    model: JEPAWorldModel,
    env: PixelPendulum,
    device: torch.device,
    n_tasks: int = 20,
    max_steps: int = 40,
    horizon: int = 22,
    seed: int = 123,
) -> Dict[str, float]:
    """Evaluate closed-loop CEM goal-reaching to upright (theta=0) from broad initial angles."""
    model.eval()
    rng = np.random.default_rng(seed)
    goal_raw = np.array([0.0, 0.0], dtype=np.float32)
    og = torch.from_numpy(env.render_stack(goal_raw, goal_raw)).unsqueeze(0).to(device)
    zg = model.encoder(og).squeeze(0)

    final_cos = []
    successes = 0
    for _ in range(n_tasks):
        # Broad initial angles across [-2.2, 2.2] rad (tests nonlinear stabilization & swing-up)
        th0 = rng.uniform(-2.2, 2.2)
        raw_prev = np.array([th0, rng.uniform(-1.0, 1.0)], dtype=np.float32)
        raw_curr = env.step(raw_prev, np.array([0.0], dtype=np.float32))
        best_cos = -1.0
        for _ in range(max_steps):
            o = torch.from_numpy(env.render_stack(raw_prev, raw_curr)).unsqueeze(0).to(device)
            z = model.encoder(o).squeeze(0)
            a = cem_plan_action(model, z, zg, action_dim=1, horizon=horizon, n_samples=192, n_iters=3)
            raw_next = env.step(raw_curr, a)
            raw_prev, raw_curr = raw_curr, raw_next
            best_cos = max(best_cos, math.cos(float(raw_curr[0])))
        c_final = math.cos(float(raw_curr[0]))
        final_cos.append(c_final)
        if c_final > 0.85:
            successes += 1
    return {"mpc_success_rate": float(successes / n_tasks), "mpc_final_cos": float(np.mean(final_cos))}


@torch.no_grad()
def evaluate_mpc_reacher(
    model: JEPAWorldModel,
    env: MuJoCoReacher,
    device: torch.device,
    n_tasks: int = 20,
    max_steps: int = 25,
    horizon: int = 12,
    seed: int = 123,
) -> Dict[str, float]:
    """Evaluate closed-loop latent CEM reaching to random valid 2-link arm goal states."""
    model.eval()
    rng = np.random.default_rng(seed)
    final_dists = []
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

        # Sample start pose
        qpos_0 = env._env.unwrapped.data.qpos.copy()
        qvel_0 = np.zeros_like(env._env.unwrapped.data.qvel)
        qpos_0[0] = rng.uniform(-math.pi, math.pi)
        qpos_0[1] = rng.uniform(-2.2, 2.2)
        o_np, s_np = env.set_qpos_qvel(qpos_0, qvel_0)

        for _ in range(max_steps):
            if np.linalg.norm(s_np[:2] - goal_tip) < 0.03:
                break
            z = model.encoder(torch.from_numpy(o_np).unsqueeze(0).to(device)).squeeze(0)
            a = cem_plan_action(model, z, zg, action_dim=2, horizon=horizon, n_samples=192, n_iters=3)
            o_np, s_np = env.step_env(a)

        d_final = float(np.linalg.norm(s_np[:2] - goal_tip))
        final_dists.append(d_final)
        if d_final < 0.05:
            successes += 1

    return {"mpc_success_rate": float(successes / n_tasks), "mpc_final_dist": float(np.mean(final_dists))}


def train_one(
    env_name: str,
    method: str,
    seed: int = 0,
    n_train_eps: int = 300,
    n_test_eps: int = 60,
    ep_len: int = 16,
    latent_dim: int = 16,
    epochs: int = 45,
    batch_size: int = 64,
    rollout_h: int = 4,
    lr: float = 1e-3,
    pred_weight: float = 1.0,
    lam: float = 0.01,
    mu: float = 0.02,
    tau: float = 0.05,
    vicreg_var: float = 1.0,
    vicreg_cov: float = 0.04,
    weight_decay: float = 0.0,
    eval_mpc: bool = True,
) -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = get_device()

    env = make_env(env_name)
    obs_tr, act_tr, st_tr = env.generate_dataset(n_train_eps, ep_len, seed=1000 + seed)
    obs_te, act_te, st_te = env.generate_dataset(n_test_eps, ep_len, seed=2000 + seed)

    obs_tr_t = torch.from_numpy(obs_tr)
    act_tr_t = torch.from_numpy(act_tr)
    obs_te_t = torch.from_numpy(obs_te)
    act_te_t = torch.from_numpy(act_te)

    is_ema = method in ("ema", "ema_tuned")
    model = JEPAWorldModel(
        is_pixel=env.is_pixel,
        in_channels=env.obs_channels,
        obs_dim=env.obs_dim,
        action_dim=env.action_dim,
        latent_dim=latent_dim,
        hidden_dim=256,
        use_ema=is_ema,
        bottleneck_predictor=(method == "ema_tuned"),
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    n_eps = obs_tr_t.shape[0]
    max_start = ep_len - rollout_h
    steps_per_epoch = 40
    total_steps = epochs * steps_per_epoch
    h_offsets = torch.arange(rollout_h + 1)
    a_offsets = torch.arange(rollout_h)

    rng = np.random.default_rng(seed)
    t0 = time.time()
    history = []
    global_step = 0

    for ep in range(1, epochs + 1):
        model.train()
        ep_pred_loss = 0.0
        ep_reg_loss = 0.0

        for _ in range(steps_per_epoch):
            global_step += 1
            ep_idx = torch.from_numpy(rng.integers(0, n_eps, size=batch_size))
            t_idx = torch.from_numpy(rng.integers(0, max_start + 1, size=batch_size))

            o_seq = obs_tr_t[ep_idx[:, None], t_idx[:, None] + h_offsets[None, :]].to(device, non_blocking=True)
            a_seq = act_tr_t[ep_idx[:, None], t_idx[:, None] + a_offsets[None, :]].to(device, non_blocking=True)

            B, H1 = o_seq.shape[:2]
            flat_o = o_seq.reshape(B * H1, *o_seq.shape[2:])
            z_online = model.encoder(flat_o).reshape(B, H1, latent_dim)

            if is_ema:
                with torch.no_grad():
                    z_target = model.target_encoder(flat_o).reshape(B, H1, latent_dim)
            else:
                z_target = z_online

            z_pred = model.rollout(z_online[:, 0], a_seq)
            pred_loss = F.mse_loss(z_pred, z_target[:, 1:])

            Z_batch = z_online.reshape(B * H1, latent_dim)
            if method in ("naive", "ema", "ema_tuned"):
                reg_loss = torch.tensor(0.0, device=device)
            elif method == "vicreg":
                reg_loss, _ = vicreg_loss(Z_batch, var_weight=vicreg_var, cov_weight=vicreg_cov)
            elif method == "scalar":
                reg_loss, _ = scalar_barrier_loss(Z_batch, lam=lam, mu=mu)
            elif method in ("spectral", "sdb"):
                reg_loss, _ = spectral_barrier_loss(Z_batch, lam=lam, mu=mu)
            elif method == "csb":
                reg_loss, _ = capped_spectral_barrier_loss(Z_batch, lam=lam, tau=tau, mu=mu)
            else:
                raise ValueError(f"Unknown method: {method}")

            loss = pred_weight * pred_loss + reg_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()

            if is_ema:
                if method == "ema_tuned":
                    # Cosine momentum schedule 0.99 -> 0.999
                    progress = global_step / max(1, total_steps)
                    m = 0.999 - 0.009 * 0.5 * (1.0 + math.cos(math.pi * progress))
                    model.update_ema(momentum=m)
                else:
                    model.update_ema(momentum=0.99)

            ep_pred_loss += float(pred_loss.detach().item())
            ep_reg_loss += float(reg_loss.detach().item())

        if ep in {1, 10, 20, epochs}:
            model.eval()
            with torch.no_grad():
                flat_te = obs_te_t[:, ::2].reshape(-1, *obs_te_t.shape[2:]).to(device)
                Z_te = model.encoder(flat_te)
                rep = representation_metrics(Z_te)
            history.append({
                "epoch": ep,
                "pred_loss": ep_pred_loss / steps_per_epoch,
                "reg_loss": ep_reg_loss / steps_per_epoch,
                **rep,
            })

    train_secs = time.time() - t0

    # Final evaluation
    model.eval()
    with torch.no_grad():
        o_tr_sub = obs_tr_t[:100, ::2].reshape(-1, *obs_tr_t.shape[2:])
        s_tr_sub = st_tr[:100, ::2].reshape(-1, env.state_dim)
        Z_tr_np = np.concatenate(
            [model.encoder(o_tr_sub[i : i + 128].to(device)).cpu().numpy() for i in range(0, len(o_tr_sub), 128)],
            axis=0,
        )
        o_te_sub = obs_te_t[:, ::2].reshape(-1, *obs_te_t.shape[2:])
        s_te_sub = st_te[:, ::2].reshape(-1, env.state_dim)
        Z_te_np = np.concatenate(
            [model.encoder(o_te_sub[i : i + 128].to(device)).cpu().numpy() for i in range(0, len(o_te_sub), 128)],
            axis=0,
        )

    rep_final = representation_metrics(torch.from_numpy(Z_te_np))
    r2 = linear_probe_r2(Z_tr_np, s_tr_sub, Z_te_np, s_te_sub)
    roll = evaluate_rollout_error(model, obs_te_t, act_te_t, horizon=8, device=device)

    kappa_batch = obs_te_t[:32, :4].reshape(-1, *obs_te_t.shape[2:]).to(device)
    kappa = measure_gradient_transfer_kappa(model.encoder, kappa_batch, lam=lam)

    mpc_res = {}
    if eval_mpc:
        if env_name in ("tworoom", "distractor"):
            mpc_res = evaluate_mpc_tworoom(model, env, device, n_tasks=20, max_steps=24, horizon=12, seed=100 + seed)
        elif env_name == "pendulum":
            mpc_res = evaluate_mpc_pendulum(model, env, device, n_tasks=20, max_steps=40, horizon=22, seed=100 + seed)
        elif env_name == "reacher":
            mpc_res = evaluate_mpc_reacher(model, env, device, n_tasks=20, max_steps=25, horizon=12, seed=100 + seed)

    return {
        "env": env_name,
        "method": method,
        "seed": seed,
        "pred_weight": pred_weight,
        "lam": lam,
        "mu": mu,
        "tau": tau,
        "train_secs": round(train_secs, 2),
        "probe_r2": r2,
        "kappa": kappa,
        **rep_final,
        **roll,
        **mpc_res,
        "history": history,
    }
