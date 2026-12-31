"""Quick 3-seed Modal verification of tau ~ 1/d scaling at d=128 on MuJoCo Reacher-v5."""

from __future__ import annotations
import json, sys, os
import modal

app = modal.App("jepa-csb-d128-fix")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglfw3", "libglew2.2", "libosmesa6", "libegl1")
    .pip_install("torch", "numpy", "scipy", "gymnasium[mujoco]", "pillow")
    .add_local_dir(
        "./",
        remote_path="/root/src",
    )
)


@app.function(image=image, gpu="L4", timeout=300, max_containers=6)
def run_d128(cfg: dict) -> dict:
    sys.path.insert(0, "/root/src")
    import numpy as np, torch, torch.nn.functional as F
    from envs import MuJoCoReacher
    from jepa import JEPAWorldModel, capped_spectral_barrier_loss, evaluate_rollout_error, linear_probe_r2, representation_metrics
    from train_eval import evaluate_mpc_reacher

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = torch.device("cuda")
    d, tau, lam, mu = cfg["latent_dim"], cfg["tau"], cfg["lam"], cfg["mu"]

    env = MuJoCoReacher()
    obs_tr, act_tr, st_tr = env.generate_dataset(350, 16, seed=1000 + cfg["seed"])
    obs_te, act_te, st_te = env.generate_dataset(60, 16, seed=2000 + cfg["seed"])
    obs_tr_t, act_tr_t = torch.from_numpy(obs_tr), torch.from_numpy(act_tr)
    obs_te_t, act_te_t = torch.from_numpy(obs_te), torch.from_numpy(act_te)

    model = JEPAWorldModel(False, 0, 8, 2, latent_dim=d, hidden_dim=256).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(1000 + cfg["seed"])
    h_off, a_off = torch.arange(5), torch.arange(4)

    for _ in range(45):
        model.train()
        for _ in range(40):
            ep_idx = torch.from_numpy(rng.integers(0, 350, size=160))
            t_idx = torch.from_numpy(rng.integers(0, 13, size=160))
            o_seq = obs_tr_t[ep_idx[:, None], t_idx[:, None] + h_off[None, :]].to(device)
            a_seq = act_tr_t[ep_idx[:, None], t_idx[:, None] + a_off[None, :]].to(device)
            B, H1 = o_seq.shape[:2]
            z = model.encoder(o_seq.reshape(B * H1, 8)).reshape(B, H1, d)
            pred_loss = F.mse_loss(model.rollout(z[:, 0], a_seq), z[:, 1:])
            reg_loss, _ = capped_spectral_barrier_loss(z.reshape(B * H1, d), lam=lam, tau=tau, mu=mu)
            opt.zero_grad(set_to_none=True)
            (pred_loss + reg_loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()

    model.eval()
    with torch.no_grad():
        Z_tr = model.encoder(obs_tr_t[:100, ::2].reshape(-1, 8).to(device)).cpu().numpy()
        Z_te = model.encoder(obs_te_t[:, ::2].reshape(-1, 8).to(device)).cpu().numpy()
    rep = representation_metrics(torch.from_numpy(Z_te))
    r2 = linear_probe_r2(Z_tr, st_tr[:100, ::2].reshape(-1, 4), Z_te, st_te[:, ::2].reshape(-1, 4))
    roll = evaluate_rollout_error(model, obs_te_t, act_te_t, horizon=8, device=device)
    mpc = evaluate_mpc_reacher(model, env, device, n_tasks=20, max_steps=25, horizon=12, seed=100 + cfg["seed"])
    out = {**cfg, "probe_r2": r2, **rep, **roll, **mpc}
    print(f"[d={d} tau={tau} s={cfg['seed']}] smin={rep['sigma_min']:.4f} erank={rep['erank']:.1f} R2={r2:.3f} nmse4={roll['nmse_h4']:.3f} mpc={100*mpc['mpc_success_rate']:.1f}%", flush=True)
    return out


@app.local_entrypoint()
def main():
    jobs = []
    # Test tau ~ 1/d scaling: tau=0.00125 (0.01 * 16/128) and tau=0.002 at d=128
    for tau in [0.00125, 0.002]:
        for s in range(3):
            jobs.append(dict(tag="d128_tau_scaled", env="reacher_state", method="csb_scaled", seed=s, latent_dim=128, tau=tau, lam=0.05, mu=0.005))
    res = list(run_d128.map(jobs))
    out_p = "./"
    with open(out_p, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved {len(res)} runs to {out_p}")
