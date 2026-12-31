"""Fair tuning sweep for SIGReg (LeJEPA) at strong weights lam in {1, 5, 20, 50} + stress test."""
from __future__ import annotations
import json, os, sys
import modal

app = modal.App("jepa-sigreg-tuned")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglfw3", "libglew2.2", "libosmesa6", "libegl1")
    .pip_install("torch", "numpy", "scipy", "gymnasium[mujoco]", "pillow")
    .add_local_dir("./", remote_path="/root/src")
)

@app.function(image=image, gpu="L4", timeout=300, max_containers=10)
def run_one(cfg: dict) -> dict:
    sys.path.insert(0, "/root/src")
    import numpy as np, torch, torch.nn.functional as F
    from envs import MuJoCoReacher, TwoRoomMaze
    from jepa import JEPAWorldModel, evaluate_rollout_error, linear_probe_r2, representation_metrics, sigreg_loss
    from train_eval import evaluate_mpc_reacher, evaluate_mpc_tworoom

    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    device = torch.device("cuda")
    env_name, lam, pw, d = cfg["env"], cfg["lam"], cfg.get("pred_weight", 1.0), 16
    env = TwoRoomMaze(distractors=(env_name == "distractor")) if env_name in ("tworoom", "distractor") else MuJoCoReacher()
    obs_tr, act_tr, st_tr = env.generate_dataset(300, 16, seed=1000 + cfg["seed"])
    obs_te, act_te, st_te = env.generate_dataset(60, 16, seed=2000 + cfg["seed"])
    obs_tr_t, act_tr_t = torch.from_numpy(obs_tr), torch.from_numpy(act_tr)
    obs_te_t, act_te_t = torch.from_numpy(obs_te), torch.from_numpy(act_te)

    model = JEPAWorldModel(env.is_pixel, env.obs_channels, env.obs_dim, env.action_dim, latent_dim=d, hidden_dim=256).to(device)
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
            reg_loss, _ = sigreg_loss(z.reshape(B * H1, d), lam=lam)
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
    mpc = evaluate_mpc_tworoom(model, env, device, 20, 24, 12, 100 + cfg["seed"]) if env.is_pixel else evaluate_mpc_reacher(model, env, device, 20, 25, 12, 100 + cfg["seed"])
    out = {**cfg, "method": "sigreg", "probe_r2": r2, **rep, **roll, **mpc}
    print(f"[{cfg['tag']:10s} | {env_name:10s} | lam={lam:4.1f} | pw={pw:5.1f} | s={cfg['seed']}] smin={rep['sigma_min']:.4f} erank={rep['erank']:4.1f} R2={r2:.3f} nmse4={roll['nmse_h4']:.3f} mpc={100*mpc['mpc_success_rate']:5.1f}%", flush=True)
    return out

@app.local_entrypoint()
def main():
    jobs = []
    # Sweep lam in {1.0, 5.0, 20.0} on tworoom, distractor, reacher (3 seeds each)
    for env_k in ["tworoom", "distractor", "reacher"]:
        for lam in [1.0, 5.0, 20.0]:
            for s in range(3):
                jobs.append(dict(tag="sig_tune", env=env_k, lam=lam, pred_weight=1.0, seed=s))
    # Stress test at best lam=5.0 across pw in {1, 10, 50, 200}
    for pw in [10.0, 50.0, 200.0]:
        for s in range(3):
            jobs.append(dict(tag="sig_stress", env="tworoom", lam=5.0, pred_weight=pw, seed=s))
    res = list(run_one.map(jobs))
    out_p = "./"
    with open(out_p, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved {len(res)} tuned SIGReg runs to {out_p}")
