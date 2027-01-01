"""Exact LeWorldModel-style SIGReg check (1,024 projections + BatchNorm1d on encoder output z
shared by BOTH predictor and SIGReg) on TwoRoomMaze at pw=1 and pw=200 (6 L4 runs, ~35s, ~$0.02)."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import modal

app = modal.App("icwm1-sigreg-lewm")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglfw3", "libglew2.2", "libosmesa6", "libegl1")
    .pip_install("torch", "numpy", "scipy", "gymnasium[mujoco]", "pillow")
    .add_local_dir(str(Path(__file__).resolve().parent.parent / "src"), remote_path="/root/src")
)

@app.function(image=image, gpu="L4", timeout=300, max_containers=6)
def run_one(cfg: dict) -> dict:
    sys.path.insert(0, "/root/src")
    import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
    from envs import TwoRoomMaze
    from jepa import JEPAWorldModel, evaluate_rollout_error, linear_probe_r2, representation_metrics, sigreg_loss
    from train_eval import evaluate_mpc_tworoom

    t0 = time.perf_counter()
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    device = torch.device("cuda")
    d, pw, lam = 16, cfg["pw"], cfg["lam"]
    env = TwoRoomMaze(distractors=False)
    obs_tr, act_tr, st_tr = env.generate_dataset(300, 16, seed=1000 + cfg["seed"])
    obs_te, act_te, st_te = env.generate_dataset(60, 16, seed=2000 + cfg["seed"])
    obs_tr_t, act_tr_t = torch.from_numpy(obs_tr), torch.from_numpy(act_tr)
    obs_te_t, act_te_t = torch.from_numpy(obs_te), torch.from_numpy(act_te)

    model = JEPAWorldModel(True, env.obs_channels, env.obs_dim, env.action_dim, latent_dim=d, hidden_dim=256).to(device)
    # Attach BatchNorm1d INSIDE encoder output (LeWorldModel setup: both predictor and SIGReg see BN(z))
    orig_enc = model.encoder
    model.encoder = nn.Sequential(orig_enc, nn.BatchNorm1d(d, affine=False)).to(device)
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
            reg_loss, _ = sigreg_loss(z.reshape(B * H1, d), lam=lam, n_slices=1024)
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
    out = {**cfg, "probe_r2": r2, **rep, **roll, **mpc, "elapsed_s": round(time.perf_counter() - t0, 1)}
    print(f"[lewm_sig1024 pw={pw:5.1f} s={cfg['seed']}] smin={rep['sigma_min']:.4f} er={rep['erank']:4.1f} R2={r2:.3f} nmse4={roll['nmse_h4']:.3f} mpc={100*mpc['mpc_success_rate']:5.1f}%", flush=True)
    return out

@app.local_entrypoint()
def main():
    jobs = [dict(lam=5.0, pw=pw, seed=s) for pw in [1.0, 200.0] for s in range(3)]
    res = list(run_one.map(jobs))
    out_p = Path(__file__).resolve().parent.parent / "results" / "icwm1_sigreg_lewm.json"
    with open(out_p, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved {len(res)} LeWM-style SIGReg runs to {out_p}")
