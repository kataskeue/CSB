"""Verify MuJoCo 3D RGB rendering (MUJOCO_GL=osmesa) on Modal and save 256x256 sample frames."""

from __future__ import annotations
import os
import modal

app = modal.App("mujoco-render-check")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglfw3", "libglew2.2", "libosmesa6", "libegl1")
    .pip_install("torch", "numpy", "scipy", "gymnasium[mujoco]", "pillow")
)


@app.function(image=image, gpu="L4", timeout=120)
def render_samples() -> dict:
    os.environ["MUJOCO_GL"] = "osmesa"
    import io
    import gymnasium as gym
    import numpy as np
    from PIL import Image

    out = {}
    for env_id in ["Reacher-v5", "InvertedPendulum-v5", "Hopper-v5", "HalfCheetah-v5"]:
        env = gym.make(env_id, render_mode="rgb_array", width=256, height=256)
        obs, _ = env.reset(seed=42)
        for _ in range(5):
            obs, _, _, _, _ = env.step(env.action_space.sample())
        frame = env.render()
        env.close()
        buf = io.BytesIO()
        Image.fromarray(frame).save(buf, format="PNG")
        out[env_id] = {"shape": list(frame.shape), "obs_dim": int(obs.shape[0]), "act_dim": int(env.action_space.shape[0]), "png": buf.getvalue()}
    return out


@app.local_entrypoint()
def main():
    res = render_samples.remote()
    out_dir = "./"
    os.makedirs(out_dir, exist_ok=True)
    for k, v in res.items():
        p = os.path.join(out_dir, f"{k}.png")
        with open(p, "wb") as f:
            f.write(v["png"])
        print(f"{k}: frame={v['shape']} obs_dim={v['obs_dim']} act_dim={v['act_dim']} -> {p}")
