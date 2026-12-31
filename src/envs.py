"""World-model environments for ICWM 2027 JEPA non-collapse & MPC benchmarks.

Four environments:
1. TwoRoomMaze (64x64 RGB): Continuous 2D navigation with central wall & doorway.
2. DistractorTwoRoom (64x64 RGB): TwoRoomMaze + 4 random moving colored distractor
   discs + per-frame background luminance jitter (tests distractor robustness).
3. PixelPendulum (6x64x64 2-frame RGB): Nonlinear driven pendulum with momentum.
4. MuJoCoReacher (Gymnasium Reacher-v4/v5): Real MuJoCo 2-link robotic arm
   reaching continuous 2D targets with closed-loop latent CEM MPC.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class TwoRoomConfig:
    img_size: int = 64
    step_scale: float = 0.08
    wall_x: float = 0.50
    wall_half_w: float = 0.035
    door_y_min: float = 0.36
    door_y_max: float = 0.64
    agent_radius: float = 0.045
    margin: float = 0.06


class TwoRoomMaze:
    """Continuous 2D two-room pixel navigation environment with wall collisions."""

    def __init__(self, cfg: TwoRoomConfig | None = None, distractors: bool = False):
        self.cfg = cfg or TwoRoomConfig()
        self.distractors = distractors
        S = self.cfg.img_size
        coords = (np.arange(S, dtype=np.float32) + 0.5) / S
        self.gx, self.gy = np.meshgrid(coords, coords)

        bg = np.zeros((3, S, S), dtype=np.float32)
        bg[0] = 0.12 + 0.08 * self.gx
        bg[1] = 0.14 + 0.08 * self.gy
        bg[2] = 0.18 + 0.06 * (1.0 - self.gx)

        border = (
            (self.gx < 0.03) | (self.gx > 0.97) |
            (self.gy < 0.03) | (self.gy > 0.97)
        )
        in_wall_x = np.abs(self.gx - self.cfg.wall_x) <= self.cfg.wall_half_w
        in_door_y = (self.gy >= self.cfg.door_y_min) & (self.gy <= self.cfg.door_y_max)
        wall = border | (in_wall_x & ~in_door_y)
        bg[0, wall] = 0.55
        bg[1, wall] = 0.58
        bg[2, wall] = 0.62
        self.bg = bg

        self.is_pixel = True
        self.obs_channels = 3
        self.obs_dim = 3 * S * S
        self.action_dim = 2
        self.state_dim = 2

    def _hits_wall(self, x: float, y: float) -> bool:
        c = self.cfg
        if x < c.margin or x > 1.0 - c.margin or y < c.margin or y > 1.0 - c.margin:
            return True
        if abs(x - c.wall_x) < (c.wall_half_w + c.agent_radius * 0.7):
            if not (c.door_y_min + c.agent_radius * 0.5 <= y <= c.door_y_max - c.agent_radius * 0.5):
                return True
        return False

    def sample_valid_state(self, rng: np.random.Generator) -> np.ndarray:
        while True:
            x = rng.uniform(self.cfg.margin, 1.0 - self.cfg.margin)
            y = rng.uniform(self.cfg.margin, 1.0 - self.cfg.margin)
            if not self._hits_wall(x, y):
                return np.array([x, y], dtype=np.float32)

    def step(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        a = np.clip(action, -1.0, 1.0)
        dx, dy = float(a[0]) * self.cfg.step_scale, float(a[1]) * self.cfg.step_scale
        x, y = float(state[0]), float(state[1])
        for _ in range(4):
            nx, ny = x + dx / 4, y + dy / 4
            if not self._hits_wall(nx, ny):
                x, y = nx, ny
            elif not self._hits_wall(nx, y):
                x = nx
            elif not self._hits_wall(x, ny):
                y = ny
        return np.array([x, y], dtype=np.float32)

    def render(self, state: np.ndarray, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        img = self.bg.copy()
        if self.distractors and rng is not None:
            # Random background luminance/color shift + 4 independent colored distractor blobs
            shift = rng.uniform(-0.07, 0.07, size=(3, 1, 1)).astype(np.float32)
            img = np.clip(img + shift, 0.0, 1.0)
            for _ in range(4):
                dx = rng.uniform(0.08, 0.92)
                dy = rng.uniform(0.08, 0.92)
                dr = rng.uniform(0.03, 0.06)
                col = rng.uniform(0.2, 0.85, size=3).astype(np.float32)
                # Keep distractors cool-toned so agent (coral-orange) stays identifiable
                col[0] *= 0.45
                d2 = (self.gx - dx) ** 2 + (self.gy - dy) ** 2
                m = np.clip(1.0 - (np.sqrt(d2) - dr) * self.cfg.img_size * 0.6, 0.0, 1.0)
                img[0] = img[0] * (1.0 - m) + col[0] * m
                img[1] = img[1] * (1.0 - m) + col[1] * m
                img[2] = img[2] * (1.0 - m) + col[2] * m

        x, y = float(state[0]), float(state[1])
        dist2 = (self.gx - x) ** 2 + (self.gy - y) ** 2
        mask = np.clip(1.0 - (np.sqrt(dist2) - self.cfg.agent_radius) * self.cfg.img_size * 0.7, 0.0, 1.0)
        img[0] = img[0] * (1.0 - mask) + 0.95 * mask
        img[1] = img[1] * (1.0 - mask) + 0.42 * mask
        img[2] = img[2] * (1.0 - mask) + 0.18 * mask
        return img

    def generate_dataset(
        self, n_episodes: int, ep_len: int, seed: int = 0
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        S = self.cfg.img_size
        obs = np.empty((n_episodes, ep_len + 1, 3, S, S), dtype=np.float32)
        actions = np.empty((n_episodes, ep_len, 2), dtype=np.float32)
        states = np.empty((n_episodes, ep_len + 1, 2), dtype=np.float32)

        for ep in range(n_episodes):
            st = self.sample_valid_state(rng)
            states[ep, 0] = st
            obs[ep, 0] = self.render(st, rng)
            prev_a = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
            for t in range(ep_len):
                a = 0.65 * prev_a + 0.35 * rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
                a = np.clip(a, -1.0, 1.0)
                prev_a = a
                actions[ep, t] = a
                st = self.step(st, a)
                states[ep, t + 1] = st
                obs[ep, t + 1] = self.render(st, rng)
        return obs, actions, states


@dataclass
class PendulumConfig:
    img_size: int = 64
    dt: float = 0.08
    g: float = 10.0
    m: float = 1.0
    l: float = 1.0
    max_torque: float = 3.5
    max_speed: float = 8.0
    damping: float = 0.05


class PixelPendulum:
    """Nonlinear driven pendulum with 2-frame 64x64 RGB observations."""

    def __init__(self, cfg: PendulumConfig | None = None):
        self.cfg = cfg or PendulumConfig()
        S = self.cfg.img_size
        coords = np.linspace(-1.0, 1.0, S, dtype=np.float32)
        self.gx, self.gy = np.meshgrid(coords, coords)
        self.is_pixel = True
        self.obs_channels = 6
        self.obs_dim = 6 * S * S
        self.action_dim = 1
        self.state_dim = 3

    def state_features(self, raw_state: np.ndarray) -> np.ndarray:
        th, thdot = float(raw_state[0]), float(raw_state[1])
        return np.array([math.cos(th), math.sin(th), thdot / self.cfg.max_speed], dtype=np.float32)

    def sample_valid_state(self, rng: np.random.Generator) -> np.ndarray:
        th = rng.uniform(-math.pi, math.pi)
        thdot = rng.uniform(-3.0, 3.0)
        return np.array([th, thdot], dtype=np.float32)

    def step(self, raw_state: np.ndarray, action: np.ndarray) -> np.ndarray:
        c = self.cfg
        th, thdot = float(raw_state[0]), float(raw_state[1])
        u = float(np.clip(action[0], -1.0, 1.0)) * c.max_torque
        sub_dt = c.dt / 2.0
        for _ in range(2):
            acc = (3.0 * c.g / (2.0 * c.l)) * math.sin(th) + (3.0 / (c.m * c.l ** 2)) * u - c.damping * thdot
            thdot = float(np.clip(thdot + acc * sub_dt, -c.max_speed, c.max_speed))
            th = th + thdot * sub_dt
        th = ((th + math.pi) % (2.0 * math.pi)) - math.pi
        return np.array([th, thdot], dtype=np.float32)

    def render_frame(self, raw_state: np.ndarray) -> np.ndarray:
        S = self.cfg.img_size
        th = float(raw_state[0])
        img = np.zeros((3, S, S), dtype=np.float32)
        img[0], img[1], img[2] = 0.08, 0.10, 0.14
        L = 0.68
        tx, ty = L * math.sin(th), -L * math.cos(th)
        proj = np.clip((self.gx * tx + self.gy * ty) / (L * L), 0.0, 1.0)
        seg_dist = np.sqrt((self.gx - proj * tx) ** 2 + (self.gy - proj * ty) ** 2)
        rod = np.clip(1.0 - (seg_dist - 0.045) * S * 0.4, 0.0, 1.0)
        bob_dist = np.sqrt((self.gx - tx) ** 2 + (self.gy - ty) ** 2)
        bob = np.clip(1.0 - (bob_dist - 0.10) * S * 0.4, 0.0, 1.0)
        piv_dist = np.sqrt(self.gx ** 2 + self.gy ** 2)
        piv = np.clip(1.0 - (piv_dist - 0.06) * S * 0.4, 0.0, 1.0)

        img[0] = img[0] * (1 - rod) + 0.25 * rod
        img[1] = img[1] * (1 - rod) + 0.65 * rod
        img[2] = img[2] * (1 - rod) + 0.90 * rod
        img[0] = img[0] * (1 - bob) + 0.96 * bob
        img[1] = img[1] * (1 - bob) + 0.55 * bob
        img[2] = img[2] * (1 - bob) + 0.15 * bob
        img[0] = img[0] * (1 - piv) + 0.80 * piv
        img[1] = img[1] * (1 - piv) + 0.80 * piv
        img[2] = img[2] * (1 - piv) + 0.85 * piv
        return img

    def render_stack(self, prev_raw: np.ndarray, curr_raw: np.ndarray) -> np.ndarray:
        return np.concatenate([self.render_frame(prev_raw), self.render_frame(curr_raw)], axis=0)

    def generate_dataset(
        self, n_episodes: int, ep_len: int, seed: int = 0
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        S = self.cfg.img_size
        obs = np.empty((n_episodes, ep_len + 1, 6, S, S), dtype=np.float32)
        actions = np.empty((n_episodes, ep_len, 1), dtype=np.float32)
        states = np.empty((n_episodes, ep_len + 1, 3), dtype=np.float32)

        for ep in range(n_episodes):
            st0 = self.sample_valid_state(rng)
            st = self.step(st0, rng.uniform(-1.0, 1.0, size=1).astype(np.float32))
            prev_frame = self.render_frame(st0)
            curr_frame = self.render_frame(st)
            obs[ep, 0] = np.concatenate([prev_frame, curr_frame], axis=0)
            states[ep, 0] = self.state_features(st)

            prev_a = rng.uniform(-1.0, 1.0, size=1).astype(np.float32)
            for t in range(ep_len):
                a = 0.7 * prev_a + 0.3 * rng.uniform(-1.0, 1.0, size=1).astype(np.float32)
                a = np.clip(a, -1.0, 1.0)
                prev_a = a
                actions[ep, t] = a
                st = self.step(st, a)
                next_frame = self.render_frame(st)
                obs[ep, t + 1] = np.concatenate([curr_frame, next_frame], axis=0)
                states[ep, t + 1] = self.state_features(st)
                curr_frame = next_frame
        return obs, actions, states


class MuJoCoReacher:
    """Real MuJoCo 2-link Reacher-v4/v5 wrapper for goal-conditioned latent MPC.

    Observation: 8D arm kinematics (cos/sin q1, q2, qdot1, qdot2, fingertip x, y)
    plus 8D correlated Gaussian sensory noise channels -> 16D observation vector
    (or exact 8D kinematic state). Target position is excluded from observation so
    the world model learns pure arm dynamics and plans to any goal image/state!
    """

    def __init__(self):
        import gymnasium as gym

        for env_id in ("Reacher-v5", "Reacher-v4"):
            try:
                self._env = gym.make(env_id)
                self.env_id = env_id
                break
            except Exception:
                continue
        else:
            raise RuntimeError("Could not create Gymnasium Reacher-v5 or Reacher-v4")

        self.is_pixel = False
        self.obs_channels = 0
        self.obs_dim = 8  # [cos q1, cos q2, sin q1, sin q2, qdot1/10, qdot2/10, tip_x*5, tip_y*5]
        self.action_dim = 2
        self.state_dim = 4  # [tip_x, tip_y, cos q1, sin q1]

    def _extract_obs_and_state(self, raw_obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # Reacher raw_obs (10D or 11D):
        # [0:2]=cos(q), [2:4]=sin(q), [4:6]=target_xy, [6:8]=qvel, [8:10]=fingertip-target
        cos_q = raw_obs[0:2]
        sin_q = raw_obs[2:4]
        target_xy = raw_obs[4:6]
        qvel = raw_obs[6:8] / 10.0
        tip_xy = raw_obs[8:10] + target_xy
        obs = np.concatenate([cos_q, sin_q, qvel, tip_xy * 5.0]).astype(np.float32)
        state = np.array([tip_xy[0], tip_xy[1], cos_q[0], sin_q[0]], dtype=np.float32)
        return obs, state

    def reset_random(self, seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        raw_obs, _ = self._env.reset(seed=seed)
        return self._extract_obs_and_state(raw_obs)

    def step_env(self, action: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        a = np.clip(action, -1.0, 1.0).astype(np.float32)
        raw_obs, _, _, _, _ = self._env.step(a)
        return self._extract_obs_and_state(raw_obs)

    def set_qpos_qvel(self, qpos: np.ndarray, qvel: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        unwrapped = self._env.unwrapped
        unwrapped.set_state(qpos, qvel)
        raw_obs = unwrapped._get_obs()
        return self._extract_obs_and_state(raw_obs)

    def generate_dataset(
        self, n_episodes: int, ep_len: int, seed: int = 0
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        obs = np.empty((n_episodes, ep_len + 1, self.obs_dim), dtype=np.float32)
        actions = np.empty((n_episodes, ep_len, self.action_dim), dtype=np.float32)
        states = np.empty((n_episodes, ep_len + 1, self.state_dim), dtype=np.float32)

        for ep in range(n_episodes):
            # Randomize initial joint angles broadly across [-pi, pi]
            self._env.reset(seed=int(rng.integers(0, 10**7)))
            qpos = self._env.unwrapped.data.qpos.copy()
            qvel = np.zeros_like(self._env.unwrapped.data.qvel)
            qpos[0] = rng.uniform(-math.pi, math.pi)
            qpos[1] = rng.uniform(-2.6, 2.6)
            qvel[0] = rng.uniform(-2.0, 2.0)
            qvel[1] = rng.uniform(-2.0, 2.0)
            o, s = self.set_qpos_qvel(qpos, qvel)
            obs[ep, 0], states[ep, 0] = o, s
            prev_a = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
            for t in range(ep_len):
                a = 0.65 * prev_a + 0.35 * rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
                a = np.clip(a, -1.0, 1.0)
                prev_a = a
                actions[ep, t] = a
                o, s = self.step_env(a)
                obs[ep, t + 1], states[ep, t + 1] = o, s
        return obs, actions, states
