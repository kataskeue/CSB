"""Joint-Embedding Predictive World Models (JEPA) & Spectral Anti-Collapse Barriers.

Supports both pixel (ConvNet) and state (MLP) encoders, and six JEPA training objectives:
  1. naive:      pure multi-step latent prediction loss
  2. ema_tuned:  fair EMA + stop-gradient with cosine momentum (0.99 -> 0.999) + predictor bottleneck
  3. scalar:     scalar trace dispersion barrier -lam * log(tr(Sigma)/d) + (mu/2nd)||Z||_F^2
  4. vicreg:     variance hinge + covariance penalty (Bardes et al., 2022)
  5. sdb:        isotropic spectral dispersion barrier (CorInfoMax-style) - (lam/d) log det(Sigma) + (mu/2nd)||Z||_F^2
  6. csb:        Capped Spectral Barrier (Ours): C1-smooth barrier phi_tau(sigma_k) active ONLY below tau
                 + mild confinement, certifying sigma_min > 0 with ZERO over-whitening above tau.
"""

from __future__ import annotations

import copy
import math
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PixelEncoder(nn.Module):
    """Lightweight 4-stage strided ConvNet mapping (B, C, 64, 64) -> (B, d)."""

    def __init__(self, in_channels: int, latent_dim: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(128, 128, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.SiLU(),
            nn.Linear(256, latent_dim),
        )
        self.latent_dim = latent_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class StateEncoder(nn.Module):
    """3-layer MLP encoder mapping (B, obs_dim) -> (B, d) for MuJoCo benchmarks."""

    def __init__(self, obs_dim: int, latent_dim: int = 16, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.latent_dim = latent_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LatentPredictor(nn.Module):
    """Action-conditioned residual latent transition model: z_{t+1} = z_t + f(z_t, a_t)."""

    def __init__(self, latent_dim: int, action_dim: int, hidden_dim: int = 256, bottleneck: bool = False):
        super().__init__()
        mid = hidden_dim // 4 if bottleneck else hidden_dim
        self.net = nn.Sequential(
            nn.Linear(latent_dim + action_dim, mid),
            nn.LayerNorm(mid),
            nn.SiLU(),
            nn.Linear(mid, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return z + self.net(torch.cat([z, a], dim=-1))


class JEPAWorldModel(nn.Module):
    def __init__(
        self,
        is_pixel: bool,
        in_channels: int,
        obs_dim: int,
        action_dim: int,
        latent_dim: int = 16,
        hidden_dim: int = 256,
        use_ema: bool = False,
        bottleneck_predictor: bool = False,
    ):
        super().__init__()
        if is_pixel:
            self.encoder = PixelEncoder(in_channels, latent_dim)
        else:
            self.encoder = StateEncoder(obs_dim, latent_dim, hidden_dim)
        self.predictor = LatentPredictor(latent_dim, action_dim, hidden_dim, bottleneck=bottleneck_predictor)
        self.use_ema = use_ema
        if use_ema:
            self.target_encoder = copy.deepcopy(self.encoder)
            for p in self.target_encoder.parameters():
                p.requires_grad_(False)
        else:
            self.target_encoder = None

    @torch.no_grad()
    def update_ema(self, momentum: float = 0.99):
        if self.target_encoder is None:
            return
        for p_on, p_tg in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            p_tg.data.mul_(momentum).add_(p_on.data, alpha=1.0 - momentum)

    def rollout(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        zs = []
        z = z0
        for t in range(actions.shape[1]):
            z = self.predictor(z, actions[:, t])
            zs.append(z)
        return torch.stack(zs, dim=1)


def compute_covariance(Z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    n = Z.shape[0]
    Zc = Z - Z.mean(dim=0, keepdim=True)
    Sigma = (Zc.T @ Zc) / n
    return Zc, Sigma


class _LogDetCov(torch.autograd.Function):
    """Exact log det(Sigma(Z) + jitter*I) with analytic float64 gradient (Lemma 1)."""

    @staticmethod
    def forward(ctx, Z: torch.Tensor, jitter: float):
        n, d = Z.shape
        orig_device, orig_dtype = Z.device, Z.dtype
        Z64 = Z.detach().double() if orig_device.type == "cuda" else Z.detach().cpu().double()
        Zc64 = Z64 - Z64.mean(dim=0, keepdim=True)
        eye = torch.eye(d, device=Z64.device, dtype=torch.float64)
        S64 = (Zc64.T @ Zc64) / n + jitter * eye
        L = torch.linalg.cholesky(S64)
        logdet = 2.0 * torch.log(torch.diagonal(L)).sum()
        grad_Z64 = (2.0 / n) * torch.cholesky_solve(Zc64.T, L).T
        grad_Z = grad_Z64.float().to(orig_device) if orig_dtype == torch.float32 else grad_Z64.to(orig_device, dtype=orig_dtype)
        ctx.save_for_backward(grad_Z)
        return logdet.float().to(orig_device) if orig_dtype == torch.float32 else logdet.to(orig_device, dtype=orig_dtype)

    @staticmethod
    def backward(ctx, grad_output):
        (grad_Z,) = ctx.saved_tensors
        return grad_output * grad_Z, None


class _CappedSpectralBarrier(torch.autograd.Function):
    """Exact C1-smooth Capped Spectral Barrier: (1/d) sum_k phi_tau(sigma_k),
    where phi_tau(s) = (-log(s/tau) + s/tau - 1) for s < tau, else 0.

    Analytic gradient: (2 / (n * d)) * Zc @ U @ diag(phi_tau'(sigma)) @ U^T.
    Zero gradient on any eigenvalue >= tau (eliminates over-whitening!).
    """

    @staticmethod
    def forward(ctx, Z: torch.Tensor, tau: float, jitter: float):
        n, d = Z.shape
        orig_device, orig_dtype = Z.device, Z.dtype
        Z64 = Z.detach().double() if orig_device.type == "cuda" else Z.detach().cpu().double()
        Zc64 = Z64 - Z64.mean(dim=0, keepdim=True)
        eye = torch.eye(d, device=Z64.device, dtype=torch.float64)
        S64 = (Zc64.T @ Zc64) / n + jitter * eye
        evals, evecs = torch.linalg.eigh(S64)
        evals = evals.clamp(min=jitter)
        mask = evals < tau
        phi = torch.where(mask, -torch.log(evals / tau) + evals / tau - 1.0, torch.zeros_like(evals))
        val = phi.mean()
        phi_p = torch.where(mask, (1.0 / tau) - (1.0 / evals), torch.zeros_like(evals))
        grad_Z64 = (2.0 / (n * d)) * (Zc64 @ (evecs * phi_p.unsqueeze(0)) @ evecs.T)
        grad_Z = grad_Z64.float().to(orig_device) if orig_dtype == torch.float32 else grad_Z64.to(orig_device, dtype=orig_dtype)
        ctx.save_for_backward(grad_Z)
        return val.float().to(orig_device) if orig_dtype == torch.float32 else val.to(orig_device, dtype=orig_dtype)

    @staticmethod
    def backward(ctx, grad_output):
        (grad_Z,) = ctx.saved_tensors
        return grad_output * grad_Z, None, None


def logdet_cov(Z: torch.Tensor, jitter: float = 1e-10) -> torch.Tensor:
    return _LogDetCov.apply(Z, jitter)


def capped_spectral_barrier_loss(
    Z: torch.Tensor,
    lam: float = 0.05,
    tau: float = 0.05,
    mu: float = 0.01,
    jitter: float = 1e-10,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Capped Spectral Barrier (Ours): (mu / 2nd)||Z||_F^2 + lam * (1/d) sum_k phi_tau(sigma_k)."""
    n, d = Z.shape
    confinement = (mu / (2.0 * n * d)) * (Z ** 2).sum()
    barrier = lam * _CappedSpectralBarrier.apply(Z, tau, jitter)
    loss = confinement + barrier
    return loss, {
        "confinement": float(confinement.detach().item()),
        "barrier": float(barrier.detach().item()),
    }


def spectral_barrier_loss(
    Z: torch.Tensor,
    lam: float = 0.01,
    mu: float = 0.02,
    jitter: float = 1e-10,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Isotropic Spectral Dispersion Barrier (CorInfoMax-style): (mu / 2nd)||Z||_F^2 - (lam/d) log det(Sigma)."""
    n, d = Z.shape
    confinement = (mu / (2.0 * n * d)) * (Z ** 2).sum()
    logdet = logdet_cov(Z, jitter)
    loss = confinement - (lam / d) * logdet
    return loss, {
        "confinement": float(confinement.detach().item()),
        "neg_logdet": float((-(lam / d) * logdet).detach().item()),
    }


def scalar_barrier_loss(
    Z: torch.Tensor,
    lam: float = 0.01,
    mu: float = 0.02,
    jitter: float = 1e-8,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Per-dimension Scalar Dispersion Barrier: (mu / 2nd)||Z||_F^2 - lam * log(tr(Sigma)/d + jitter)."""
    n, d = Z.shape
    confinement = (mu / (2.0 * n * d)) * (Z ** 2).sum()
    Zc, _ = compute_covariance(Z)
    delta = (Zc ** 2).sum() / n
    loss = confinement - lam * torch.log(delta / d + jitter)
    return loss, {"confinement": float(confinement.detach().item()), "delta": float(delta.detach().item())}


def sigreg_loss(
    Z: torch.Tensor,
    lam: float = 0.05,
    n_slices: int = 64,
    n_knots: int = 17,
    t_max: float = 3.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Sketched Isotropic Gaussian Regularization (SIGReg / LeJEPA, Balestriero & LeCun 2025).

    Projects Z (n, d) onto n_slices random unit directions u_m ~ S^{d-1} and computes the
    differentiable Epps-Pulley characteristic-function distance to N(0, 1):
      EP(x) = integral_{-t_max}^{t_max} |phi_hat(t) - exp(-t^2 / 2)|^2 * exp(-t^2 / 2) dt.
    """
    n, d = Z.shape
    device, dtype = Z.device, Z.dtype
    # Random unit projection directions (d, M)
    dirs = torch.randn(d, n_slices, device=device, dtype=dtype)
    dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp(min=1e-8)
    proj = Z @ dirs  # (n, M)

    t = torch.linspace(-t_max, t_max, n_knots, device=device, dtype=dtype)  # (K,)
    dt = (2.0 * t_max) / (n_knots - 1)
    # Empirical characteristic function: E[cos(t * proj)] + i E[sin(t * proj)]
    angles = proj.unsqueeze(-1) * t.view(1, 1, -1)  # (n, M, K)
    cos_mean = torch.cos(angles).mean(dim=0)  # (M, K)
    sin_mean = torch.sin(angles).mean(dim=0)  # (M, K)
    phi_target = torch.exp(-0.5 * t ** 2).view(1, -1)  # (1, K)
    weight = phi_target  # Gaussian quadrature weight w(t) = exp(-t^2 / 2)
    diff_sq = (cos_mean - phi_target) ** 2 + sin_mean ** 2  # (M, K)
    ep = (diff_sq * weight).sum(dim=-1) * dt  # (M,)
    loss = lam * ep.mean()
    return loss, {"sigreg_ep": float(ep.mean().detach().item())}


def vicreg_loss(
    Z: torch.Tensor,
    var_weight: float = 1.0,
    cov_weight: float = 0.04,
    gamma: float = 1.0,
    eps: float = 1e-4,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    n, d = Z.shape
    _, Sigma = compute_covariance(Z)
    std = torch.sqrt(torch.diagonal(Sigma) + eps)
    var_loss = F.relu(gamma - std).mean()
    off_diag = Sigma - torch.diag(torch.diagonal(Sigma))
    cov_loss = (off_diag ** 2).sum() / d
    loss = var_weight * var_loss + cov_weight * cov_loss
    return loss, {"var_loss": float(var_loss.detach().item()), "cov_loss": float(cov_loss.detach().item())}


@torch.no_grad()
def representation_metrics(Z: torch.Tensor) -> Dict[str, float]:
    Z64 = Z.detach().cpu().double()
    n, d = Z64.shape
    if not torch.isfinite(Z64).all():
        return {"sigma_min": 0.0, "sigma_max": 0.0, "trace": 0.0, "erank": 0.0, "active_dims": 0, "cond_num": float("inf")}
    Zc = Z64 - Z64.mean(dim=0, keepdim=True)
    if Zc.abs().max().item() < 1e-12:
        return {"sigma_min": 0.0, "sigma_max": 0.0, "trace": 0.0, "erank": 0.0, "active_dims": 0, "cond_num": float("inf")}
    svals = torch.linalg.svdvals(Zc)
    eigs = (svals ** 2) / n
    if eigs.numel() < d:
        eigs = torch.cat([eigs, torch.zeros(d - eigs.numel(), dtype=torch.float64)])
    eigs = torch.sort(eigs.clamp(min=0.0)).values
    tr = eigs.sum().item()
    if tr > 1e-12:
        p = eigs / tr
        p_pos = p[p > 1e-15]
        erank = float(torch.exp(-(p_pos * torch.log(p_pos)).sum()).item())
    else:
        erank = 0.0
    active_dims = int((eigs > 1e-3 * max(tr / d, 1e-6)).sum().item())
    return {
        "sigma_min": float(eigs[0].item()),
        "sigma_max": float(eigs[-1].item()),
        "trace": float(tr),
        "erank": erank,
        "active_dims": active_dims,
        "cond_num": float((eigs[-1] / max(eigs[0].item(), 1e-12)).item()),
    }


def measure_gradient_transfer_kappa(
    encoder: nn.Module,
    obs_batch: torch.Tensor,
    lam: float = 0.01,
    jitter: float = 1e-10,
) -> float:
    encoder.zero_grad(set_to_none=True)
    Z = encoder(obs_batch)
    if not torch.isfinite(Z).all():
        return 0.0
    Z.retain_grad()
    n = Z.shape[0]
    try:
        B = -(lam / Z.shape[1]) * logdet_cov(Z, jitter)
        B.backward()
    except RuntimeError:
        return 0.0
    gZ = Z.grad.detach()
    rms_gZ = math.sqrt(((n * gZ) ** 2).sum().item() / n)
    g_theta_sq = sum((p.grad.detach() ** 2).sum().item() for p in encoder.parameters() if p.grad is not None)
    norm_g_theta = math.sqrt(g_theta_sq)
    encoder.zero_grad(set_to_none=True)
    if not math.isfinite(rms_gZ) or rms_gZ < 1e-12:
        return 0.0
    return float(norm_g_theta / rms_gZ)


def linear_probe_r2(Z_train: np.ndarray, S_train: np.ndarray, Z_test: np.ndarray, S_test: np.ndarray, ridge: float = 1e-3) -> float:
    N, d = Z_train.shape
    X_tr = np.concatenate([Z_train, np.ones((N, 1), dtype=np.float64)], axis=1)
    X_te = np.concatenate([Z_test, np.ones((Z_test.shape[0], 1), dtype=np.float64)], axis=1)
    Y_tr = S_train.astype(np.float64)
    Y_te = S_test.astype(np.float64)
    reg = ridge * np.eye(d + 1, dtype=np.float64)
    reg[-1, -1] = 0.0
    W = np.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ Y_tr)
    pred = X_te @ W
    ss_res = ((Y_te - pred) ** 2).sum()
    ss_tot = ((Y_te - Y_te.mean(axis=0, keepdims=True)) ** 2).sum()
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


@torch.no_grad()
def evaluate_rollout_error(
    model: JEPAWorldModel,
    obs: torch.Tensor,
    actions: torch.Tensor,
    horizon: int = 8,
    device: torch.device | str = "cpu",
) -> Dict[str, float]:
    model.eval()
    B, T_plus_1 = obs.shape[:2]
    H = min(horizon, T_plus_1 - 1)
    flat_obs = obs[:, : H + 1].reshape(-1, *obs.shape[2:]).to(device)
    flat_z = model.encoder(flat_obs).reshape(B, H + 1, -1)
    z_all = flat_z.reshape(-1, flat_z.shape[-1])
    var_scale = ((z_all - z_all.mean(dim=0, keepdim=True)) ** 2).sum(dim=-1).mean().item()

    z0 = flat_z[:, 0]
    a_seq = actions[:, :H].to(device)
    z_pred = model.rollout(z0, a_seq)
    z_true = flat_z[:, 1 : H + 1]

    mse_per_h = ((z_pred - z_true) ** 2).sum(dim=-1).mean(dim=0)
    nmse_per_h = (mse_per_h / max(var_scale, 1e-8)).cpu().numpy()
    return {
        "nmse_h1": float(nmse_per_h[0]),
        "nmse_h4": float(nmse_per_h[min(3, H - 1)]),
        "nmse_h8": float(nmse_per_h[min(7, H - 1)]),
        "var_scale": float(var_scale),
    }


@torch.no_grad()
def cem_plan_action(
    model: JEPAWorldModel,
    z0: torch.Tensor,
    z_goal: torch.Tensor,
    action_dim: int,
    horizon: int = 12,
    n_samples: int = 192,
    n_iters: int = 3,
    elite_frac: float = 0.1,
) -> np.ndarray:
    device = z0.device
    mean = torch.zeros(horizon, action_dim, device=device)
    std = torch.ones(horizon, action_dim, device=device) * 0.8
    n_elite = max(4, int(n_samples * elite_frac))

    z0_rep = z0.unsqueeze(0).expand(n_samples, -1)
    zg_rep = z_goal.unsqueeze(0).expand(n_samples, -1)

    for _ in range(n_iters):
        eps = torch.randn(n_samples, horizon, action_dim, device=device)
        acts = (mean.unsqueeze(0) + std.unsqueeze(0) * eps).clamp(-1.0, 1.0)
        z_roll = model.rollout(z0_rep, acts)
        dists = ((z_roll - zg_rep.unsqueeze(1)) ** 2).sum(dim=-1)
        cost = 0.3 * dists.mean(dim=1) + 0.7 * dists[:, -1]
        elite_idx = torch.topk(cost, k=n_elite, largest=False).indices
        elites = acts[elite_idx]
        mean = elites.mean(dim=0)
        std = elites.std(dim=0).clamp(min=0.05)

    return mean[0].cpu().numpy()
