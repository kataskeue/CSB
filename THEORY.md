# Spectral Dispersion Barriers for Joint-Embedding Predictive World Models

## 1. Objective

Given a batch of $n > d$ latent state embeddings $Z = [z_1, \dots, z_n]^\top \in \mathbb{R}^{n \times d}$ produced by an encoder $z_t = E_\theta(o_t)$ and a latent dynamics predictor $\hat z_{t+1} = P_\phi(z_t, a_t)$, define the centered matrix $Z_c = Z - \mathbf{1}\bar z^\top$ and empirical covariance
$$\Sigma(Z) = \frac{1}{n} Z_c^\top Z_c \in \mathbb{S}_+^d$$
with eigenvalues $\sigma_1 \ge \dots \ge \sigma_d \ge 0$.

The **Spectral Dispersion Barrier (SDB)** regularizer is
$$R_{\mathrm{SDB}}(Z) = \frac{\mu}{2n} \|Z\|_F^2 - \lambda \log \det\bigl(\Sigma(Z)\bigr), \qquad \lambda > 0,\; \mu > 0.$$
The total JEPA world-model objective (without stop-gradient or EMA) is
$$F(\theta, \phi) = \mathcal{L}_{\mathrm{pred}}(\theta, \phi) + R_{\mathrm{SDB}}\bigl(Z(\theta)\bigr),$$
where $\mathcal{L}_{\mathrm{pred}} \ge 0$ is the $H$-step latent rollout prediction loss.

## 2. Main Theoretical Results

### Proposition 1 (Coercivity & Exact Isotropic Minimum)
For every $Z \in \mathbb{R}^{n \times d}$ with $\Sigma(Z) \succ 0$:
$$R_{\mathrm{SDB}}(Z) = \frac{\mu}{2}\|\bar z\|_2^2 + \sum_{k=1}^d \left(\frac{\mu}{2}\sigma_k - \lambda \log \sigma_k\right) \ge F_{\min} := d\,\lambda\left(1 - \log\frac{2\lambda}{\mu}\right).$$
Equality holds if and only if $\bar z = 0$ and $\Sigma(Z) = \frac{2\lambda}{\mu} I_d$ (exact zero-mean isotropic covariance). Moreover, $R_{\mathrm{SDB}}(Z) \to +\infty$ whenever $\sigma_{\min}(\Sigma(Z)) \to 0^+$ (dimensional/rank collapse) or $\|Z\|_F \to \infty$ (explosion).

### Theorem 1 (Sublevel-Set Full-Rank Certificate — No Transfer Assumption)
Let $\mathcal{L}_{\mathrm{pred}} \ge 0$. For any iterate $(\theta_t, \phi_t)$ satisfying $F(\theta_t, \phi_t) \le F_0$:
1. **No dimensional collapse:**
   $$\sigma_{\min}\bigl(\Sigma(Z_t)\bigr) \ge \frac{2\lambda}{\mu} \exp\!\left(-1 - \frac{F_0 - F_{\min}}{\lambda}\right) > 0.$$
   (Sharper exact bound: $\sigma_{\min} \ge -\frac{2\lambda}{\mu} W_0\!\left(-\frac{1}{e}\exp\!\left(-\frac{F_0 - F_{\min}}{\lambda}\right)\right)$, where $W_0$ is the principal Lambert $W$ branch.)
2. **No explosion:**
   $$\sigma_{\max}\bigl(\Sigma(Z_t)\bigr) \le \frac{2}{\mu}\bigl(F_0 - F_{\min} + \lambda \log(\dots)\bigr) < \infty, \quad \|\bar z_t\|_2^2 \le \frac{2}{\mu}(F_0 - F_{\min}).$$
Crucially, this holds for **any** neural encoder $E_\theta$ without any Jacobian/gradient-transfer assumption.

### Lemma 1 (Exact Gradient & RMS Norm Identity)
For $\Sigma(Z) \succ 0$,
$$\nabla_Z\bigl(-\lambda \log \det \Sigma(Z)\bigr) = -\frac{2\lambda}{n} Z_c \Sigma(Z)^{-1}.$$
In the per-sample RMS norm $\|U\|_{\mathrm{rms}} := \sqrt{\frac{1}{n}\sum_{j=1}^n \|u_j\|_2^2} = \frac{1}{\sqrt{n}}\|U\|_F$, the per-sample barrier gradient $n\nabla_Z(-\lambda \log \det \Sigma(Z)) = -2\lambda Z_c \Sigma(Z)^{-1}$ satisfies the exact identity
$$\bigl\|n \nabla_Z\bigl(-\lambda \log \det \Sigma(Z)\bigr)\bigr\|_{\mathrm{rms}} = 2\lambda \sqrt{\mathrm{tr}\bigl(\Sigma(Z)^{-1}\bigr)} = 2\lambda \sqrt{\sum_{k=1}^d \frac{1}{\sigma_k}} \ge \frac{2\lambda}{\sqrt{\sigma_{\min}(\Sigma(Z))}}.$$

### Theorem 2 (Stationary-Point Full-Rank Certificate)
At any $\varepsilon$-stationary point of $F$ with respect to free codes $Z$ ($\|n\nabla_Z F\|_{\mathrm{rms}} \le \varepsilon$) whose prediction + confinement per-sample gradient is bounded by $G$,
$$\mathrm{tr}\bigl(\Sigma(Z)^{-1}\bigr) \le \left(\frac{\varepsilon + G}{2\lambda}\right)^2 \implies \sigma_{\min}\bigl(\Sigma(Z)\bigr) \ge \left(\frac{2\lambda}{\varepsilon + G}\right)^2.$$
For an amortized neural encoder $Z = E_\theta(O)$ satisfying the measurable gradient-transfer condition $\|\nabla_\theta B_{\mathrm{spec}}\|_2 \ge \kappa \|n\nabla_Z B_{\mathrm{spec}}\|_{\mathrm{rms}}$ along the barrier direction, at any $\varepsilon$-stationary point $\|\nabla_\theta F\|_2 \le \varepsilon$ with $\|\nabla_\theta(\mathcal{L}_{\mathrm{pred}} + \frac{\mu}{2n}\|Z\|_F^2)\|_2 \le G_\theta$,
$$\sigma_{\min}\bigl(\Sigma(Z)\bigr) \ge \left(\frac{2\lambda\kappa}{\varepsilon + G_\theta}\right)^2.$$

### Proposition 2 (Contrast: Scalar Barrier & VICReg Hinge Can Collapse)
1. **Scalar dispersion barrier** $-\lambda \log \mathrm{tr}(\Sigma(Z)) + \frac{\mu}{2n}\|Z\|_F^2$ prevents total collapse ($\mathrm{tr}(\Sigma) > 0$) but is minimized equally by any rank-1 representation with $\sigma_1 = 2\lambda/\mu$ and $\sigma_2 = \dots = \sigma_d = 0$, so it **does not prevent dimensional collapse**.
2. **VICReg hinge variance loss** $\nu \sum_{k=1}^d \max(0, \gamma - \sqrt{\mathrm{Var}(z_k) + \epsilon_v})$ is finite at $Z = 0$ and has bounded gradient norm $\le \frac{\nu}{2\sqrt{\epsilon_v}}\sqrt{d}$ (or $\nu\sqrt{d}$ as $\epsilon_v \to 0$). Thus, for a JEPA objective with weight decay $\omega$ or prediction weight $\alpha_{\mathrm{pred}}$ exceeding the hinge slope, complete or partial collapse ($z_k \equiv 0$) remains a stationary point / local attractor. Under SDB, collapse has infinite energy and infinite gradient norm for **every** $\lambda > 0$.
