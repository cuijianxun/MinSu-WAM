import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (B,) in [0, 1]
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(half - 1, 1)
        )
        args = t[:, None] * freqs[None, :] * 100.0
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class VisualEgoEncoder(nn.Module):
    """
    Lightweight 2-frame BEV visual encoder shared identically across all methods.
    Outputs visual latent z_vis (subject to world-model / bisimulation objectives)
    separately from lossless endogenous ego kinematics embedding e_ego.
    """

    def __init__(self, in_ch: int = 6, ego_dim: int = 19, latent_dim: int = 128, stochastic: bool = False):
        super().__init__()
        self.latent_dim = latent_dim
        self.stochastic = stochastic

        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=4, stride=2, padding=1), # 32x32
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),    # 16x16
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),   # 8x8
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Conv2d(128, 128, kernel_size=4, stride=2, padding=1),  # 4x4
            nn.GroupNorm(8, 128),
            nn.SiLU(),
        )
        self.vis_proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
        )
        self.ego_proj = nn.Sequential(
            nn.Linear(ego_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
        )
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)

    def forward(self, img: torch.Tensor, ego: torch.Tensor):
        v = self.vis_proj(self.conv(img))
        e = self.ego_proj(ego)
        mu = self.fc_mu(v)
        if self.stochastic:
            logvar = torch.clamp(self.fc_logvar(v), min=-6.0, max=2.0)
            if self.training:
                std = torch.exp(0.5 * logvar)
                z = mu + std * torch.randn_like(std)
            else:
                z = mu
            return z, mu, logvar, e
        else:
            logvar = torch.full_like(mu, -6.0)
            return mu, mu, logvar, e


class PixelDecoder(nn.Module):
    """Used ONLY by Pixel-WAM baseline to reconstruct 64x64 RGB BEV frames."""

    def __init__(self, latent_dim: int = 128):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 128 * 4 * 4),
            nn.SiLU(),
        )
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(128, 128, kernel_size=4, stride=2, padding=1), # 8x8
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # 16x16
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),   # 32x32
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),    # 64x64
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z).view(-1, 128, 4, 4)
        return self.deconv(h)


class GaussianLatentDynamics(nn.Module):
    """Predicts Gaussian next latent distribution N(mu_next, sigma_next^2) for W2 bisimulation & lookahead."""

    def __init__(self, latent_dim: int = 128, action_dim: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + action_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
        )
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logstd = nn.Linear(256, latent_dim)

    def forward(self, z: torch.Tensor, a: torch.Tensor):
        h = self.net(torch.cat([z, a], dim=-1))
        mu_next = z + self.fc_mu(h)  # residual latent dynamics
        logstd = torch.clamp(self.fc_logstd(h), min=-4.0, max=1.0)
        return mu_next, torch.exp(logstd)


class LatentDynamicsFlow(nn.Module):
    """
    Rectified Flow Matching dynamics in minimal sufficient latent space:
    predicts residual velocity field v_omega(d_tau, tau | sg(z_t)) transporting N(0, sigma_z^2 I) -> (z_{t+1} - z_t).
    Used live at both training (decoupled on sg(z_t)) and inference (2-step Euler ODE lookahead).
    """

    def __init__(self, latent_dim: int = 128, time_dim: int = 64):
        super().__init__()
        self.time_emb = SinusoidalTimeEmb(time_dim)
        self.net = nn.Sequential(
            nn.Linear(latent_dim * 2 + time_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, latent_dim),
        )

    def forward(self, d_tau: torch.Tensor, tau: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
        te = self.time_emb(tau)
        return self.net(torch.cat([d_tau, z_t, te], dim=-1))

    def loss(self, z_t: torch.Tensor, z_next_target: torch.Tensor) -> torch.Tensor:
        bsz = z_t.shape[0]
        tau = torch.rand(bsz, device=z_t.device, dtype=z_t.dtype)
        z_sg = z_t.detach()
        delta_tgt = z_next_target - z_sg
        xi = 0.25 * torch.randn_like(delta_tgt)
        d_tau = (1.0 - tau[:, None]) * xi + tau[:, None] * delta_tgt
        v_target = delta_tgt - xi
        v_pred = self.forward(d_tau, tau, z_sg)
        return F.mse_loss(v_pred, v_target)

    @torch.no_grad()
    def sample(self, z_t: torch.Tensor, steps: int = 2) -> torch.Tensor:
        d = torch.zeros_like(z_t)
        dt = 1.0 / steps
        for i in range(steps):
            tau = torch.full((z_t.shape[0],), i * dt, device=z_t.device, dtype=z_t.dtype)
            v = self.forward(d, tau, z_t)
            d = d + dt * v
        return z_t + d


class ActionFlowHead(nn.Module):
    """
    World-guided Conditional Flow Matching action chunk expert.
    Predicts action chunk of shape (B, chunk_len * action_dim).
    """

    def __init__(self, cond_dim: int, chunk_len: int = 4, action_dim: int = 2, time_dim: int = 64):
        super().__init__()
        self.chunk_len = chunk_len
        self.action_dim = action_dim
        self.out_dim = chunk_len * action_dim
        self.time_emb = SinusoidalTimeEmb(time_dim)
        self.net = nn.Sequential(
            nn.Linear(self.out_dim + cond_dim + time_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, self.out_dim),
        )

    def forward(self, a_tau: torch.Tensor, tau: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        te = self.time_emb(tau)
        return self.net(torch.cat([a_tau, cond, te], dim=-1))

    def loss(self, cond: torch.Tensor, a_chunk_gt: torch.Tensor) -> torch.Tensor:
        bsz = cond.shape[0]
        flat_gt = a_chunk_gt.reshape(bsz, self.out_dim)
        tau = torch.rand(bsz, device=cond.device, dtype=cond.dtype)
        xi = 0.25 * torch.randn_like(flat_gt)
        a_tau = (1.0 - tau[:, None]) * xi + tau[:, None] * flat_gt
        v_target = flat_gt - xi
        v_pred = self.forward(a_tau, tau, cond)
        # Balance steering (low-variance, safety-critical) vs throttle and upweight immediate step
        w = torch.ones((1, self.out_dim), device=cond.device, dtype=cond.dtype)
        for k in range(self.chunk_len):
            step_w = 2.0 if k == 0 else 1.0
            w[0, k * 2] = 4.0 * step_w      # steering
            w[0, k * 2 + 1] = 1.0 * step_w  # throttle/brake
        return ((v_pred - v_target).pow(2) * w).mean()

    @torch.no_grad()
    def sample(self, cond: torch.Tensor, steps: int = 6) -> torch.Tensor:
        bsz = cond.shape[0]
        a = torch.zeros((bsz, self.out_dim), device=cond.device, dtype=cond.dtype)
        dt = 1.0 / steps
        for i in range(steps):
            tau = torch.full((bsz,), i * dt, device=cond.device, dtype=cond.dtype)
            v = self.forward(a, tau, cond)
            a = a + dt * v
        return torch.clamp(a.view(bsz, self.chunk_len, self.action_dim), -1.0, 1.0)


class ActionValueSensitivityHead(nn.Module):
    """
    Lightweight Q-proxy head predicting immediate return - safety_penalty as a function of (z, a).
    Its analytical action gradient ||dQ/da|| captures safety-critical action sensitivity for ASBM.
    """

    def __init__(self, latent_dim: int = 128, action_dim: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + action_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 2),  # predicts [reward_hat, cost_hat]
        )

    def forward(self, z: torch.Tensor, a: torch.Tensor):
        out = self.net(torch.cat([z, a], dim=-1))
        return out[:, 0], out[:, 1]


class DrivingWAM(nn.Module):
    """
    Unified World-Action Model container supporting all 6 methods & ablations:
      - bc_flow
      - pixel_wam
      - l2_latent_wam
      - vib_wam
      - dbc_wam
      - minsu_wam (Ours)
    """

    def __init__(
        self,
        method: str = "minsu_wam",
        ego_dim: int = 19,
        latent_dim: int = 128,
        chunk_len: int = 4,
        action_dim: int = 2,
        gamma: float = 0.9,
        alpha_cost: float = 2.0,
        eta_sens: float = 0.5,
        beta_ib: float = 1e-3,
        lambda_rec: float = 5.0,
        lambda_bisim: float = 1.0,
        lambda_dyn: float = 0.5,
        use_lookahead: bool = True,
    ):
        super().__init__()
        self.method = method
        self.latent_dim = latent_dim
        self.chunk_len = chunk_len
        self.action_dim = action_dim
        self.gamma = gamma
        self.alpha_cost = alpha_cost
        self.eta_sens = eta_sens
        self.beta_ib = beta_ib
        self.lambda_rec = lambda_rec
        self.lambda_bisim = lambda_bisim
        self.lambda_dyn = lambda_dyn
        self.use_lookahead = use_lookahead and (method != "bc_flow")

        # VIB-WAM uses stochastic reparameterization; MinSu-WAM uses deterministic IB (fixed-variance Gaussian KL = 0.5*||mu||^2)
        # to avoid train-test sampling mismatch in closed-loop control.
        stochastic = (method == "vib_wam")
        self.encoder = VisualEgoEncoder(ego_dim=ego_dim, latent_dim=latent_dim, stochastic=stochastic)

        # EMA target encoder for collapse-free latent targets
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        # Dynamics heads
        self.gauss_dyn = GaussianLatentDynamics(latent_dim, action_dim)
        self.flow_dyn = LatentDynamicsFlow(latent_dim) if method == "minsu_wam" else None

        # Prior lookahead MLP ONLY for non-flow baselines (MinSu-WAM uses flow_dyn.sample live!)
        if method != "minsu_wam" and method != "bc_flow":
            self.prior_lookahead = nn.Sequential(
                nn.Linear(latent_dim, 256),
                nn.LayerNorm(256),
                nn.SiLU(),
                nn.Linear(256, latent_dim),
            )
        else:
            self.prior_lookahead = None

        # Identical zero-initialized residual world-guidance projection across ALL world-model methods (100% fair control!)
        if self.use_lookahead:
            self.world_proj = nn.Linear(latent_dim, latent_dim)
            nn.init.zeros_(self.world_proj.weight)
            nn.init.zeros_(self.world_proj.bias)
        else:
            self.world_proj = None

        # Pixel decoder ONLY for pixel_wam
        self.pixel_decoder = PixelDecoder(latent_dim) if method == "pixel_wam" else None

        # Reward/cost/action-sensitivity critic head
        self.q_head = ActionValueSensitivityHead(latent_dim, action_dim)

        # Strictly identical conditioning dimension (192) across ALL six methods!
        cond_dim = latent_dim + 64
        self.action_head = ActionFlowHead(cond_dim=cond_dim, chunk_len=chunk_len, action_dim=action_dim)

    @torch.no_grad()
    def update_target_encoder(self, ema: float = 0.99):
        for p, tp in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            tp.data.mul_(ema).add_(p.data, alpha=1.0 - ema)

    def _compute_action_sensitivity(self, z_detached: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Compute action sensitivity vector d(r_hat - alpha*c_hat)/da for ASBM."""
        a_req = a.detach().clone().requires_grad_(True)
        r_hat, c_hat = self.q_head(z_detached, a_req)
        q_val = (r_hat - self.alpha_cost * c_hat).sum()
        grad_a = torch.autograd.grad(q_val, a_req, create_graph=False, retain_graph=False)[0]
        return grad_a.detach()

    def _vicreg_var_loss(self, z: torch.Tensor) -> torch.Tensor:
        std = torch.sqrt(z.var(dim=0) + 1e-4)
        return torch.mean(F.relu(1.0 - std))

    def compute_loss(self, batch: dict):
        img = batch["img"]            # (B, 3, 64, 64)
        ego = batch["ego"]            # (B, 19)
        img_next = batch["img_next"]  # (B, 3, 64, 64)
        ego_next = batch["ego_next"]  # (B, 19)
        a_t = batch["action"]         # (B, 2)
        a_chunk = batch["a_chunk"]    # (B, H, 2)
        rew = batch["reward"]         # (B,)
        cost = batch["cost"]          # (B,)

        z_t, mu_t, logvar_t, e_t = self.encoder(img, ego)
        with torch.no_grad():
            z_next_tgt, _, _, _ = self.target_encoder(img_next, ego_next)

        losses = {}

        # 1. Reward & cost auxiliary supervision
        r_hat, c_hat = self.q_head(z_t.detach(), a_t)
        l_q = F.mse_loss(r_hat, rew) + F.mse_loss(c_hat, cost)
        losses["q"] = l_q

        # 2. World model dynamics & representation losses (strictly on visual latent z_t!)
        # For MinSu-WAM, decouple ALL dynamics gradients (both flow_dyn and auxiliary gauss_dyn) via sg(z_t)
        # so unconstrained transition prediction never leaks exogenous background dynamics into the visual encoder!
        z_for_gauss = z_t.detach() if self.method == "minsu_wam" else z_t
        mu_next, std_next = self.gauss_dyn(z_for_gauss, a_t)
        l_dyn_gauss = F.mse_loss(mu_next, z_next_tgt) + 0.1 * F.mse_loss(
            std_next, (z_next_tgt - mu_next.detach()).abs()
        )

        # Lookahead prediction: MLP for non-flow baselines; live 2-step rectified flow ODE for MinSu-WAM
        if self.prior_lookahead is not None:
            z_look_pred = z_t + self.prior_lookahead(z_t)
            l_look = F.mse_loss(z_look_pred, z_next_tgt)
        else:
            z_look_pred = None
            l_look = torch.tensor(0.0, device=img.device)

        total_wm_loss = torch.tensor(0.0, device=img.device)

        if self.method == "bc_flow":
            pass

        elif self.method == "pixel_wam":
            rec_curr = self.pixel_decoder(z_t)
            rec_next = self.pixel_decoder(mu_next)
            # Reconstruct latest RGB frame (channels 3:6 of 2-frame stack)
            l_rec = F.mse_loss(rec_curr, img[:, 3:6]) + F.mse_loss(rec_next, img_next[:, 3:6])
            losses["rec"] = l_rec
            losses["dyn"] = l_dyn_gauss
            total_wm_loss = self.lambda_rec * l_rec + self.lambda_dyn * (l_dyn_gauss + 0.5 * l_look)

        elif self.method == "l2_latent_wam":
            l_var = self._vicreg_var_loss(z_t)
            losses["dyn"] = l_dyn_gauss
            losses["var"] = l_var
            total_wm_loss = self.lambda_dyn * (l_dyn_gauss + 0.5 * l_look) + 0.1 * l_var

        elif self.method == "vib_wam":
            l_kl = -0.5 * torch.mean(1.0 + logvar_t - mu_t.pow(2) - logvar_t.exp())
            l_var = self._vicreg_var_loss(mu_t)
            losses["kl"] = l_kl
            losses["dyn"] = l_dyn_gauss
            total_wm_loss = self.lambda_dyn * (l_dyn_gauss + 0.5 * l_look) + self.beta_ib * l_kl + 0.05 * l_var

        elif self.method == "dbc_wam":
            perm = torch.randperm(z_t.shape[0], device=z_t.device)
            z_dist = F.smooth_l1_loss(z_t, z_t[perm], reduction="none").mean(dim=-1)
            r_dist = (rew - rew[perm]).abs()
            w2_dist = torch.sqrt(
                (mu_next.detach() - mu_next[perm].detach()).pow(2).mean(dim=-1)
                + (std_next.detach() - std_next[perm].detach()).pow(2).mean(dim=-1)
                + 1e-6
            )
            bisim_tgt = (r_dist + self.gamma * w2_dist).detach()
            l_bisim = F.mse_loss(z_dist, bisim_tgt)
            losses["bisim"] = l_bisim
            losses["dyn"] = l_dyn_gauss
            total_wm_loss = self.lambda_bisim * l_bisim + self.lambda_dyn * (l_dyn_gauss + 0.5 * l_look)

        elif self.method == "minsu_wam":
            perm = torch.randperm(z_t.shape[0], device=z_t.device)
            # Smooth L1 pairwise latent distance (matching DBC scale stability without collapse)
            z_dist = F.smooth_l1_loss(z_t, z_t[perm], reduction="none").mean(dim=-1)

            r_dist = (rew - rew[perm]).abs()
            c_dist = (cost - cost[perm]).abs()
            # Pure analytical action-value sensitivity ||dQ/da|| matching Definition 1 verbatim
            if self.eta_sens > 0.0:
                grad_a = self._compute_action_sensitivity(z_t.detach(), a_t)
                g_dist = torch.norm(grad_a - grad_a[perm], p=2, dim=-1)
            else:
                g_dist = torch.zeros_like(r_dist)

            w2_dist = torch.sqrt(
                (mu_next.detach() - mu_next[perm].detach()).pow(2).mean(dim=-1)
                + (std_next.detach() - std_next[perm].detach()).pow(2).mean(dim=-1)
                + 1e-6
            )
            asbm_tgt = (r_dist + self.alpha_cost * c_dist + self.eta_sens * g_dist + self.gamma * w2_dist).detach()
            l_asbm = F.mse_loss(z_dist, asbm_tgt)

            # Gentle deterministic Information Bottleneck (fixed-variance Gaussian KL: 0.5 * E[||z||^2])
            l_kl = 0.5 * mu_t.pow(2).mean()

            # Decoupled Rectified Flow Matching latent dynamics trained cleanly on sg(z_t)
            l_dyn_fm = self.flow_dyn.loss(z_t, z_next_tgt)
            # Live 2-step Euler ODE lookahead used identically during training and inference
            z_look_pred = self.flow_dyn.sample(z_t.detach(), steps=2)

            losses["asbm"] = l_asbm
            losses["kl"] = l_kl
            losses["dyn_fm"] = l_dyn_fm
            losses["dyn_g"] = l_dyn_gauss
            total_wm_loss = (
                self.lambda_bisim * l_asbm
                + self.beta_ib * l_kl
                + self.lambda_dyn * (l_dyn_fm + 0.5 * l_dyn_gauss)
            )
        else:
            raise ValueError(f"Unknown method: {self.method}")

        # 3. World-guided Flow Matching Action Expert loss (strictly identical residual fusion across ALL WAMs!)
        if self.use_lookahead and self.world_proj is not None and z_look_pred is not None:
            z_guided = z_t + self.world_proj(z_look_pred)
        else:
            z_guided = z_t
        cond = torch.cat([z_guided, e_t], dim=-1)
        l_act = self.action_head.loss(cond, a_chunk)
        losses["act"] = l_act

        total_loss = l_act + total_wm_loss + 0.2 * l_q
        losses["total"] = total_loss
        return total_loss, losses

    @torch.no_grad()
    def act(self, img: torch.Tensor, ego: torch.Tensor, ode_steps: int = 6) -> torch.Tensor:
        z_t, _, _, e_t = self.encoder(img, ego)
        if self.use_lookahead and self.world_proj is not None:
            if self.method == "minsu_wam":
                z_look = self.flow_dyn.sample(z_t, steps=2)
            elif self.prior_lookahead is not None:
                z_look = z_t + self.prior_lookahead(z_t)
            else:
                z_look = None
            z_guided = (z_t + self.world_proj(z_look)) if z_look is not None else z_t
        else:
            z_guided = z_t
        cond = torch.cat([z_guided, e_t], dim=-1)
        a_chunk = self.action_head.sample(cond, steps=ode_steps)
        return a_chunk[:, 0, :]  # execute first action in receding-horizon style

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
