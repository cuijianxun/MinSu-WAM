import os
import time
import json
import copy
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

"""
Exp 4: Real-World Representation Sufficiency & Minimality on Occ3D-nuScenes (200 real scenes).
Channels of 64x64 BEV tensor:
  FG (0..2): driveable_surface, dynamic_agents, static_obstacles
  BG (3..5): manmade, vegetation, terrain/sidewalk/other_flat
Compares:
  1. Full-Recon WM (reconstructs all 6 channels of t and t+1)
  2. L2-Latent WM (EMA latent prediction + VICReg)
  3. VIB-Latent WM (L2-Latent + KL information bottleneck)
  4. MinSu-WM (Ours: Foreground-Bisimulation + IB + Latent Rectified Flow)
Evaluates:
  - Foreground Future Prediction mIoU (Clean & Under OOD Background Permutation)
  - Exogenous Background Leakage IoU (lower = better minimality)
  - Encoder Gradient Norm Allocation Ratio (FG vs BG)
"""


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class OccEncoder(nn.Module):
    def __init__(self, in_ch: int = 6, latent_dim: int = 128, stochastic: bool = False):
        super().__init__()
        self.stochastic = stochastic
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 32, 4, 2, 1), nn.GroupNorm(8, 32), nn.SiLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.GroupNorm(8, 128), nn.SiLU(),
            nn.Conv2d(128, 128, 4, 2, 1), nn.GroupNorm(8, 128), nn.SiLU(),
        )
        self.fc_mu = nn.Linear(128 * 4 * 4, latent_dim)
        self.fc_lv = nn.Linear(128 * 4 * 4, latent_dim)

    def forward(self, x):
        h = self.conv(x).flatten(1)
        mu = self.fc_mu(h)
        if self.stochastic:
            lv = torch.clamp(self.fc_lv(h), -6.0, 2.0)
            z = mu + torch.exp(0.5 * lv) * torch.randn_like(mu) if self.training else mu
            return z, mu, lv
        return mu, mu, torch.full_like(mu, -6.0)


class BEVDecoder(nn.Module):
    def __init__(self, latent_dim: int = 128, out_ch: int = 6):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(latent_dim, 128 * 4 * 4), nn.SiLU())
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(128, 128, 4, 2, 1), nn.GroupNorm(8, 128), nn.SiLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.GroupNorm(8, 32), nn.SiLU(),
            nn.ConvTranspose2d(32, out_ch, 4, 2, 1),
        )

    def forward(self, z):
        return self.deconv(self.fc(z).view(-1, 128, 4, 4))


class LatentFlowDyn(nn.Module):
    def __init__(self, latent_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim * 2 + 1, 256), nn.LayerNorm(256), nn.SiLU(),
            nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(),
            nn.Linear(256, latent_dim),
        )

    def forward(self, z_tau, tau, z_t):
        return self.net(torch.cat([z_tau, z_t, tau[:, None]], dim=-1))

    def loss(self, z_t, z_next_tgt):
        tau = torch.rand(z_t.shape[0], device=z_t.device)
        delta_tgt = z_next_tgt - z_t.detach()
        xi = 0.25 * torch.randn_like(delta_tgt)
        d_tau = (1.0 - tau[:, None]) * xi + tau[:, None] * delta_tgt
        return F.mse_loss(self.forward(d_tau, tau, z_t), delta_tgt - xi)

    @torch.no_grad()
    def sample(self, z_t, steps: int = 4):
        d = torch.zeros_like(z_t)
        dt = 1.0 / steps
        for i in range(steps):
            tau = torch.full((z_t.shape[0],), i * dt, device=z_t.device)
            d = d + dt * self.forward(d, tau, z_t)
        return z_t + d


def compute_iou(logits: torch.Tensor, target: torch.Tensor) -> float:
    preds = (torch.sigmoid(logits) > 0.5).float()
    inter = (preds * target).sum(dim=(0, 2, 3))
    union = ((preds + target) > 0.5).float().sum(dim=(0, 2, 3)) + 1e-6
    return float((inter / union).mean().item())


def compute_fg_summary_risk(x: torch.Tensor) -> torch.Tensor:
    """
    Task-relevant spatial descriptor strictly from foreground channels (0..2):
      8x8 downsampled foreground occupancy descriptor (used for auxiliary foreground supervision & bisimulation).
    """
    fg = x[:, :3]  # (B, 3, 64, 64)
    pooled = F.avg_pool2d(fg, kernel_size=8, stride=8).flatten(1)  # (B, 192)
    return pooled


def train_and_evaluate(method: str, x_tr, y_tr, x_va, y_va, device, seed: int = 42, epochs: int = 50):
    set_seed(seed)
    # Match paper Section 4.1: VIB-WM uses stochastic IB, MinSu-WM uses deterministic IB
    stochastic = method == "vib_wm"
    enc = OccEncoder(6, 128, stochastic=stochastic).to(device)
    tgt_enc = copy.deepcopy(enc)
    for p in tgt_enc.parameters():
        p.requires_grad_(False)

    dyn_mlp = nn.Sequential(nn.Linear(128, 256), nn.LayerNorm(256), nn.SiLU(), nn.Linear(256, 128)).to(device)
    flow_dyn = LatentFlowDyn(128).to(device) if method == "minsu_wm" else None
    full_dec = BEVDecoder(128, 6).to(device) if method == "full_recon_wm" else None

    # Lightweight foreground task head (strictly equal weight 1.0 across ALL methods for fairness)
    fg_aux = nn.Sequential(nn.Linear(128, 256), nn.SiLU(), nn.Linear(256, 192)).to(device)

    params = list(enc.parameters()) + list(dyn_mlp.parameters()) + list(fg_aux.parameters())
    if flow_dyn is not None:
        params += list(flow_dyn.parameters())
    if full_dec is not None:
        params += list(full_dec.parameters())

    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=64, shuffle=True, drop_last=True)

    fg_grad_ratios = []

    for ep in range(1, epochs + 1):
        enc.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            if ep == epochs:
                xb.requires_grad_(True)

            z_t, mu_t, lv_t = enc(xb)
            with torch.no_grad():
                z_next_tgt, _, _ = tgt_enc(yb)
            z_next_pred = z_t + dyn_mlp(z_t)
            l_dyn = F.mse_loss(z_next_pred, z_next_tgt)

            fg_desc_t = compute_fg_summary_risk(xb.detach())
            fg_desc_next = compute_fg_summary_risk(yb)
            l_fg_aux = F.mse_loss(fg_aux(z_t), fg_desc_t) + F.mse_loss(fg_aux(z_next_pred), fg_desc_next)

            if method == "full_recon_wm":
                l_rec = F.binary_cross_entropy_with_logits(full_dec(z_t), xb.detach()) + \
                        F.binary_cross_entropy_with_logits(full_dec(z_next_pred), yb)
                loss = 2.0 * l_rec + 0.5 * l_dyn + 1.0 * l_fg_aux
            elif method == "l2_latent_wm":
                std = torch.sqrt(z_t.var(dim=0) + 1e-4)
                l_var = torch.mean(F.relu(1.0 - std))
                loss = l_dyn + 1.0 * l_fg_aux + 0.1 * l_var
            elif method == "vib_wm":
                l_kl = -0.5 * torch.mean(1.0 + lv_t - mu_t.pow(2) - lv_t.exp())
                loss = l_dyn + 1.0 * l_fg_aux + 5e-3 * l_kl
            elif method == "minsu_wm":
                perm = torch.randperm(z_t.shape[0], device=device)
                z_dist = torch.sqrt((z_t - z_t[perm]).pow(2).mean(dim=-1) + 1e-6)
                fg_dist = torch.norm(fg_desc_t - fg_desc_t[perm], p=2, dim=-1) / 2.0
                # Decoupled dynamics: predict next latent from sg(z_t) so background transitions never leak into encoder
                z_next_det = z_t.detach() + dyn_mlp(z_t.detach())
                l_dyn_det = F.mse_loss(z_next_det, z_next_tgt)
                dyn_dist = torch.sqrt((z_next_det.detach() - z_next_det[perm].detach()).pow(2).mean(dim=-1) + 1e-6)
                l_bisim = F.mse_loss(z_dist, (fg_dist + 0.8 * dyn_dist).detach())
                # Deterministic Information Bottleneck (matching Section 4.1)
                l_kl = 0.5 * mu_t.pow(2).mean()
                # Train rectified flow dynamics cleanly on the bisimulation manifold
                l_fm = flow_dyn.loss(z_t.detach(), z_next_tgt)
                # Strictly equal foreground supervision weight (1.0 * l_fg_aux) as all baselines
                loss = 1.5 * l_bisim + 1e-2 * l_kl + 0.5 * l_fm + 0.3 * l_dyn_det + 1.0 * l_fg_aux
            else:
                raise ValueError(method)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            if ep == epochs and xb.grad is not None:
                g_fg = xb.grad[:, :3].abs().mean().item()
                g_bg = xb.grad[:, 3:].abs().mean().item()
                fg_grad_ratios.append(g_fg / max(g_fg + g_bg, 1e-9))
            opt.step()

            with torch.no_grad():
                for p, tp in zip(enc.parameters(), tgt_enc.parameters()):
                    tp.data.mul_(0.98).add_(p.data, alpha=0.02)

    # Freeze encoder & dynamics, train identical readout probes on train split
    enc.eval()
    dyn_mlp.eval()
    if flow_dyn is not None:
        flow_dyn.eval()

    fg_probe = BEVDecoder(128, 3).to(device)
    bg_probe = BEVDecoder(128, 3).to(device)
    p_opt = torch.optim.Adam(list(fg_probe.parameters()) + list(bg_probe.parameters()), lr=2e-3)

    for _ in range(35):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            with torch.no_grad():
                z_t, _, _ = enc(xb)
                z_next = flow_dyn.sample(z_t, steps=4) if flow_dyn is not None else (z_t + dyn_mlp(z_t))
            l_fg = F.binary_cross_entropy_with_logits(fg_probe(z_next), yb[:, :3])
            l_bg = F.binary_cross_entropy_with_logits(bg_probe(z_t), xb[:, 3:])
            p_opt.zero_grad(set_to_none=True)
            (l_fg + l_bg).backward()
            p_opt.step()

    # Evaluate on held-out real Occ3D validation scenes (clean + OOD permuted background)
    fg_probe.eval()
    bg_probe.eval()
    with torch.no_grad():
        x_va_d, y_va_d = x_va.to(device), y_va.to(device)
        z_t, _, _ = enc(x_va_d)
        z_next = flow_dyn.sample(z_t, steps=4) if flow_dyn is not None else (z_t + dyn_mlp(z_t))
        fg_iou_clean = compute_iou(fg_probe(z_next), y_va_d[:, :3])
        bg_leak_iou = compute_iou(bg_probe(z_t), x_va_d[:, 3:])

        # OOD background stress: permute BG channels (3..5) across different real scenes while keeping FG identical
        perm_bg = torch.roll(x_va_d[:, 3:], shifts=17, dims=0)
        x_va_ood = torch.cat([x_va_d[:, :3], perm_bg], dim=1)
        z_t_ood, _, _ = enc(x_va_ood)
        z_next_ood = flow_dyn.sample(z_t_ood, steps=4) if flow_dyn is not None else (z_t_ood + dyn_mlp(z_t_ood))
        fg_iou_ood = compute_iou(fg_probe(z_next_ood), y_va_d[:, :3])
        latent_shift = float(torch.norm(z_t - z_t_ood, dim=-1).mean().item() / (torch.norm(z_t, dim=-1).mean().item() + 1e-6))

    return {
        "fg_future_miou_clean": round(fg_iou_clean, 4),
        "fg_future_miou_ood_bg": round(fg_iou_ood, 4),
        "ood_drop": round(fg_iou_clean - fg_iou_ood, 4),
        "bg_leakage_iou": round(bg_leak_iou, 4),
        "latent_rel_shift_under_bg_swap": round(latent_shift, 4),
        "fg_input_grad_share": round(float(np.mean(fg_grad_ratios)), 4) if fg_grad_ratios else 0.0,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = np.load("/mnt/yjh/ICML2027_BisimWAM/data/occ3d_bev64_sequences.npz")["bev"]  # (200, 4, 6, 64, 64)
    print(f"Loaded Occ3D BEV64 real sequences: {data.shape}")

    # Build (t -> t+1) pairs: 160 train scenes (480 pairs), 40 val scenes (120 pairs)
    def build_pairs(arr):
        xs, ys = [], []
        for s in range(arr.shape[0]):
            for t in range(arr.shape[1] - 1):
                xs.append(arr[s, t])
                ys.append(arr[s, t + 1])
        return torch.from_numpy(np.stack(xs)).float(), torch.from_numpy(np.stack(ys)).float()

    x_tr, y_tr = build_pairs(data[:160])
    x_va, y_va = build_pairs(data[160:])

    methods = ["full_recon_wm", "l2_latent_wm", "vib_wm", "minsu_wm"]
    seeds = [42, 43, 44]
    all_res = {}

    for m in methods:
        seed_res = []
        for s in seeds:
            r = train_and_evaluate(m, x_tr, y_tr, x_va, y_va, device, seed=s, epochs=50)
            seed_res.append(r)
        agg = {}
        for k in seed_res[0].keys():
            vals = [sr[k] for sr in seed_res]
            agg[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
        all_res[m] = {"summary": agg, "seeds": seed_res}
        print(
            f"[{m:14s}] FG_mIoU(Clean)={agg['fg_future_miou_clean']['mean']:.4f}±{agg['fg_future_miou_clean']['std']:.4f} | "
            f"FG_mIoU(OOD-BG)={agg['fg_future_miou_ood_bg']['mean']:.4f} (drop={agg['ood_drop']['mean']:.4f}) | "
            f"BG_Leak={agg['bg_leakage_iou']['mean']:.4f} | LatShift={agg['latent_rel_shift_under_bg_swap']['mean']:.4f} | "
            f"FG_GradShare={agg['fg_input_grad_share']['mean']:.4f}"
        )

    out_path = "/mnt/yjh/ICML2027_BisimWAM/results/exp4_occ3d_probing.json"
    with open(out_path, "w") as f:
        json.dump(all_res, f, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
