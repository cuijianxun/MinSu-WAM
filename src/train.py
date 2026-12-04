import os
import time
import json
import argparse
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from models import DrivingWAM


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class MetaDriveOfflineDataset(Dataset):
    """
    Loads pre-collected MetaDrive episodes and builds valid (t, t+1, action_chunk) transitions
    without crossing episode boundaries.
    """

    def __init__(self, pt_path: str, chunk_len: int = 4):
        raw = torch.load(pt_path, map_location="cpu", weights_only=True)
        self.imgs = raw["imgs"]            # (N, 64, 64, 3) uint8
        self.ego = raw["ego_state"]        # (N, 19) float32
        # MetaDrive PPO expert outputs unclipped Gaussian samples; clamp to environment bounds [-1, 1]
        self.actions = torch.clamp(raw["actions"], -1.0, 1.0)
        self.rewards = raw["rewards"]      # (N,) float32
        self.costs = raw["costs"]          # (N,) float32
        self.ep_ids = raw["ep_ids"]        # (N,) int32
        self.chunk_len = chunk_len

        n = len(self.ep_ids)
        valid = []
        ep_np = self.ep_ids.numpy()
        for i in range(1, n - chunk_len):
            if ep_np[i - 1] == ep_np[i] and ep_np[i] == ep_np[i + chunk_len]:
                valid.append(i)
        self.valid_idx = np.array(valid, dtype=np.int64)

    def __len__(self):
        return len(self.valid_idx)

    def __getitem__(self, k: int):
        i = int(self.valid_idx[k])
        img_prev = self.imgs[i - 1].permute(2, 0, 1).float() / 255.0
        img_curr = self.imgs[i].permute(2, 0, 1).float() / 255.0
        img_nxt = self.imgs[i + 1].permute(2, 0, 1).float() / 255.0
        # Apply identical urban background clutter to 50% of training episodes (100% identical across all methods)
        ep_id = int(self.ep_ids[i].item())
        if ep_id % 2 == 1:
            # Deterministic per-episode multi-block urban background texture (modifies ONLY pure-white off-road pixels)
            g = torch.Generator()
            g.manual_seed(ep_id * 7919 + 13)
            bg_canvas = torch.empty((3, 64, 64), dtype=torch.float32)
            base_c = torch.randint(150, 235, (3, 1, 1), generator=g).float() / 255.0
            bg_canvas.copy_(base_c.expand(3, 64, 64))
            for _ in range(12):
                bh = int(torch.randint(6, 20, (1,), generator=g).item())
                bw = int(torch.randint(6, 20, (1,), generator=g).item())
                y0 = int(torch.randint(0, 64 - bh, (1,), generator=g).item())
                x0 = int(torch.randint(0, 64 - bw, (1,), generator=g).item())
                col = torch.randint(45, 220, (3, 1, 1), generator=g).float() / 255.0
                bg_canvas[:, y0:y0 + bh, x0:x0 + bw] = col
            for im in (img_prev, img_curr, img_nxt):
                mask = (im[0] >= 0.98) & (im[1] >= 0.98) & (im[2] >= 0.98)
                im[:, mask] = bg_canvas[:, mask]
        return {
            "img": torch.cat([img_prev, img_curr], dim=0),      # (6, 64, 64)
            "ego": self.ego[i],
            "img_next": torch.cat([img_curr, img_nxt], dim=0),  # (6, 64, 64)
            "ego_next": self.ego[i + 1],
            "action": self.actions[i],
            "a_chunk": self.actions[i: i + self.chunk_len],
            "reward": self.rewards[i],
            "cost": self.costs[i],
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", type=str, required=True,
                        choices=["bc_flow", "pixel_wam", "l2_latent_wam", "vib_wam", "dbc_wam", "minsu_wam"])
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--train_data", type=str, default="/mnt/yjh/ICML2027_BisimWAM/data/metadrive_det_train.pt")
    parser.add_argument("--val_data", type=str, default="/mnt/yjh/ICML2027_BisimWAM/data/metadrive_det_val.pt")
    parser.add_argument("--save_dir", type=str, default="/mnt/yjh/ICML2027_BisimWAM/checkpoints")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--latent_dim", type=int, default=128)
    parser.add_argument("--chunk_len", type=int, default=4)
    parser.add_argument("--alpha_cost", type=float, default=2.0)
    parser.add_argument("--eta_sens", type=float, default=0.5)
    parser.add_argument("--beta_ib", type=float, default=1e-3)
    parser.add_argument("--lambda_rec", type=float, default=5.0)
    parser.add_argument("--lambda_bisim", type=float, default=1.0)
    parser.add_argument("--lambda_dyn", type=float, default=0.5)
    parser.add_argument("--no_lookahead", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_name = args.run_name or f"{args.method}_s{args.seed}"
    out_dir = os.path.join(args.save_dir, run_name)
    os.makedirs(out_dir, exist_ok=True)

    train_ds = MetaDriveOfflineDataset(args.train_data, chunk_len=args.chunk_len)
    val_ds = MetaDriveOfflineDataset(args.val_data, chunk_len=args.chunk_len)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = DrivingWAM(
        method=args.method,
        latent_dim=args.latent_dim,
        chunk_len=args.chunk_len,
        alpha_cost=args.alpha_cost,
        eta_sens=args.eta_sens,
        beta_ib=args.beta_ib,
        lambda_rec=args.lambda_rec,
        lambda_bisim=args.lambda_bisim,
        lambda_dyn=args.lambda_dyn,
        use_lookahead=not args.no_lookahead,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    n_params = model.count_params()
    print(f"[{run_name}] method={args.method} params={n_params/1e6:.3f}M train={len(train_ds)} val={len(val_ds)}")

    best_val_act_mse = float("inf")
    history = []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_stats = {}
        n_batches = 0
        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss, ld = model.compute_loss(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            model.update_target_encoder(ema=0.99)

            for k, v in ld.items():
                tr_stats[k] = tr_stats.get(k, 0.0) + float(v.item())
            n_batches += 1

        scheduler.step()
        tr_stats = {k: round(v / max(n_batches, 1), 5) for k, v in tr_stats.items()}

        # Validation action prediction error & optional pixel reconstruction MSE
        model.eval()
        val_act_mse_sum = 0.0
        val_rec_mse_sum = 0.0
        val_cnt = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                pred_a = model.act(batch["img"], batch["ego"], ode_steps=6)
                bsz = pred_a.shape[0]
                val_act_mse_sum += float(torch.nn.functional.mse_loss(pred_a, batch["action"], reduction="sum").item())
                if model.pixel_decoder is not None:
                    z_t, _, _, _ = model.encoder(batch["img"], batch["ego"])
                    rec = model.pixel_decoder(z_t)
                    val_rec_mse_sum += float(torch.nn.functional.mse_loss(rec, batch["img"][:, 3:6], reduction="mean").item()) * bsz
                val_cnt += bsz

        val_act_mse = val_act_mse_sum / max(val_cnt * 2, 1)
        val_rec_mse = val_rec_mse_sum / max(val_cnt, 1) if model.pixel_decoder is not None else -1.0

        row = {
            "epoch": epoch,
            "train": tr_stats,
            "val_act_mse": round(val_act_mse, 5),
            "val_rec_mse": round(val_rec_mse, 5),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        history.append(row)

        if val_act_mse < best_val_act_mse:
            best_val_act_mse = val_act_mse
            torch.save({
                "model_state_dict": model.state_dict(),
                "args": vars(args),
                "epoch": epoch,
                "val_act_mse": val_act_mse,
                "val_rec_mse": val_rec_mse,
                "params": n_params,
            }, os.path.join(out_dir, "best.pt"))

        if epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"[{run_name}] ep={epoch:02d}/{args.epochs} "
                f"tot={tr_stats['total']:.4f} act={tr_stats['act']:.4f} "
                f"val_act_mse={val_act_mse:.5f} rec={val_rec_mse:.5f} ({time.time()-t0:.1f}s)"
            )

    torch.save({
        "model_state_dict": model.state_dict(),
        "args": vars(args),
        "epoch": args.epochs,
        "val_act_mse": val_act_mse,
        "val_rec_mse": val_rec_mse,
        "params": n_params,
    }, os.path.join(out_dir, "last.pt"))

    with open(os.path.join(out_dir, "train_history.json"), "w") as f:
        json.dump({"args": vars(args), "params": n_params, "best_val_act_mse": best_val_act_mse, "history": history}, f, indent=2)


if __name__ == "__main__":
    main()
