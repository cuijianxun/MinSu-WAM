import os
import time
import json
import argparse
import numpy as np
import torch
from metadrive import MetaDriveEnv
from distractors import ExogenousDistractor
from models import DrivingWAM


def evaluate_checkpoint(
    ckpt_path: str,
    distractor_levels: list,
    num_scenarios: int = 30,
    start_seed: int = 3000,
    traffic_density: float = 0.12,
    horizon: int = 750,
    ode_steps: int = 6,
    out_json: str = None,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    margs = ckpt["args"]

    model = DrivingWAM(
        method=margs["method"],
        latent_dim=margs.get("latent_dim", 128),
        chunk_len=margs.get("chunk_len", 4),
        alpha_cost=margs.get("alpha_cost", 2.0),
        eta_sens=margs.get("eta_sens", 0.5),
        beta_ib=margs.get("beta_ib", 1e-3),
        lambda_rec=margs.get("lambda_rec", 5.0),
        lambda_bisim=margs.get("lambda_bisim", 1.0),
        lambda_dyn=margs.get("lambda_dyn", 0.5),
        use_lookahead=not margs.get("no_lookahead", False),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    results = {
        "ckpt_path": ckpt_path,
        "method": margs["method"],
        "run_name": margs.get("run_name"),
        "params": ckpt.get("params", model.count_params()),
        "val_act_mse": ckpt.get("val_act_mse", -1.0),
        "val_rec_mse": ckpt.get("val_rec_mse", -1.0),
        "num_scenarios": num_scenarios,
        "start_seed": start_seed,
        "traffic_density": traffic_density,
        "ode_steps": ode_steps,
        "levels": {},
    }

    env = MetaDriveEnv(dict(
        use_render=False,
        num_scenarios=num_scenarios,
        start_seed=start_seed,
        traffic_density=traffic_density,
        map=3,
        horizon=horizon,
        decision_repeat=5,
    ))

    for lvl in distractor_levels:
        sr_list, rc_list, cr_list, oor_list, cost_list, ret_list, lat_ms_list = [], [], [], [], [], [], []
        t_lvl = time.time()

        for i in range(num_scenarios):
            seed = start_seed + i
            obs, info = env.reset(seed=seed)
            distractor = ExogenousDistractor(level=lvl, seed=seed * 131 + lvl * 17)
            done = False
            step = 0
            ep_cost = 0.0
            ep_ret = 0.0
            prev_img = None

            while not done and step < horizon:
                img_clean = env.render(
                    mode="topdown",
                    screen_size=(64, 64),
                    scaling=1.4,
                    camera_position=None,
                    target_agent_heading_up=True,
                    draw_target_vehicle_trajectory=False,
                    window=False,
                )
                img = distractor.apply(img_clean, step=step)
                if prev_img is None:
                    prev_img = img
                img_stack = np.concatenate([prev_img, img], axis=-1)  # (64, 64, 6)
                prev_img = img

                img_t = torch.from_numpy(img_stack).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
                ego_t = torch.from_numpy(obs[:19].astype(np.float32)).unsqueeze(0).to(device)

                t0 = time.perf_counter()
                act = model.act(img_t, ego_t, ode_steps=ode_steps)[0].cpu().numpy()
                lat_ms_list.append((time.perf_counter() - t0) * 1000.0)

                obs, r, tm, tr, info = env.step(act)
                done = bool(tm or tr)
                ep_ret += float(r)
                ep_cost += float(info.get("cost", 0.0))
                step += 1

            sr_list.append(1.0 if info.get("arrive_dest", False) else 0.0)
            rc_list.append(float(info.get("route_completion", 0.0)))
            cr_list.append(1.0 if info.get("crash", False) else 0.0)
            oor_list.append(1.0 if info.get("out_of_road", False) else 0.0)
            cost_list.append(ep_cost)
            ret_list.append(ep_ret)

        lvl_summary = {
            "success_rate": round(float(np.mean(sr_list)), 4),
            "route_completion": round(float(np.mean(rc_list)), 4),
            "collision_rate": round(float(np.mean(cr_list)), 4),
            "out_of_road_rate": round(float(np.mean(oor_list)), 4),
            "mean_cost": round(float(np.mean(cost_list)), 4),
            "mean_return": round(float(np.mean(ret_list)), 2),
            "latency_ms": round(float(np.mean(lat_ms_list)), 3),
            "elapsed_sec": round(time.time() - t_lvl, 1),
            "per_scenario_rc": [round(float(x), 4) for x in rc_list],
            "per_scenario_sr": [int(x) for x in sr_list],
            "per_scenario_cr": [int(x) for x in cr_list],
        }
        results["levels"][f"L{lvl}"] = lvl_summary
        print(
            f"[{results['run_name']}] L{lvl}: SR={lvl_summary['success_rate']*100:.1f}% "
            f"RC={lvl_summary['route_completion']*100:.1f}% CR={lvl_summary['collision_rate']*100:.1f}% "
            f"OOR={lvl_summary['out_of_road_rate']*100:.1f}% Lat={lvl_summary['latency_ms']:.2f}ms"
        )

    env.close()

    if out_json:
        os.makedirs(os.path.dirname(out_json), exist_ok=True)
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--levels", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--num_scenarios", type=int, default=40)
    parser.add_argument("--start_seed", type=int, default=3000)
    parser.add_argument("--traffic_density", type=float, default=0.12)
    parser.add_argument("--ode_steps", type=int, default=6)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    evaluate_checkpoint(
        ckpt_path=args.ckpt,
        distractor_levels=args.levels,
        num_scenarios=args.num_scenarios,
        start_seed=args.start_seed,
        traffic_density=args.traffic_density,
        ode_steps=args.ode_steps,
        out_json=args.out_json,
    )


if __name__ == "__main__":
    main()
