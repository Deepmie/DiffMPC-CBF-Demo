"""Closed-loop smoke test for the occupancy-aware reference."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from math import pi
from pathlib import Path

import numpy as np
import torch
from metadrive.envs import MetaDriveEnv

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
sys.path.insert(0, str(WORKSPACE))
sys.path.insert(0, str(HERE))

from diffmpc_cbf_cp import DmcfAdo, SQPStatus, SystemParams
from env import EnvTransitor, get_config
from system import MetaDriveBarrier, MetaDriveCost, MetaDriveDynamic


DELTA_T = 5 * 0.02
VREF = 10.0
AREF = 2.5
BREF = 4.5
N_OBS = 3
NB = N_OBS + 2
MAX_STEPS = 500


def ctrl_to_action(ego, control: np.ndarray) -> np.ndarray:
    acc, delta = float(control[0]), float(control[1])
    mass = ego.MASS
    f_engine = float(ego.config["max_engine_force"])
    f_brake = float(ego.config["max_brake_force"])
    physics_dt = 0.02
    s_max = np.deg2rad(float(ego.max_steering))
    steer = np.clip(delta / s_max, -1.0, 1.0)
    if acc >= 0.0:
        throttle = np.clip(mass * acc / (4.0 * f_engine), 0.0, 1.0)
    else:
        throttle = np.clip(mass * acc * physics_dt / (4.0 * f_brake), -1.0, 0.0)
    return np.array([steer, throttle], dtype=np.float32)


def build_mpc(T: int, slack, device, dtype):
    cost = MetaDriveCost(4, 2, NB, T, VREF, device, dtype)
    dynamic = MetaDriveDynamic(4, 2, T, 2.46894, 1.4166, DELTA_T, 0.55, 1e-3, device, dtype)
    barrier = MetaDriveBarrier(4, 2, NB, T, 2, 4.515, 1.852, 1e-3, DELTA_T, device, dtype)
    umin = torch.tensor([-5.0, -40.0 * pi / 180.0], device=device, dtype=dtype)
    umax = torch.tensor([2.8, 40.0 * pi / 180.0], device=device, dtype=dtype)
    mpc = DmcfAdo(
        4, 2, NB, T, 2, 1, cost, dynamic, barrier, umin, umax,
        slack_weight=list(slack),
        two_order_mode="heading",
        device=device,
        dtype=dtype,
    )
    dynamic.requires_grad_(False)
    mpc.eval()
    return mpc


def run_one(seed: int, planner: str, T: int, slack, out_dir: Path) -> dict:
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda", 0)
    dtype = torch.float64
    env = MetaDriveEnv(get_config(1, seed, False))
    transitor = EnvTransitor(env, T, DELTA_T, VREF, N_OBS, AREF, BREF)
    mpc = build_mpc(T, slack, device, dtype)
    rows = []
    status = "running"
    info = {}
    try:
        env.reset(seed=seed)
        transitor.init_object()
        mpc.reset()
        with torch.no_grad():
            for k in range(MAX_STEPS):
                pref = np.zeros((T + 1, 2))
                psiref = np.zeros((T + 1, 1))
                nleft = np.zeros((T + 1, 1))
                nright = np.zeros((T + 1, 1))
                vref = np.zeros((T + 1, 1))
                poses = np.zeros((T + 1, N_OBS, 2))
                headings = np.zeros((T + 1, N_OBS, 1))
                lengths = np.zeros((N_OBS,))
                widths = np.zeros((N_OBS,))
                masks = np.zeros((N_OBS,))
                vids = np.full((N_OBS,), "", dtype=object)
                poses, headings, lengths, widths, masks = transitor._predict_traffic_info(
                    poses, headings, lengths, widths, masks, vids
                )
                traffic = None if planner == "base" else (poses, headings, lengths, widths, masks)
                pref, psiref, nleft, nright, vref = transitor._path_planning(
                    pref, psiref, nleft, nright, vref, traffic=traffic
                )

                def ts(a):
                    return mpc._tensor(np.asarray(a))

                prefs, psirefs = ts(pref[None]), ts(psiref[None])
                nlefts, nrights, vrefs = ts(nleft[None]), ts(nright[None]), ts(vref[None])
                pose_t, head_t = ts(poses[None]), ts(headings[None])
                len_t, wid_t, mask_t = ts(lengths[None]), ts(widths[None]), ts(masks[None])
                params = SystemParams({
                    "cost": {"pref": (prefs, 0), "psiref": (psirefs, 0), "vref": (vrefs, 0)},
                    "barrier": {
                        "pvc": (pose_t, 0),
                        "psivc": (head_t, 0),
                        "lenvc": (len_t, 0),
                        "widvc": (wid_t, 0),
                        "maskvc": (mask_t, 0),
                        "gamma": (0.2, None),
                        "pref": (prefs, 0),
                        "psiref": (psirefs, 0),
                        "nleft": (nlefts, 0),
                        "nright": (nrights, 0),
                    },
                })
                ego = env.agent
                x_curr = ts([[ego.position[0], ego.position[1], ego.heading_theta, ego.speed]])
                zeta, sqp_status = mpc.forward(x_curr, params)
                u = zeta[0, 4:6].detach().cpu().numpy()
                h = mpc._barrier.forward(x_curr[:, None, :], mpc.tcon(params["barrier"], 0))[0, 0]
                hmin = float(h[:N_OBS][mask_t[0] > 0.5].min()) if bool((mask_t[0] > 0.5).any()) else float("nan")
                speed = float(ego.speed)
                _, _, terminated, truncated, info = env.step(ctrl_to_action(ego, u))
                if bool(info.get("crash_vehicle", False)):
                    status = "crash"
                elif bool(info.get("arrive_dest", False)):
                    status = "arrive"
                elif bool(info.get("out_of_road", False)):
                    status = "out_of_road"
                elif terminated or truncated:
                    status = "done"

                rows.append(dict(
                    k=k,
                    status=status,
                    sqp=SQPStatus(int(sqp_status[0])).name,
                    x=float(ego.position[0]),
                    y=float(ego.position[1]),
                    v=float(ego.speed),
                    acc=float(u[0]),
                    delta=float(u[1]),
                    hmin=hmin,
                    nobs=int((masks > 0.5).sum()),
                    completion=float(info.get("route_completion", 0.0)),
                    blocked=int(bool(getattr(transitor, "planner", {}).get("blocked", False))),
                    vref0=float(vref[0, 0]),
                    pref_end=float(np.linalg.norm(pref[-1] - pref[0])),
                ))
                if k % 20 == 0 or status != "running":
                    print(
                        f"seed{seed} {planner} {k:03d} {rows[-1]['sqp']:10s} "
                        f"v={ego.speed:5.2f} a={u[0]:+5.2f} hmin={hmin:+6.3f} "
                        f"block={rows[-1]['blocked']} comp={rows[-1]['completion']:.3f} {status}"
                    )
                if status != "running":
                    break
            else:
                status = "timeout"
    finally:
        env.close()

    name = f"seed{seed}_{planner}"
    csv_path = out_dir / f"{name}.csv"
    with csv_path.open("w", newline="") as f:
        writer_csv = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer_csv.writeheader()
        writer_csv.writerows(rows)

    summary = dict(
        name=name,
        seed=seed,
        planner=planner,
        T=T,
        slack=list(slack),
        status=status,
        steps=len(rows),
        crash=status == "crash",
        arrive=status == "arrive",
        out_of_road=status == "out_of_road",
        completion=rows[-1]["completion"],
        min_h=float(np.nanmin([r["hmin"] for r in rows])),
        blocked_steps=int(sum(r["blocked"] for r in rows)),
        csv=str(csv_path),
    )
    (out_dir / f"{name}.json").write_text(json.dumps(summary, indent=2))
    print("SUMMARY", json.dumps(summary))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=203)
    parser.add_argument("--planner", choices=["base", "occ"], default="occ")
    parser.add_argument("--T", type=int, default=15)
    parser.add_argument("--slack", type=float, nargs=2, default=[10.0, 10.0])
    args = parser.parse_args()
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    run_one(args.seed, args.planner, args.T, args.slack, out_dir)


if __name__ == "__main__":
    main()
