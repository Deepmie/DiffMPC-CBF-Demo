"""Roundabout closed-loop tests with randomly initialized weights."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from math import pi
from pathlib import Path

import cv2
import numpy as np
import torch
from metadrive.envs import MetaDriveEnv

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
sys.path.insert(0, str(WORKSPACE))
sys.path.insert(0, str(HERE))

from diffmpc_cbf_cp import DmcfAdo, SQPStatus, SystemParams
from env import EnvTransitor, get_config, render_kwargs
from system import MetaDriveBarrier, MetaDriveCost, MetaDriveDynamic


DELTA_T = 5 * 0.02
VREF = 10.0
AREF = 2.5
N_OBS = 3
NB = N_OBS + 2
SEED = 203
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


def world_to_screen(env, xy):
    renderer = env.top_down_renderer
    canvas = renderer._frame_canvas
    field = renderer.screen_canvas.get_size()
    if renderer.center_on_map:
        origin = (canvas.get_size()[0] / 2, canvas.get_size()[1] / 2)
    else:
        cam = renderer.position or renderer.current_track_agent.position
        origin = canvas.pos2pix(*cam)
    off = (origin[0] - field[0] / 2, origin[1] - field[1] / 2)
    px, py = canvas.pos2pix(float(xy[0]), float(xy[1]))
    return int(px - off[0]), int(py - off[1]), float(canvas.pix(1.0))


def draw_ellipse(img, env, pose, length, width, color):
    cx, cy, ppm = world_to_screen(env, pose[:2])
    a = math.sqrt(2.0) * 0.5 * length * ppm
    b = math.sqrt(2.0) * 0.5 * width * ppm
    # MetaDrive top-down y axis points downward, so heading flips sign.
    angle = -math.degrees(pose[2])
    cv2.ellipse(
        img,
        (cx, cy),
        (max(int(round(a)), 1), max(int(round(b)), 1)),
        angle,
        0,
        360,
        color,
        2,
        cv2.LINE_AA,
    )


def render_frame(env, transitor, hud: dict) -> np.ndarray:
    frame = env.render(**render_kwargs)
    img = np.ascontiguousarray(frame)
    ego = env.agent
    draw_ellipse(
        img,
        env,
        (float(ego.position[0]), float(ego.position[1]), float(ego.heading_theta)),
        float(ego.LENGTH),
        float(ego.WIDTH),
        (0, 220, 255),
    )
    for veh in getattr(transitor, "_traffic", [])[:N_OBS]:
        draw_ellipse(
            img,
            env,
            (float(veh.position[0]), float(veh.position[1]), float(veh.heading_theta)),
            float(veh.LENGTH),
            float(veh.WIDTH),
            (80, 80, 255),
        )
    lines = [
        f"{hud['name']}  k={hud['k']:03d}  {hud['status']}",
        f"T={hud['T']}  slack={hud['slack']}  init weights",
        f"v={hud['speed']:.2f}  a={hud['acc']:+.2f}  hmin={hud['hmin']:+.3f}",
    ]
    y = 24
    for line in lines:
        cv2.putText(img, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 2, cv2.LINE_AA)
        y += 22
    return img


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


def open_writer(path: Path, fps: float, size: tuple[int, int]):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"cannot open video writer for {path}")
    return writer


def run_one(name: str, T: int, slack, out_dir: Path, save_video: bool = True) -> dict:
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda", 0)
    dtype = torch.float64
    env = MetaDriveEnv(get_config(1, SEED, False))
    transitor = EnvTransitor(env, T, DELTA_T, VREF, N_OBS, AREF)
    mpc = build_mpc(T, slack, device, dtype)
    rows = []
    writer = None
    video_path = out_dir / f"{name}.mp4"
    status = "running"
    info = {}
    try:
        env.reset(seed=SEED)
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
                pref, psiref, nleft, nright, vref = transitor._path_planning(
                    pref, psiref, nleft, nright, vref
                )
                poses, headings, lengths, widths, masks = transitor._predict_traffic_info(
                    poses, headings, lengths, widths, masks, vids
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

                hud = dict(
                    name=name, T=T, slack=list(slack), k=k, status=status,
                    speed=speed, acc=float(u[0]), hmin=hmin,
                )
                if save_video:
                    frame = render_frame(env, transitor, hud)
                    if writer is None:
                        writer = open_writer(video_path, 10.0, (frame.shape[1], frame.shape[0]))
                    writer.write(frame)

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
                ))
                if k % 20 == 0 or status != "running":
                    print(
                        f"{name} {k:03d} {rows[-1]['sqp']:10s} v={ego.speed:5.2f} "
                        f"a={u[0]:+5.2f} hmin={hmin:+6.3f} nobs={rows[-1]['nobs']} "
                        f"comp={rows[-1]['completion']:.3f} {status}"
                    )
                if status != "running":
                    break
            else:
                status = "timeout"
    finally:
        if writer is not None:
            writer.release()
        env.close()

    csv_path = out_dir / f"{name}.csv"
    with csv_path.open("w", newline="") as f:
        writer_csv = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer_csv.writeheader()
        writer_csv.writerows(rows)

    summary = dict(
        name=name,
        T=T,
        slack=list(slack),
        status=status,
        steps=len(rows),
        crash=status == "crash",
        arrive=status == "arrive",
        out_of_road=status == "out_of_road",
        safe_arrive=status == "arrive",
        completion=rows[-1]["completion"],
        min_h=float(np.nanmin([r["hmin"] for r in rows])),
        sqp_converge=sum(r["sqp"] == "CONVERGED" for r in rows) / max(len(rows), 1),
        video=str(video_path) if save_video else None,
        csv=str(csv_path),
    )
    (out_dir / f"{name}.json").write_text(json.dumps(summary, indent=2))
    print("SUMMARY", json.dumps(summary))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--T", type=int, required=True)
    parser.add_argument("--slack", type=float, nargs=2, required=True)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    run_one(args.name, args.T, args.slack, out_dir, save_video=not args.no_video)


if __name__ == "__main__":
    main()
