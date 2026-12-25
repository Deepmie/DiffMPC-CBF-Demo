"""Compare episode length after ellipse / slack changes."""
from __future__ import annotations

import json
import sys
from math import pi
from pathlib import Path

import numpy as np
import torch
from metadrive.envs import MetaDriveEnv

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
REPO = WORKSPACE.parent.parent
sys.path.insert(0, str(WORKSPACE))
sys.path.insert(0, str(HERE))

from diffmpc_cbf_cp import DmcfAdo, SQPStatus, SystemParams
from env import EnvTransitor, get_config
from system import MetaDriveBarrier, MetaDriveCost, MetaDriveDynamic


DELTA_T = 0.1
T = 15
VREF = 10.0
AREF = 2.5
N_OBS = 3
NB = 5
SEED = 203
MAX_STEPS = 200
CKPT = REPO / "log/ct-br-spe/ckpt/epoch_199.pt"


def ctrl_to_action(ego, control):
    acc, delta = float(control[0]), float(control[1])
    mass = ego.MASS
    f_engine = float(ego.config["max_engine_force"])
    f_brake = float(ego.config["max_brake_force"])
    s_max = np.deg2rad(float(ego.max_steering))
    steer = np.clip(delta / s_max, -1.0, 1.0)
    if acc >= 0.0:
        throttle = np.clip(mass * acc / (4.0 * f_engine), 0.0, 1.0)
    else:
        throttle = np.clip(mass * acc * 0.02 / (4.0 * f_brake), -1.0, 0.0)
    return np.array([steer, throttle], dtype=np.float32)


def set_ellipse_mode(mode: str) -> None:
    import math
    import system as system_mod
    if mode == "inscribed":
        system_mod.math.sqrt = lambda _: 1.0  # circ becomes 1
    elif mode == "circumscribed":
        system_mod.math.sqrt = math.sqrt
    else:
        raise ValueError(mode)


def build_mpc(slack, load_ckpt: bool):
    device = torch.device("cuda", 0)
    dtype = torch.float64
    cost = MetaDriveCost(4, 2, NB, T, VREF, device, dtype)
    dynamic = MetaDriveDynamic(4, 2, T, 2.46894, 1.4166, DELTA_T, 0.55, 1e-3, device, dtype)
    barrier = MetaDriveBarrier(4, 2, NB, T, 2, 4.515, 1.852, 1e-3, DELTA_T, device, dtype)
    umin = torch.tensor([-5.0, -40.0 * pi / 180.0], device=device, dtype=dtype)
    umax = torch.tensor([2.8, 40.0 * pi / 180.0], device=device, dtype=dtype)
    mpc = DmcfAdo(
        4, 2, NB, T, 2, 1, cost, dynamic, barrier, umin, umax,
        slack_weight=list(slack), two_order_mode="heading", device=device, dtype=dtype,
    )
    dynamic.requires_grad_(False)
    if load_ckpt:
        ckpt = torch.load(CKPT, map_location="cpu", weights_only=True)
        mpc.load_state_dict(ckpt["state_dict"])
    mpc.eval()
    return mpc


def run(name, ellipse, slack, load_ckpt):
    set_ellipse_mode(ellipse)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    env = MetaDriveEnv(get_config(1, SEED, False))
    transitor = EnvTransitor(env, T, DELTA_T, VREF, N_OBS, AREF)
    mpc = build_mpc(slack, load_ckpt)
    status = "running"
    info = {}
    last = {}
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
                pref, psiref, nleft, nright, vref = transitor._path_planning(pref, psiref, nleft, nright, vref)
                poses, headings, lengths, widths, masks = transitor._predict_traffic_info(
                    poses, headings, lengths, widths, masks, vids
                )

                def ts(a):
                    return mpc._tensor(np.asarray(a))

                prefs, psirefs = ts(pref[None]), ts(psiref[None])
                nlefts, nrights, vrefs = ts(nleft[None]), ts(nright[None]), ts(vref[None])
                params = SystemParams({
                    "cost": {"pref": (prefs, 0), "psiref": (psirefs, 0), "vref": (vrefs, 0)},
                    "barrier": {
                        "pvc": (ts(poses[None]), 0),
                        "psivc": (ts(headings[None]), 0),
                        "lenvc": (ts(lengths[None]), 0),
                        "widvc": (ts(widths[None]), 0),
                        "maskvc": (ts(masks[None]), 0),
                        "pref": (prefs, 0),
                        "psiref": (psirefs, 0),
                        "nleft": (nlefts, 0),
                        "nright": (nrights, 0),
                    },
                })
                ego = env.agent
                x = ts([[ego.position[0], ego.position[1], ego.heading_theta, ego.speed]])
                zeta, sqp = mpc.forward(x, params)
                u = zeta[0, 4:6].detach().cpu().numpy()
                h = mpc._barrier.forward(x[:, None, :], mpc.tcon(params["barrier"], 0))[0, 0]
                _, _, terminated, truncated, info = env.step(ctrl_to_action(ego, u))
                if info.get("crash_vehicle"):
                    status = "crash"
                elif info.get("arrive_dest"):
                    status = "arrive"
                elif info.get("out_of_road"):
                    status = "out_of_road"
                elif terminated or truncated:
                    status = "done"
                last = dict(
                    k=k,
                    status=status,
                    sqp=SQPStatus(int(sqp[0])).name,
                    v=float(ego.speed),
                    acc=float(u[0]),
                    h_left=float(h[3]),
                    h_right=float(h[4]),
                    h_veh=float(h[:3].min()),
                    completion=float(info.get("route_completion", 0.0)),
                )
                if k % 20 == 0 or status != "running":
                    print(name, last)
                if status != "running":
                    break
            else:
                status = "timeout"
                last["status"] = status
    finally:
        env.close()
    out = dict(name=name, ellipse=ellipse, slack=list(slack), load_ckpt=load_ckpt, **last, steps=last.get("k", -1) + 1)
    print("SUMMARY", json.dumps(out))
    return out


if __name__ == "__main__":
    results = []
    jobs = [
        ("ckpt_inscribed_s10", "inscribed", (10.0, 10.0), True),
        ("ckpt_circ_s10", "circumscribed", (10.0, 10.0), True),
        ("ckpt_circ_s1e3", "circumscribed", (1e3, 1e3), True),
        ("ckpt_circ_sinf", "circumscribed", (float("inf"), float("inf")), True),
        ("init_circ_s1e3", "circumscribed", (1e3, 1e3), False),
    ]
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    for job in jobs:
        results.append(run(*job))
        (out_dir / "compare.json").write_text(json.dumps(results, indent=2))
