"""Straight-lane closed loop: ego tries to pass a stationary vehicle."""
from __future__ import annotations

import csv
import math
import sys
from math import pi
from pathlib import Path

import cv2
import numpy as np
import torch
from metadrive.component.map.base_map import BaseMap
from metadrive.component.vehicle.vehicle_type import DefaultVehicle
from metadrive.envs import MetaDriveEnv

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
REPO = WORKSPACE.parent.parent
sys.path.insert(0, str(WORKSPACE))
sys.path.insert(0, str(HERE))

from diffmpc_cbf_cp import DmcfAdo, SQPStatus, SystemParams
from system import MetaDriveBarrier, MetaDriveCost, MetaDriveDynamic
from transitor import EnvTransitor


DELTA_T = 5 * 0.02
T = 15
VREF = 10.0
AREF = 2.5
N_OBS = 3
NB = N_OBS + 2
MAX_STEPS = 360
GAP0 = 30.0
CKPT = REPO / "log/ct-br-spe/ckpt/epoch_199.pt"
VIDEO_PATH = HERE / "straight_line.mp4"
LOG_PATH = HERE / "rollout.csv"


def make_env() -> MetaDriveEnv:
    config = dict(
        num_scenarios=1,
        start_seed=0,
        traffic_density=0.0,
        traffic_mode="basic",
        random_lane_width=False,
        random_lane_num=False,
        random_spawn_lane_index=False,
        discrete_action=False,
        use_render=False,
        crash_vehicle_done=False,
        crash_object_done=False,
        out_of_road_done=False,
        horizon=MAX_STEPS + 5,
        map_config={
            BaseMap.GENERATE_TYPE: BaseMap.BLOCK_SEQUENCE,
            BaseMap.GENERATE_CONFIG: "S" * 12,
            BaseMap.LANE_NUM: 1,
            BaseMap.LANE_WIDTH: 3.5,
        },
    )
    return MetaDriveEnv(config)


def advance_along_route(env: MetaDriveEnv, distance: float):
    ego = env.agent
    lane = ego.lane
    s, _ = lane.local_coordinates(ego.position)
    ckpts = ego.navigation.checkpoints
    left = float(distance)
    cur_lane, cur_s = lane, float(s)
    while left > 1e-9:
        remain = cur_lane.length - cur_s
        if left <= remain:
            cur_s += left
            left = 0.0
            break
        left -= remain
        advanced = False
        for i in range(len(ckpts) - 2):
            if ckpts[i] == cur_lane.index[0] and ckpts[i + 1] == cur_lane.index[1]:
                lanes = env.engine.current_map.road_network.graph[ckpts[i + 1]][ckpts[i + 2]]
                cur_lane = lanes[min(cur_lane.index[-1], len(lanes) - 1)]
                cur_s = 0.0
                advanced = True
                break
        if not advanced:
            raise RuntimeError("failed to place the stationary vehicle on the route")
    pos = np.asarray(cur_lane.position(cur_s, 0.0), dtype=float)
    heading = float(cur_lane.heading_theta_at(cur_s))
    return pos, heading, cur_lane


def hold_still(vehicle, position, heading) -> None:
    vehicle.set_position([float(position[0]), float(position[1])])
    vehicle.set_heading_theta(float(heading))
    vehicle.set_velocity([0.0, 0.0])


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


def rectangle_corners(x, y, heading, length, width) -> np.ndarray:
    c, s = math.cos(heading), math.sin(heading)
    hl, hw = 0.5 * length, 0.5 * width
    local = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]], dtype=float)
    rot = np.array([[c, -s], [s, c]])
    return local @ rot.T + np.array([x, y])


def separating_gap(ego_pose, obs_pose, ego_lw, obs_lw) -> float:
    axes = []
    for heading in (ego_pose[2], obs_pose[2]):
        axes.append(np.array([math.cos(heading), math.sin(heading)]))
        axes.append(np.array([-math.sin(heading), math.cos(heading)]))
    delta = np.array([obs_pose[0] - ego_pose[0], obs_pose[1] - ego_pose[1]])
    gaps = []
    for axis in axes:
        proj = abs(float(axis @ delta))
        radius = (
            abs(axis[0] * math.cos(ego_pose[2]) + axis[1] * math.sin(ego_pose[2])) * 0.5 * ego_lw[0]
            + abs(-axis[0] * math.sin(ego_pose[2]) + axis[1] * math.cos(ego_pose[2])) * 0.5 * ego_lw[1]
            + abs(axis[0] * math.cos(obs_pose[2]) + axis[1] * math.sin(obs_pose[2])) * 0.5 * obs_lw[0]
            + abs(-axis[0] * math.sin(obs_pose[2]) + axis[1] * math.cos(obs_pose[2])) * 0.5 * obs_lw[1]
        )
        gaps.append(proj - radius)
    return float(max(gaps))


def circumscribed_axes(length: float, width: float) -> tuple[float, float]:
    scale = math.sqrt(2.0)
    return scale * 0.5 * length, scale * 0.5 * width


class SceneRenderer:
    def __init__(self, width=1280, height=720, px_per_m=16.0):
        self.width = width
        self.height = height
        self.px_per_m = px_per_m

    def world_to_pix(self, xy, cam) -> tuple[int, int]:
        x = int(round(self.width * 0.38 + (xy[0] - cam[0]) * self.px_per_m))
        y = int(round(self.height * 0.55 - (xy[1] - cam[1]) * self.px_per_m))
        return x, y

    def draw_poly(self, img, pts, cam, color, thickness=2, fill=None):
        pix = np.array([self.world_to_pix(p, cam) for p in pts], dtype=np.int32)
        if fill is not None:
            cv2.fillPoly(img, [pix], fill, lineType=cv2.LINE_AA)
        cv2.polylines(img, [pix], True, color, thickness, lineType=cv2.LINE_AA)

    def draw_ellipse(self, img, pose, length, width, cam, color):
        a, b = circumscribed_axes(length, width)
        ts = np.linspace(0.0, 2.0 * math.pi, 80, endpoint=False)
        c, s = math.cos(pose[2]), math.sin(pose[2])
        local = np.stack([a * np.cos(ts), b * np.sin(ts)], axis=1)
        rot = np.array([[c, -s], [s, c]])
        world = local @ rot.T + np.array([pose[0], pose[1]])
        pix = np.array([self.world_to_pix(p, cam) for p in world], dtype=np.int32)
        cv2.polylines(img, [pix], True, color, 2, lineType=cv2.LINE_AA)

    def render(self, ego, obs, dest_x, hud: dict) -> np.ndarray:
        img = np.full((self.height, self.width, 3), 34, dtype=np.uint8)
        cam = np.array([float(ego.position[0]) + 8.0, 0.0])
        lane_w = 3.5
        road_half = 0.5 * lane_w + 1.2
        x0, x1 = cam[0] - 30.0, cam[0] + 50.0
        road = np.array([[x0, road_half], [x1, road_half], [x1, -road_half], [x0, -road_half]])
        self.draw_poly(img, road, cam, (70, 70, 70), 1, fill=(58, 58, 58))
        lane = np.array([[x0, 0.5 * lane_w], [x1, 0.5 * lane_w], [x1, -0.5 * lane_w], [x0, -0.5 * lane_w]])
        self.draw_poly(img, lane, cam, (210, 210, 210), 2)
        # dashed center line
        x = math.floor(x0)
        while x < x1:
            p1 = self.world_to_pix((x, 0.0), cam)
            p2 = self.world_to_pix((min(x + 2.0, x1), 0.0), cam)
            cv2.line(img, p1, p2, (180, 180, 80), 1, cv2.LINE_AA)
            x += 4.0
        dest = self.world_to_pix((dest_x, 0.0), cam)
        cv2.drawMarker(img, dest, (80, 220, 80), cv2.MARKER_TILTED_CROSS, 18, 2)

        vehicles = [
            (ego, (40, 170, 255), (0, 220, 255), "ego"),
            (obs, (40, 40, 220), (80, 80, 255), "static"),
        ]
        for veh, body_color, ell_color, name in vehicles:
            pose = (float(veh.position[0]), float(veh.position[1]), float(veh.heading_theta))
            corners = rectangle_corners(*pose, float(veh.LENGTH), float(veh.WIDTH))
            self.draw_poly(img, corners, cam, body_color, 2, fill=body_color)
            self.draw_ellipse(img, pose, float(veh.LENGTH), float(veh.WIDTH), cam, ell_color)
            px, py = self.world_to_pix(pose[:2], cam)
            cv2.putText(img, name, (px - 18, py - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)

        lines = [
            f"k={hud['k']:03d}  t={hud['t']:.1f}s  status={hud['status']}",
            f"ego v={hud['speed']:.2f} m/s   a={hud['acc']:+.2f}  delta={hud['steer']*180/pi:+.1f} deg",
            f"CBF h={hud['h']:+.3f}   rect gap={hud['gap']:+.3f} m   dist={hud['dist']:.2f} m",
            "ellipses: circumscribed  a=sqrt(2)*L/2, b=sqrt(2)*W/2",
        ]
        y = 28
        for line in lines:
            cv2.putText(img, line, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 235, 235), 1, cv2.LINE_AA)
            y += 26
        return img


def build_mpc(device, dtype):
    cost = MetaDriveCost(4, 2, NB, T, VREF, device, dtype)
    dynamic = MetaDriveDynamic(4, 2, T, 2.46894, 1.4166, DELTA_T, 0.55, 1e-3, device, dtype)
    barrier = MetaDriveBarrier(4, 2, NB, T, 2, 4.515, 1.852, 1e-3, DELTA_T, device, dtype)
    umin = torch.tensor([-5.0, -40.0 * pi / 180.0], device=device, dtype=dtype)
    umax = torch.tensor([2.8, 40.0 * pi / 180.0], device=device, dtype=dtype)
    mpc = DmcfAdo(
        4, 2, NB, T, 2, 1, cost, dynamic, barrier, umin, umax,
        two_order_mode="heading", device=device, dtype=dtype,
    )
    dynamic.requires_grad_(False)
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=True)
    mpc.load_state_dict(ckpt["state_dict"])
    mpc.eval()
    return mpc


def tensorize(mpc, *arrays):
    return [mpc._tensor(np.asarray(a)) for a in arrays]


def open_writer(path: Path, fps: float, size: tuple[int, int]):
    for fourcc_name, suffix in (("mp4v", ".mp4"), ("MJPG", ".avi")):
        out = path.with_suffix(suffix)
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*fourcc_name), fps, size)
        if writer.isOpened():
            return writer, out
        writer.release()
    raise RuntimeError("failed to open a video writer")


def main():
    np.random.seed(0)
    torch.manual_seed(0)
    device = torch.device("cuda", 0)
    dtype = torch.float64
    env = make_env()
    renderer = SceneRenderer()
    rows = []
    writer = None
    video_path = VIDEO_PATH
    try:
        env.reset(seed=0)
        ego = env.agent
        ego.set_velocity([VREF, 0.0])
        obs_pos, obs_heading, _ = advance_along_route(env, GAP0)
        obs = env.engine.traffic_manager.spawn_object(
            DefaultVehicle,
            vehicle_config=dict(),
            position=[float(obs_pos[0]), float(obs_pos[1])],
            heading=float(obs_heading),
        )
        hold_still(obs, obs_pos, obs_heading)
        transitor = EnvTransitor(env, T, DELTA_T, VREF, N_OBS, AREF)
        transitor.init_object()
        dest_lane = env.engine.current_map.road_network.graph[
            ego.navigation.checkpoints[-2]
        ][ego.navigation.checkpoints[-1]][0]
        dest_x = float(dest_lane.position(dest_lane.length, 0.0)[0])

        mpc = build_mpc(device, dtype)
        mpc.reset()
        writer, video_path = open_writer(VIDEO_PATH, fps=10.0, size=(renderer.width, renderer.height))

        status = "running"
        last_u = np.zeros(2)
        with torch.no_grad():
            for k in range(MAX_STEPS):
                hold_still(obs, obs_pos, obs_heading)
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
                prefs, psirefs, nlefts, nrights, vrefs, pose_t, head_t, len_t, wid_t, mask_t = tensorize(
                    mpc,
                    pref[None],
                    psiref[None],
                    nleft[None],
                    nright[None],
                    vref[None],
                    poses[None],
                    headings[None],
                    lengths[None],
                    widths[None],
                    masks[None],
                )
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
                x_curr = mpc._tensor(np.array([[
                    ego.position[0], ego.position[1], ego.heading_theta, ego.speed
                ]]))
                zeta, sqp_status = mpc.forward(x_curr, params)
                u = zeta[0, 4:6].detach().cpu().numpy()
                last_u = u
                h = float(
                    mpc._barrier.forward(
                        x_curr[:, None, :],
                        mpc.tcon(params["barrier"], 0),
                    )[0, 0, 0]
                )
                ego_pose = [float(ego.position[0]), float(ego.position[1]), float(ego.heading_theta)]
                obs_pose = [float(obs.position[0]), float(obs.position[1]), float(obs.heading_theta)]
                gap = separating_gap(
                    ego_pose, obs_pose,
                    (float(ego.LENGTH), float(ego.WIDTH)),
                    (float(obs.LENGTH), float(obs.WIDTH)),
                )
                dist = float(np.linalg.norm(np.asarray(obs.position) - np.asarray(ego.position)))
                hud = dict(
                    k=k, t=k * DELTA_T, status=status, speed=float(ego.speed),
                    acc=float(u[0]), steer=float(u[1]), h=h, gap=gap, dist=dist,
                )
                frame = renderer.render(ego, obs, dest_x, hud)
                writer.write(frame)
                rows.append(dict(
                    k=k, status=status, sqp=SQPStatus(int(sqp_status[0])).name,
                    x=ego_pose[0], y=ego_pose[1], psi=ego_pose[2], v=float(ego.speed),
                    acc=float(u[0]), delta=float(u[1]), h=h, gap=gap, dist=dist,
                    mask=float(masks[0]),
                ))
                print(
                    f"{k:03d} {rows[-1]['sqp']:10s} v={ego.speed:5.2f} a={u[0]:+5.2f} "
                    f"h={h:+6.3f} gap={gap:+6.3f} dist={dist:5.2f} {status}"
                )

                action = ctrl_to_action(ego, u)
                _, _, _, _, info = env.step(action)
                hold_still(obs, obs_pos, obs_heading)

                if bool(info.get("crash_vehicle", False) or ego.crash_vehicle):
                    status = "crash"
                elif bool(info.get("arrive_dest", False)):
                    status = "arrive"
                elif bool(info.get("out_of_road", False)):
                    status = "out_of_road"

                if status != "running":
                    crash_pose = [float(ego.position[0]), float(ego.position[1]), float(ego.heading_theta)]
                    crash_gap = separating_gap(
                        crash_pose, obs_pose,
                        (float(ego.LENGTH), float(ego.WIDTH)),
                        (float(obs.LENGTH), float(obs.WIDTH)),
                    )
                    crash_h = float(
                        mpc._barrier.forward(
                            mpc._tensor(np.array([[crash_pose[0], crash_pose[1], crash_pose[2], ego.speed]]))[:, None, :],
                            mpc.tcon(params["barrier"], 0),
                        )[0, 0, 0]
                    )
                    hud = dict(
                        k=k + 1, t=(k + 1) * DELTA_T, status=status, speed=float(ego.speed),
                        acc=float(u[0]), steer=float(u[1]), h=crash_h, gap=crash_gap,
                        dist=float(np.linalg.norm(np.asarray(obs.position) - np.asarray(ego.position))),
                    )
                    frame = renderer.render(ego, obs, dest_x, hud)
                    for _ in range(12):
                        writer.write(frame)
                    break
            else:
                status = "timeout"
                hud["status"] = status
                frame = renderer.render(ego, obs, dest_x, hud)
                for _ in range(12):
                    writer.write(frame)
    finally:
        if writer is not None:
            writer.release()
        env.close()

    with LOG_PATH.open("w", newline="") as f:
        csv_writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        csv_writer.writeheader()
        csv_writer.writerows(rows)
    print("saved", video_path)
    print("saved", LOG_PATH)
    print("final", rows[-1])


if __name__ == "__main__":
    main()
