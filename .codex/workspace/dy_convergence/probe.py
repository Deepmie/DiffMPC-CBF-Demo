from exp.system import MetaDriveDynamic, MetaDriveCost, MetaDriveBarrier
from diffmpc_cbf_cp import DmcfAdad, SystemParams
from diffmpc_cbf_cp import SQPStatus
from exp.env import get_config
from exp.env.transitor import EnvTransitor
from metadrive import MetaDriveEnv
import numpy as np, torch, sys, time


class Monitor(DmcfAdad):
    def _forward(self, *a, **kw):
        ret = super()._forward(*a, **kw)
        self.calls += 1
        return ret

    def _check_nlp_kkt(self, eq, ineq, d):
        out = super()._check_nlp_kkt(eq, ineq, d)
        stat = self._pv[0] + self._Av[0].T @ eq[0] + self._Gv[0].T @ ineq[0]
        self.stats = [
            float(v.abs().max())
            for v in (self._bv[0], (-self._qv[0]).relu(), stat, ineq[0] * self._qv[0], d[0])
        ]
        self.statidx = int(stat.abs().argmax()) % self._nv
        return out

    def _line_search(self, *a, **kw):
        res = super()._line_search(*a, **kw)
        self.alpha = float(res[1][0])
        return res


def solver(mode, latest=False, batch=1, dev="cpu"):
    torch.manual_seed(42)
    device, dtype = torch.device(dev), torch.float64
    ct = MetaDriveCost(7, 2, 5, 15, 10.0, device, dtype)
    dy = MetaDriveDynamic(7, 2, 15, 2.46894, 1.4166, 0.1, 0.55, 0.001, device, dtype)
    dy.load_state_dict(
        torch.load(
            "../../../log/dy-ctbr-mle/predym/ckpt/pretrain_latest.pt",
            map_location="cpu",
            weights_only=True,
        )["state_dict"]
    )
    dy.requires_grad_(False).eval()
    br = MetaDriveBarrier(7, 2, 5, 15, 2, 4.515, 1.852, 0.001, 0.1, 0.15, device, dtype)
    dy.smooth_control_abs = "smooth" in mode
    curvature = "reduced" if "newton" in mode else ("none" if mode.endswith("none") else "heading")
    correction = "active" if "active" in mode else ("dynamics" if "soc" in mode else "off")
    sol = Monitor(
        7,
        2,
        5,
        15,
        2,
        batch,
        ct,
        dy,
        br,
        torch.tensor([-5.0, -np.deg2rad(40.0)], device=device, dtype=dtype),
        torch.tensor([2.8, np.deg2rad(40.0)], device=device, dtype=dtype),
        dynamic_hidden="nouse",
        slack_weight=[1e3, 1e3],
        two_order_mode=curvature,
        correction=correction,
        restart_reg=0.1 if "restart" in mode else None,
        qp_reg_init=0.1 if "reg" in mode else 1e-4,
        return_checked_iterate="checked" in mode,
        qp_retry_scale=100.0 if "checked" in mode else None,
        qp_objective_scale=1.0 if mode.endswith("base") else 10.0,
        device=device,
        dtype=dtype,
    )
    if latest:
        sol.load_state_dict(
            torch.load("../../../log/ct-br-mle/ckpt/latest.pt", map_location="cpu", weights_only=True)[
                "state_dict"
            ]
        )

    return sol


def scene(tr, prev):
    ego = tr._ego
    psi = ego.heading_theta
    vx, vy = ego.velocity
    x = torch.tensor(
        [
            [
                *ego.position,
                psi,
                ego.speed,
                -np.sin(psi) * vx + np.cos(psi) * vy,
                ego.body.getAngularVelocity()[2],
                prev,
            ]
        ],
        dtype=torch.float64,
    )

    def z(*s):
        return np.zeros(s, np.float32)

    ref = tr._path_planning(z(16, 2), *[z(16, 1) for _ in range(4)])
    traf = tr._predict_traffic_info(z(16, 3, 2), z(16, 3, 1), z(3), z(3), z(3), np.empty(3, dtype="U80"))
    p = {
        k: (torch.tensor(v[None], dtype=x.dtype), 0)
        for k, v in zip("pref psiref nleft nright vref pvc psivc lenvc widvc maskvc".split(), ref + traf)
    }
    return x, dict(
        cost={k: p[k] for k in ["pref", "psiref", "vref"]}, barrier={k: p[k] for k in p if k != "vref"}
    )


def act(env, a, d):
    ego = env.agent
    return np.clip(
        [
            d / np.deg2rad(ego.max_steering),
            ego.MASS
            * a
            / 4
            * (
                1 / ego.config["max_engine_force"]
                if a >= 0
                else env.config["physics_world_step_size"] / ego.config["max_brake_force"]
            ),
        ],
        -1,
        1,
    ).astype(np.float32)


@torch.no_grad()
def run(mode, seed, steps):
    env = MetaDriveEnv(get_config(5, 203, False))
    try:
        env.reset(seed=seed)
        tr = EnvTransitor(env, 15, 0.1, 10.0, 3, 2.5)
        tr.init_object()
        sol = solver(mode)
        prev = 0.0
        t = time.perf_counter()
        print("step px py v a steer progress status calls eq ineq stat comp stepnorm idx alpha seconds")
        for k in range(steps):
            x, p = scene(tr, prev)
            sol.calls = 0
            cache = sol._zeta_cache.clone()
            y, st = sol(x, SystemParams(p))
            a, prev = y[0, 7:9].tolist()
            _, _, term, trunc, info = env.step(act(env, a, prev))
            print(
                k,
                *("%.5g" % v for v in [x[0, 0], x[0, 1], x[0, 3], a, prev, info["route_completion"]]),
                SQPStatus(st.item()).name,
                sol.calls,
                *("%.3g" % v for v in sol.stats),
                sol.statidx,
                sol.alpha,
                round(time.perf_counter() - t, 2),
                flush=True,
            )
            torch.save((x, p, cache), f"data/{mode}_{seed}_{k}.pt")
            if term or trunc:
                print({k: info[k] for k in ["crash_vehicle", "out_of_road", "arrive_dest"]})
                break
    finally:
        env.close()


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
