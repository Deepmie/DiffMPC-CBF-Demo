from exp.system import MetaDriveDynamic, MetaDriveCost, MetaDriveBarrier
from diffmpc_cbf_cp import DmcfAdad, SystemParams
import numpy as np
import torch


class Monitor(DmcfAdad):

    def _forward(self, *a, **kw):
        ret = super()._forward(*a, **kw)
        self.calls += 1
        return ret


def solver():
    torch.manual_seed(42)
    device, dtype = torch.device("cpu"), torch.float64
    ct = MetaDriveCost(7, 2, 5, 15, 10.0, device, dtype)
    dy = MetaDriveDynamic(7, 2, 15, 2.46894, 1.4166, 0.1, 0.55, 0.001, device, dtype)
    dy.load_state_dict(
        torch.load(
            "../../../log/dy-ctbr-mle/predym/ckpt/pretrain_latest.pt",
            map_location="cpu",
            weights_only=True,
        )["state_dict"])
    dy.requires_grad_(False).eval()
    br = MetaDriveBarrier(7, 2, 5, 15, 2, 4.515, 1.852, 0.001, 0.1, 0.15, device, dtype)
    sol = Monitor(
        7,
        2,
        5,
        15,
        2,
        1,
        ct,
        dy,
        br,
        torch.tensor([-5.0, -np.deg2rad(40.0)], device=device, dtype=dtype),
        torch.tensor([2.8, np.deg2rad(40.0)], device=device, dtype=dtype),
        dynamic_hidden="nouse",
        slack_weight=[1e3, 1e3],
        two_order_mode="reduced",
        correction="active",
        restart_reg=None,
        qp_reg_init=1e-4,
        return_checked_iterate=True,
        qp_retry_scale=100.0,
        qp_objective_scale=10.0,
        device=device,
        dtype=dtype,
    )
    state = torch.load("../../../log/ct-br-mle/ckpt/latest.pt", map_location="cpu", weights_only=True)
    if state["epoch"] != 4:
        raise ValueError("Reproduction requires the epoch-4 checkpoint specified in README.md")
    sol.load_state_dict(state["state_dict"])
    return sol


@torch.no_grad()
def residual(sol, x, params, z):
    sol._bsz = 1
    z = z.reshape(1, 16, -1)
    pm0, pm1, _ = sol._prepare_terms(z, params, (0, 1))
    sol._update_zero_order_term(z, x, pm0["dynamic"], pm0["barrier"])
    sol._update_one_order_term(z, pm1["cost"], pm1["dynamic"], pm1["barrier"])
    d, y, w = sol._solution
    stat = sol._pv[0] + sol._Av[0].T @ y[0] + sol._Gv[0].T @ w[0]
    err = [v.abs().max().item() for v in [sol._bv, (-sol._qv).relu(), stat, w * sol._qv, (-w).relu(), d]]
    sol._bsz = None
    return err
