from probe import solver, torch, np
import pandas as pd


@torch.no_grad()
def measure():
    data = pd.read_csv("exp/predy/data/dynamic.csv")
    tau = torch.tensor(data.iloc[:, 2:11].to_numpy(), dtype=torch.float64)
    y = torch.tensor(data.iloc[:, 11:].to_numpy(), dtype=torch.float64)
    indices = []
    for _, d in data.groupby(["label", "env_id"]):
        ix = d.index.to_numpy(copy=True)
        gaps = (tau[ix[1:], :7] - y[ix[:-1]]).abs().amax(1) > 1e-4
        for segment in np.split(ix, np.where(gaps.numpy())[0] + 1):
            if len(segment) >= 15:
                indices.append(np.lib.stride_tricks.sliding_window_view(segment, 15))
    ix = np.concatenate(indices)
    ix = ix[
        (
            (tau[ix, 7] >= -5.00001)
            & (tau[ix, 7] <= 2.80001)
            & (tau[ix, 8].abs() <= np.deg2rad(40.0) + 1e-5)
        )
        .all(1)
        .numpy()
    ]
    for mode in ["base", "smooth"]:
        m = solver(mode)._dynamic
        x = tau[ix[:, 0], :7]
        for j in range(15):
            x = m._define_dynamic_equation(torch.cat([x, tau[ix[:, j], 7:]], 1), {})
        err = x - y[ix[:, -1]]
        d = err[:, :2].norm(dim=1)
        print(
            mode,
            len(d),
            d.mean().item(),
            d.quantile(0.95).item(),
            err[:, 2].sin().atan2(err[:, 2].cos()).rad2deg().abs().mean().item(),
        )


if __name__ == "__main__":
    measure()
