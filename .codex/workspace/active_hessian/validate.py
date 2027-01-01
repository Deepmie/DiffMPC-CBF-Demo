"""Independent matrix checks at reconstructed points with nonzero multipliers."""
import torch
from compare import setup, SystemParams
from sensitivity import samples
from sensitivity import evaluate, ix, n, ny


def lagrangian(zv, s, pm, y, mu):
    # Differentiate the scalar multistage expression directly, including the
    # full HOCBF matrix. All omitted terms are affine in the decision variables.
    z = zv.new_zeros(304).scatter(0, ix, zv).view(1, 16, 19)
    J = s._cost.get_cost(z[:, :, :9], s._tcon(pm['cost'], 'full')).sum()
    d = s._dynamic(z[:, :15, :9], s._tcon(pm['dynamic']))
    h = s._barrier(z[:, :, :7], s._tcon(pm['barrier'], 'full'))
    high = (s._brwt @ h.mT.unsqueeze(-1)).squeeze(-1).mT
    low = h[:, 1] - (1 - s._gamma[:, 0, :, 0]) * h[:, 0]
    return (J + 500 * (z[:, :, 9:]**2).sum() + (d * y.reshape(1, 16, 7)[:, 1:]).sum() -
            (high * mu[:14, :5]).sum() - (low * mu[0, 5:10]).sum())


@torch.no_grad()
def validate(seed, frame, warm, full):
    s, x, p = setup(seed, frame, warm, 'reduced')
    s._bsz = 1
    s._zeta.copy_(s._zeta_cache)
    pm = SystemParams(p)
    s._reconstruct(x, pm)
    pm = s._perception(s._zeta[:, :, :9], pm)
    s._reconstruct_slack(pm)
    active = torch.ones_like(s._qv[0], dtype=torch.bool)
    w = torch.cat([s._zetav[0, ix], torch.randn_like(s._bv[0]), torch.rand_like(s._qv[0])])
    _, _, H, z = evaluate(s, x, pm, w, active)
    t = torch.arange(16)
    actual_cost = s._cost.get_cost(z[:, :, :9], s._tcon(pm['cost'], 'full'), order=2)
    diff = actual_cost[0, :, 0] - s._Q[0, t, :9, t, :9]
    diff[-1, 7:, 7:] = 0  # numerical dummy terminal controls
    gn_err = diff.abs().max().item()
    full_err = reduced_err = 0.
    if full:

        def L(v):
            return lagrangian(v, s, pm, w[n:n + ny], w[n + ny:].reshape(15, -1))

        raw = torch.autograd.functional.hessian(L, w[:n], vectorize=True)
        full_err = (raw - H).abs().max().item()
        s.fast = False
        _, _, two = s._prepare_terms(z, pm, (2,))
        ref = s._update_two_order_term(z, two['cost'], two['dynamic'], two['barrier'],
                                       s._dveq, s._dvneq)
        reduced_err = (ref - s.polished_reduced).abs().max().item()
    return gn_err, full_err, reduced_err


if __name__ == '__main__':
    errors = [
        validate(seed, k, warm, seed == 203) for seed, k, warm in samples()
    ]
    print('Max error J.T @ W @ J on 45 inputs, full Lagrangian and reduced Hessian on 6 inputs')
    print(*map(max, zip(*errors)))
    assert max(max(e) for e in errors) < 1e-9
