from batch_check import *


def check(dev):
    d = torch.load("data/idm_206.pt", weights_only=True)
    k, x, p = next(r for r in d if r[0] == 135)
    first = next(cases())
    x0, params = build([first, (206, k, x, p, None)], dev)
    sol = solver("smoothnewtonactivesoccheckedrestart", batch=2, dev=dev)
    sol.calls = 0
    z, status = sol(x0, params)
    print(dev, status.tolist(), sol.restarted.tolist(), sol.calls, z[:, 7:9].tolist(), flush=True)
    assert status.eq(1).all()
    assert not sol.restarted[0]
    torch.testing.assert_close(z.detach(), sol._zeta.flatten(1))
    single = solver("smoothnewtonactivesocchecked", dev=dev)
    single.calls = 0
    with torch.no_grad():
        single_z, ss = single(*build([first], dev))
        assert ss.item() == 1
        torch.testing.assert_close(z[:1, 7:9], single_z[:, 7:9], atol=1.0e-6, rtol=1.0e-6)
    z[:, 7:9].sum().backward()
    assert all(torch.isfinite(v.grad).all() for v in sol.parameters() if v.requires_grad)
    print("finite gradients, checked forward, first control matches single sample")


if __name__ == "__main__":
    check(sys.argv[1])
