"""Create a patch for review without changing the user's training sources."""

import difflib
from pathlib import Path

root = Path("../../..")
src = Path("src/diffmpc_cbf")
exp = Path("examples/metadrive-parallel/experiments/dy-ctbr-mle")


def make_diff(path, updated, new=False):
    before = "" if new else (root / path).read_text()
    yield f"diff --git a/{path} b/{path}\n"
    if new:
        yield "new file mode 100644\n"
    for line in difflib.unified_diff(
        before.splitlines(True),
        updated.splitlines(True),
        fromfile="/dev/null" if new else "a/" + str(path),
        tofile="b/" + str(path),
    ):
        yield line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"


def changes():
    yield from make_diff(src / "newton.py", Path("diffmpc_cbf_cp/newton.py").read_text(), True)
    yield from make_diff(src / "dmcf_adad.py", Path("diffmpc_cbf_cp/dmcf_adad.py").read_text())
    system = (
        Path("exp/system.py")
        .read_text()
        .replace("from diffmpc_cbf_cp", "from diffmpc_cbf")
        .replace("from .net import", "from net import")
    )
    yield from make_diff(exp / "system.py", system)
    main = (
        (root / exp / "main.py")
        .read_text()
        .replace(
            "yaw_gain, eps, device, dtype)", "yaw_gain, eps, device, dtype, smooth_control_abs=True)"
        )
        .replace(
            "two_order_mode = 'heading',",
            """two_order_mode = 'reduced',
        correction = 'active',
        qp_objective_scale = 10.0,
        qp_retry_scale = 100.0,
        restart_reg = 0.1,
        return_checked_iterate = True,""",
        )
    )
    yield from make_diff(exp / "main.py", main)


Path("sqp_convergence.patch").write_text("".join(changes()))
