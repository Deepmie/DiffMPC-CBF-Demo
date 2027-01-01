我建议第一版直接在你当前的 `DmcfAdad` 中实现 **Exact Hessian IFT**，保留现有的前向 SQP，单独重写反向传播部分。

第一版优先保证数学正确性，暂时接受以下开销：

- 每个样本独立构建稠密 KKT 矩阵。
- 使用 `torch.linalg.solve` 求解伴随系统。
- 使用自动微分构建精确 Lagrangian Hessian。
- 暂时不进行活跃集精化、矩阵降维优化和批量并行求解。

下面直接展示需要修改的代码，不改动你的工作区。本次代码依据前面读到的当前实现编写，尚未实际运行验证。

---

# 1. 数学原理

按照你当前 `DmcfAdad` 的符号约定，原始 NLP 为

\[
\begin{aligned}
\min_z \quad &f(z,\theta)\\
\text{s.t.}\quad &g(z,\theta)=0\\
&h(z,\theta)\leq 0
\end{aligned}
\]

定义 Lagrangian：

\[
\mathcal L(z,\lambda,\mu,\theta)
=f(z,\theta)+\lambda^\top g(z,\theta)
+\mu^\top h(z,\theta).
\]

取活跃不等式集合 \(\mathcal A\)，构造 KKT 残差：

\[
F(w,\theta)=
\begin{bmatrix}
\nabla_z\mathcal L\\
g(z,\theta)\\
h_{\mathcal A}(z,\theta)
\end{bmatrix},
\qquad
w=
\begin{bmatrix}
z\\
\lambda\\
\mu_{\mathcal A}
\end{bmatrix}.
\]

其关于 \(w\) 的 Jacobian 为：

\[
\boxed{
K=
\begin{bmatrix}
\nabla^2_{zz}\mathcal L&A^\top&G_{\mathcal A}^\top\\
A&0&0\\
G_{\mathcal A}&0&0
\end{bmatrix}
}
\]

这里最关键的是：

\[
\boxed{
\nabla^2_{zz}\mathcal L
=
\nabla^2_{zz}f
+\sum_i\lambda_i\nabla^2_{zz}g_i
+\sum_i\mu_i\nabla^2_{zz}h_i
}
\]

不进行特征值截断，不加入 `qp_regs`，也不进行 `0.98/0.02` 的曲率分配。

假设外层训练损失为 \(J\)，反向传播只需要求解一次伴随系统：

\[
K^\top v=
\begin{bmatrix}
\nabla_z J\\
0\\
0
\end{bmatrix}.
\]

最终梯度为

\[
\boxed{
\frac{\partial J}{\partial\theta}
=
-v^\top\frac{\partial F}{\partial\theta}
}
\]

其中最后一步可以完全交给 PyTorch 自动微分。

---

# 2. 新增 `ExactImplicitStep`

建议放到 `src/diffmpc_cbf/base/batched_qp.py`，与你现有的 `ImplicitStep` 并列。

```python
class ExactImplicitStep(torch.autograd.Function):
    """
    Exact-Hessian implicit differentiation of an active-set NLP.

    Single sample version.

    Inputs:
        z: (nz,)
            Converged primal variables.
        residual: (nz + nc,)
            Differentiable KKT residual F(w*, theta).
        K: (nz + nc, nz + nc)
            Detached exact KKT matrix.

    Output:
        z: (nz,)
            Unchanged primal solution.
    """

    @staticmethod
    def forward(ctx, z: Tensor, residual: Tensor, K: Tensor):
        ctx.save_for_backward(K.detach())
        ctx.nz = z.numel()

        return z.clone()

    @staticmethod
    def backward(ctx, grad_z: Tensor):
        K, = ctx.saved_tensors
        nz = ctx.nz

        # RHS = [dJ/dz, 0, 0]
        rhs = grad_z.new_zeros(K.shape[0])
        rhs[:nz] = grad_z

        # K^T v = RHS
        adjoint = torch.linalg.solve(
            K.mT,
            rhs.unsqueeze(-1),
        ).squeeze(-1)

        if not torch.isfinite(adjoint).all():
            raise RuntimeError(
                "Non-finite adjoint in ExactImplicitStep."
            )

        # dJ/dtheta = -v^T dF/dtheta
        return None, -adjoint, None
```

然后在 `dmcf_adad.py` 中修改导入：

```python
from .base.batched_qp import (
    solve_qp,
    ImplicitStep,
    ExactImplicitStep,
)
```

这里有一个非常重要的设计：

```python
return None, -adjoint, None
```

三个返回值分别对应：

| 输入 | 返回梯度 | 原因 |
|---|---|---|
| `z` | `None` | 前向 SQP 的迭代过程已经被截断 |
| `residual` | `-adjoint` | 通过残差计算参数梯度 |
| `K` | `None` | IFT 一阶导数不需要继续对 K 求导 |

因此无需手动推导 CostNet、GammaNet 或 DynamicNet 的参数梯度。

---

# 3. 在 `DmcfAdad` 中添加精确 Hessian 构造函数

我认为你目前的代码结构有一个很好的优势。

你已经实现了：

```python
_prepare_terms(...)
_update_zero_order_term(...)
_update_one_order_term(...)
```

并且能够构造：

```python
self._pv
self._Av
self._Gv
```

因此，我们可以直接利用：

\[
\nabla_z\mathcal L=p+A^\top\lambda+G^\top\mu
\]

再对这个表达式求一次自动微分，就得到了精确 Hessian。

这样可以避免重新手写动力学和 HOCBF 的乘子加权逻辑。

在 `DmcfAdad` 中新增：

```python
def _exact_lagrangian_hessian(
    self,
    zeta: Tensor,
    stationarity: Tensor,
) -> Tensor:
    """
    Construct the exact Lagrangian Hessian.

    Arguments:
        zeta:
            (b, T+1, nv)
        stationarity:
            (b, vd)

    Returns:
        H:
            (b, T+1, nv, nv)

    Assumption:
        The Lagrangian is stage-separable with respect
        to the primal decision variables.
    """

    b = self._bsz

    grad_lag = stationarity.reshape(
        b,
        self._T + 1,
        self._nv,
    )

    # Sum over independent batch and time dimensions.
    # Shape: (nv,)
    grad_sum = grad_lag.sum(dim=(0, 1))

    hessian_rows = []

    for j in range(self._nv):

        row = torch.autograd.grad(
            outputs=grad_sum[j],
            inputs=zeta,
            retain_graph=True,
            create_graph=False,
        )[0]

        # row: (b, T+1, nv)
        hessian_rows.append(row)

    # (b, T+1, nv, nv)
    H = torch.stack(hessian_rows, dim=2)

    # Remove floating-point asymmetry.
    H = 0.5 * (H + H.mT)

    return H.detach()
```

这里没有使用你现有的 `_update_two_order_term()`。

因为它包含前向 SQP 所需要的约化、凸化等操作，而反向需要原始曲率。

## 为什么可以对时间维度求和？

你当前的动力学等式为：

\[
g_t=f(x_t,u_t)-x_{t+1}.
\]

其中 \(x_{t+1}\) 是线性项，因此其二阶导数为零。

而 HOCBF 可以写成：

\[
h_{\mathrm{hocbf}}=W_\gamma h(x)-s.
\]

当前 `_perception()` 在 SQP 开始前计算并固定了 \(\gamma\)，所以在本次 NLP 中，\(W_\gamma\) 相对于决策变量是常量。

因此：

\[
\nabla^2_{zz}\mathcal L
=
\operatorname{blkdiag}(H_0,H_1,\ldots,H_T).
\]

虽然约束 Jacobian 存在跨时刻项，Lagrangian Hessian 仍然可以按阶段构造。

你目前的参数为：

```python
nx = 7
nu = 2
nb = 5

nv = 19
T = 15
```

所以这里只需要调用 19 次 `autograd.grad`，就可以得到所有时刻的 Hessian。

后续可以进一步使用 `is_grads_batched=True` 优化。

---

# 4. 去除填充变量

这一步非常重要。

你当前的完整决策变量维度为：

\[
16\times19=304.
\]

但其中包含大量占位变量：

- 终端时刻的控制变量。
- 最后两个时刻不存在的高阶 CBF slack。
- 除初始时刻外不存在的低阶 CBF slack。

前向 QP 可以通过数值正则化处理这些变量。

精确 KKT 系统中，如果直接保留它们，很容易出现奇异矩阵。

实际有效变量维度为：

\[
\begin{aligned}
n_z
&=16\times7+15\times2\\
&\quad+14\times5+5\\
&=217.
\end{aligned}
\]

在 `DmcfAdad` 中添加：

```python
def _get_ift_primal_indices(self) -> Tensor:
    """
    Return indices of physical primal variables.

    Exclude dummy terminal controls and padded slacks.
    """

    valid = torch.zeros(
        self._T + 1,
        self._nv,
        dtype=torch.bool,
        device=self._device,
    )

    # State variables: x_0,...,x_T
    valid[:, :self._nx] = True

    # Control variables: u_0,...,u_{T-1}
    valid[:self._T, self._nx:self._ntau] = True

    # High-order CBF slack variables
    valid[
        :self._Tm,
        self._ntau:self._ntau + self._nb,
    ] = True

    # Initial lower-order CBF slack variables
    valid[
        0,
        self._ntau + self._nb:,
    ] = True

    return valid.flatten().nonzero(
        as_tuple=True
    )[0]
```

该索引后续可以在 `_buffer_matrix()` 中提前缓存。

---

# 5. 构建精确 KKT 系统

这是整个实现的核心。

新增以下方法：

```python
def _exact_implicit_step(
    self,
    zeta_final: Tensor,
    x0: Tensor,
    params: SystemParams,
) -> Tensor:
    """
    Exact-Hessian implicit differentiation.

    Forward:
        Keep the converged SQP solution unchanged.

    Backward:
        Solve the exact active-set KKT adjoint system.
    """

    b = self._bsz

    if self._m != 2:
        raise NotImplementedError(
            "Exact IFT currently supports m=2 only."
        )

    # --------------------------------------------------
    # 1. Independent primal variable at the SQP solution
    # --------------------------------------------------

    zeta = (
        zeta_final
        .detach()
        .clone()
        .reshape(b, self._T + 1, self._nv)
        .requires_grad_(True)
    )

    # Use the multipliers corresponding to the
    # converged QP subproblem.
    _, dveq, dvneq = self._solution

    dveq = dveq.detach()
    dvneq = dvneq.detach()

    # --------------------------------------------------
    # 2. Rebuild the differentiable NLP residual
    # --------------------------------------------------

    pm0, pm1, _ = self._prepare_terms(
        zeta,
        params,
        orders=(0, 1),
    )

    self._update_zero_order_term(
        zeta,
        x0,
        pm0["dynamic"],
        pm0["barrier"],
    )

    self._update_one_order_term(
        zeta,
        pm1["cost"],
        pm1["dynamic"],
        pm1["barrier"],
    )

    self._get2Dview()

    p = self._pv[:b]
    A = self._Av[:b]
    G = self._Gv[:b]

    # Original NLP residuals
    #
    # A delta = b
    # G delta <= q
    #
    # Therefore:
    # g(z) = -b
    # h(z) = -q

    g = -self._bv[:b]
    h = -self._qv[:b]

    # --------------------------------------------------
    # 3. Estimate the active inequality set
    # --------------------------------------------------

    with torch.no_grad():

        valid_ineq = G.detach().abs().amax(
            dim=-1
        ) > 0.0

        active = (
            (dvneq > 1e-5)
            & (h.detach().abs() < 1e-5)
            & valid_ineq
        )

        # Inactive multipliers are zero in the
        # active-set KKT system.
        mu = torch.where(
            active,
            dvneq,
            torch.zeros_like(dvneq),
        )

    # --------------------------------------------------
    # 4. Differentiable stationarity residual
    # --------------------------------------------------

    stationarity = (
        p
        + bmv(A.mT, dveq)
        + bmv(G.mT, mu)
    )

    # --------------------------------------------------
    # 5. Exact Lagrangian Hessian
    # --------------------------------------------------

    H_blocks = self._exact_lagrangian_hessian(
        zeta,
        stationarity,
    )

    # H_blocks: (b, T+1, nv, nv)

    # --------------------------------------------------
    # 6. Remove padded primal variables
    # --------------------------------------------------

    ix = self._get_ift_primal_indices()

    nz = ix.numel()

    outputs = []

    # --------------------------------------------------
    # 7. Construct an independent KKT system per sample
    # --------------------------------------------------

    for i in range(b):

        if self._status[i].item() != SQPStatus.CONVERGED.value:

            outputs.append(
                zeta_final[i].detach()
            )

            continue

        act = active[i]

        # ----------------------------------------------
        # Exact Hessian and constraint Jacobian
        # ----------------------------------------------

        with torch.no_grad():

            H_full = torch.block_diag(
                *H_blocks[i].unbind(dim=0)
            )

            H = H_full[ix][:, ix]

            Ai = A[i].detach()[:, ix]
            Gi = G[i].detach()[act][:, ix]

            C = torch.cat(
                [Ai, Gi],
                dim=0,
            )

            nc = C.shape[0]

            K = H.new_zeros(
                nz + nc,
                nz + nc,
            )

            K[:nz, :nz] = H
            K[:nz, nz:] = C.mT
            K[nz:, :nz] = C

            if not torch.isfinite(K).all():
                raise RuntimeError(
                    f"Invalid KKT matrix at batch {i}."
                )

        # ----------------------------------------------
        # Differentiable KKT residual
        # ----------------------------------------------

        residual = torch.cat(
            [
                stationarity[i, ix],
                g[i],
                h[i, act],
            ],
            dim=0,
        )

        # ----------------------------------------------
        # Attach the exact implicit backward
        # ----------------------------------------------

        primal = ExactImplicitStep.apply(
            zeta_final[i, ix].detach(),
            residual,
            K,
        )

        # Restore the original padded representation.
        z_out = zeta_final[i].detach().index_copy(
            0,
            ix,
            primal,
        )

        outputs.append(z_out)

    return torch.stack(
        outputs,
        dim=0,
    )
```

这里特别需要注意两个地方。

### 5.1 应当使用 `_solution` 中的乘子

```python
_, dveq, dvneq = self._solution
```

不要直接使用：

```python
self._dveq
self._dvneq
```

因为按照你当前的 `_forward()` 实现，收敛时保存到 `_solution` 的是当前 QP 给出的乘子，而 `_dveq` 和 `_dvneq` 可能仍然是上一轮接受步对应的乘子。

### 5.2 `residual` 必须保留计算图

```python
residual = torch.cat([
    stationarity[i, ix],
    g[i],
    h[i, act],
])
```

这里不能使用 `detach()`。

需要保留的梯度路径包括：

\[
\frac{\partial \nabla_z f}{\partial\theta_{\text{cost}}},
\]

\[
\frac{\partial G^\top\mu}{\partial\theta_{\gamma}},
\]

以及

\[
\frac{\partial h_{\mathcal A}}{\partial\theta_{\gamma}}.
\]

而 KKT 矩阵 `K` 可以直接 `detach()`，因为我们只需要一阶隐式导数。

---

# 6. 修改现有 `forward()`

建议增加一个可切换的反向模式，方便你后续对照。

在 `__init__()` 中增加：

```python
backward_mode: str = 'qp',  # 'qp', 'exact'
```

保存：

```python
if backward_mode not in ('qp', 'exact'):
    raise ValueError(
        f"Unknown backward_mode: {backward_mode}"
    )

if backward_mode == 'exact' and not only_grad:
    raise ValueError(
        "Exact IFT requires only_grad=True."
    )

self._backward_mode = backward_mode
```

然后找到你现在 `forward()` 中的这一段：

```python
# converged
zeta_final = self._zeta.detach().view(
    self._mbsz, -1
)[:self._bsz, :self._vardim].clone()

zeta_delta = self._solution[0]

if torch.is_grad_enabled() and (
    self._status == SQPStatus.CONVERGED.value
).any():

    zeta_delta, _, _, _ = self._solve_qp_subproblem(
        self._zeta.detach().clone(),
        x0,
        params,
        grad=True,
    )

if self._only_grad:
    zeta_delta = zeta_delta - zeta_delta.detach()

zeta_final = zeta_final + zeta_delta
```

整个替换为：

```python
# ------------------------------------------------------
# Differentiable solution
# ------------------------------------------------------

zeta_final = (
    self._zeta
    .detach()
    .view(self._mbsz, -1)
    [:self._bsz, :self._vardim]
    .clone()
)

has_converged = (
    self._status == SQPStatus.CONVERGED.value
).any()

if self._backward_mode == 'exact':

    if torch.is_grad_enabled() and has_converged:

        zeta_final = self._exact_implicit_step(
            zeta_final,
            x0,
            params,
        )

elif self._backward_mode == 'qp':

    zeta_delta = self._solution[0]

    if torch.is_grad_enabled() and has_converged:

        zeta_delta, _, _, _ = self._solve_qp_subproblem(
            self._zeta.detach().clone(),
            x0,
            params,
            grad=True,
        )

    if self._only_grad:
        zeta_delta = (
            zeta_delta - zeta_delta.detach()
        )

    zeta_final = zeta_final + zeta_delta
```

之后已有的 buffer 清理、缓存更新、状态返回逻辑全部保留：

```python
# final process
self._Q = self._Q.detach().clone()
self._p = self._p.detach().clone()
self._A = self._A.detach().clone()
self._b = self._b.detach().clone()
self._G = self._G.detach().clone()
self._q = self._q.detach().clone()

self._get2Dview()

...
```

---

# 7. 在你的 `main.py` 中启用

只需要在初始化时增加：

```python
mpc = DmcfAdad(
    nx             = nx,
    nu             = nu,
    nb             = nb,
    T              = T,
    m              = 2,
    max_batch_size = batch_size,

    cost           = cost,
    dynamic        = dynamic,
    barrier        = barrier,

    umin           = umin,
    umax           = umax,

    ls_type        = 'dynamics',
    two_order_mode = 'reduced',

    dynamic_hidden = 'nouse',

    qp_objective_scale = 10.0,

    only_grad      = True,
    backward_mode  = 'exact',

    device         = device,
    dtype          = dtype,
    slack_weight   = slack_weight,
)
```

Trainer 的损失函数和反向传播接口均无需调整。

```python
zeta, status = mpc(x0, params)

loss = ...

loss.backward()
```

---

# 8. 整个计算流程

修改后的前向与反向关系如下：

```text
              CostNet / GammaNet
                      │
                      ▼
                 _perception
                      │
         ┌────────────┴────────────┐
         │                         │
         ▼                         │
   Forward SQP                     │
   torch.no_grad()                 │
         │                         │
   Reduced Hessian                 │
   Regularization                  │
   Line Search                     │
         │                         │
         ▼                         │
    z*, λ*, μ*                     │
         │                         │
         └────────────┬────────────┘
                      ▼
            Rebuild NLP residual
                      │
            ┌─────────┴─────────┐
            ▼                   ▼
     Exact Hessian         F(w*, θ)
            │              retain graph
            ▼                   │
      KKT matrix K              │
        detached                │
            │                   │
            └─────────┬─────────┘
                      ▼
             ExactImplicitStep
                      │
                      ▼
                   Loss J
                      │
                 backward()
                      │
                      ▼
               Kᵀ v = dJ/dw
                      │
                      ▼
               -vᵀ ∂F/∂θ
                      │
                      ▼
               Network grads
```

---

# 9. 第一版需要特别注意的问题

### ① 精确 Hessian 不保证正定

前面实验中，通过局部检查的 43 个样本，其完整 Lagrangian Hessian 全部存在负特征值。

因此这里应该使用：

```python
torch.linalg.solve(K.mT, rhs)
```

不要使用：

```python
torch.linalg.cholesky(...)
```

KKT 矩阵本身就是对称不定矩阵。

### ② 活跃集判断可能是第一版最大的误差来源

目前暂时采用：

```python
active = (
    (dvneq > 1e-5)
    & (h.abs() < 1e-5)
)
```

而你的 SQP 收敛阈值是 `1e-3`，所以存在漏选活跃约束的可能，也可能遇到活跃约束线性相关导致 KKT 奇异的情况。

第一版建议遇到奇异矩阵就直接报错，保留问题样本进行分析。暂时不要加正则或伪逆掩盖这个问题。

### ③ 目前是精确 Hessian 加近似收敛点

论文的精确隐式导数建立在真实 KKT 解上。

当前版本使用 SQP 已经接受的收敛点和相应乘子，尚未执行之前实验中的 KKT Newton 精化。

因此不能直接期待达到此前有限差分实验中 \(10^{-9}\) 量级的相对误差。

### ④ 当前实现依赖阶段可分性

如果以后将 GammaNet 改为在每轮 SQP 中根据决策变量重新计算，或者加入跨时刻控制变化代价，例如

\[
\|u_t-u_{t-1}\|^2,
\]

就需要重新处理 Hessian 的跨时刻非对角块。

---

# 10. 我建议的后续优化顺序

| 阶段 | 内容 | 目的 |
|---|---|---|
| V1 | 本次实现 | 跑通独立精确 Hessian IFT |
| V2 | KKT Newton 精化与活跃集修正 | 提升梯度准确性 |
| V3 | Hessian 向量化 | 消除 19 次 Python 循环 |
| V4 | 批量 KKT 求解 | 提升 GPU 利用率 |
| V5 | 结构化消元或 Riccati 分解 | 降低求解复杂度及显存 |

**我最推荐先实现这个 V1。** 它只涉及一个新的 `autograd.Function`、三个 `DmcfAdad` 方法以及前向末尾的模式切换。当前已经验证过的 SQP 前向算法可以完整保留，也方便之后直接对照 `backward_mode='qp'` 和 `backward_mode='exact'` 的训练效果。