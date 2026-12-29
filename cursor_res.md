这篇论文里的近似 Hessian，指的是 SQP 二次子问题中用来代替 Lagrangian 精确 Hessian 的矩阵 \(Q_k\)。论文把它当作求解用的凸化近似，并没有给出一套完整的广义 Gauss–Newton 推导；能直接写出来的构造，主要是最小二乘代价下的 Gauss–Newton 公式。

## 它近似的是什么

NLP 写成

\[
z^{\mathrm{sol}}(\theta)=\arg\min_z f(z;\theta)\quad\text{s.t. }g(z;\theta)=0,\; h(z;\theta)\le 0,
\]

Lagrangian 为

\[
L(z,\lambda,\mu;\theta)=f(z;\theta)+\lambda^\top g(z;\theta)+\mu^\top h(z;\theta).
\]

第 \(k\) 次 SQP 迭代求解

\[
\Delta z^{\mathrm{sol}}_{\mathrm{QP}}=\arg\min_{\Delta z}\; q_k^\top\Delta z+\tfrac12\Delta z^\top Q_k\Delta z
\quad\text{s.t. }g_k+G_k\Delta z=0,\; h_k+H_k\Delta z\le 0,
\]

其中 \(q_k=\nabla_z f\)，\(G_k,H_k\) 是约束 Jacobian。论文明确写：\(Q_k\) 是 Lagrangian Hessian 的近似，

\[
Q_k \approx \nabla_{zz}^2 L(z_k,\lambda_k,\mu_k;\theta).
\]

精确 Hessian 则是

\[
\nabla_{zz}^2 L=\nabla_{zz}^2 f+\sum_i\lambda_i\nabla_{zz}^2 g_i+\sum_i\mu_i\nabla_{zz}^2 h_i.
\]

## Gauss–Newton 怎么构造

Remark 1 指出，常用近似是 Gauss–Newton 及其推广。附录 A.3 给出了最小二乘目标下的具体公式。若

\[
f(z;\theta)=\tfrac12\|F(z;\theta)-y^{\mathrm{ref}}\|_W^2,
\]

则

\[
Q_k=J_k^\top W J_k,\qquad J_k=\frac{\partial F}{\partial z}(z_k;\theta).
\]

这相当于把残差 \(F\) 对 \(z\) 线性化后，只保留一阶项的外积，丢掉 \(F\) 的二阶导数。若 \(F\) 对 \(z\) 本身线性，则该近似与目标函数的精确 Hessian \(\nabla_{zz}^2 f\) 重合。

对一般非线性代价，论文只说可用 Gauss–Newton 的推广，并引用 Messerer et al. (2021)、Baumgärtner & Diehl (2022) 等，没有再展开“凸函数复合非线性映射”的完整公式。无约束最优控制里，iLQR 用的也是这类 Gauss–Newton Hessian。

论文强调这类近似的三个好处：

- 天然半正定，子问题更容易保持凸；
- 能保留外层凸结构，收敛性质更好；
- 比精确 Hessian 更便宜，不必算代价和约束的二阶导数。

另外，实际求解器还常对 \(Q_k\) 做正则化，例如在对角线上加正常数（Levenberg–Marquardt），或使用 Verschueren et al. (2017) 那种保持稀疏性的凸化。

## 求解和求导用的不是同一个 Hessian

这是这篇论文的核心提醒。Remark 3 指出：求灵敏度时，KKT 矩阵里必须用精确 Lagrangian Hessian

\[
Q^\star=\nabla_{zz}^2 L(z^\star,\lambda^\star,\mu^\star;\bar\theta).
\]

Theorem 3 和 Theorem 5 都把“QP 子问题使用精确 Hessian”写成灵敏度与原 NLP 一致的前提。若改用 Gauss–Newton 近似，IFT 得到的灵敏度可能严重失真。Example 2 里，用 Gauss–Newton Hessian 做 IFT 得到的 \(\partial_\theta u_0^\star\) 与有限差分完全对不上。

因此第 4 节采用双求解器：

1. **名义求解器**：用最合适的 Hessian 近似和正则化，把原问题或光滑 KKT 系统解到 \(w^\star\)。
2. **灵敏度求解器**：在该解处重新组装精确 Hessian，再分解 KKT 矩阵并做前向或伴随求导。

所以，文中“近似 Hessian 怎么构造”主要回答的是**求解阶段**的问题：最小二乘时取 \(Q_k=J_k^\top W J_k\)；**求导阶段**则要求回到精确的 \(\nabla_{zz}^2 L\)。

这段 `reduced_curvature` 做的是**求解用的约化、凸化 Lagrangian 曲率近似**。它和论文里“SQP 子问题 Hessian \(Q_k\)”不是同一个对象，也还达不到论文对灵敏度所要求的精确 Hessian。

## 这段代码实际在构造什么

输入 `Q` 在 `two_order_mode == 'reduced'` 时，基本只含阶段代价的精确二阶导和 slack 的二次项：

```594:611:.codex/workspace/dy_convergence/diffmpc_cbf_cp/dmcf_adad.py
        _Q[:self._bsz, self._tf, :self._ntau, self._tf, :self._ntau] = ct.permute(1, 0, 2, 3) # (T+1, b, ntau, ntau)

        if self._two_order_mode == 'heading':
            curv = self._dynamic.heading_curv(_zeta[:self._bsz, :self._T, :self._ntau], dveq[:self._bsz, 1:]) # (b, T, ntau, ntau)
            _Q[:self._bsz, self._tdx, :self._ntau, self._tdx, :self._ntau] += curv.permute(1, 0, 2, 3)
        ...
            _Q[:self._bsz, :self._Tm, self._ntau: self._ntau+self._nb, :self._Tm, self._ntau: self._ntau+self._nb] = rho2 * self._csI[:self._Tm, :, :self._Tm, :]
```

随后这段函数补上约束曲率，步骤是：

1. 用上一轮乘子构造  
   \[
   \phi=\lambda^\top f-w^\top h,
   \]
   再对 \(\tau=(x,u)\) 求 \(H=\nabla_{\tau\tau}^2\phi\)。这里的 \(w\) 是把 HOCBF 乘子通过 `_brwt` 拉回到原始 barrier \(h\) 上，符号与当前求解器的 Lagrangian 约定一致。
2. 用线性化动力学做消元，得到 \(Z\)，满足状态步由控制步决定。
3. 形成约化曲率
   \[
   R=0.98\,Z^\top QZ+Z^\top HZ,
   \]
   再把负特征值截成 0，得到半正定的 \(B\)。
4. 写回时把原来 \(Q\) 的 \((x,u)\) 块乘 \(0.02\)，只把 \(B\) 加到控制块上。

所以它近似的是**消元后的控制空间曲率**，再人为抬回全空间 QP。

## 和论文的对应关系

论文里 SQP 子问题的 \(Q_k\) 是全空间 Lagrangian Hessian 的近似：

\[
Q_k\approx\nabla_{zz}^2 L,\qquad
\nabla_{zz}^2 L=\nabla_{zz}^2 f+\sum_i\lambda_i\nabla_{zz}^2 g_i+\sum_i\mu_i\nabla_{zz}^2 h_i.
\]

论文允许求解阶段用 Gauss–Newton 这类近似，因为它们半正定、更便宜。你的代码走的是另一条路：代价 Hessian 保留精确二阶导，约束曲率也尽量补上，然后再做约化和凸化。它比原来的 `heading_curv` 更接近精确 Lagrangian Hessian，因为 `heading` 只用自行车模型航向的 rank-1 正曲率，并不包含 DymNet 动力学和 HOCBF 的完整二阶项。

但和论文仍有几处实质差别。

### 1. 全空间 Hessian 没有按论文方式组装

精确 \(\nabla_{zz}^2 L\) 应直接写在状态、控制、slack 的全空间块上。你这里：

- 约束二阶项只以 \(Z^\top HZ\) 的形式进入控制空间；
- 状态块上的代价 Hessian 被缩到 2%；
- 约束曲率没有写回状态–状态、状态–控制块。

若等式残差为 0，且 QP 步严格落在线性化动力学零空间里，约化 Hessian \(Z^\top\nabla^2 L\,Z\) 可以决定控制步。当前 SQP 里等式残差一般不为 0，不等式也直接作用在状态上，因此全空间 \(Q\) 会改变原始步。论文的 KKT 矩阵用的是全空间 \(Q\)，不是这种“先约化再只写回控制块”的矩阵。

### 2. 它是凸化模型，不是精确曲率

`eigh` 后 `clamp_min(0)` 把不定的约化曲率改成半正定矩阵。这对 SQP 求解有用，也符合论文 Remark 1 里“近似 Hessian 用来帮助求解”的思路。可一旦做了特征值截断，\(B\) 就不再等于 \(Z^\top\nabla^2 L\,Z\)。负曲率方向被删掉后，局部二次模型和真实 Lagrangian 已经不是同一个函数。

`0.98/0.02` 分裂也是数值策略：约化后若 \(R\) 仍半正定，控制空间里大致还能拼回 \(Z^\top QZ+Z^\top HZ\)；全空间 \(Q\) 本身已经被改掉了。

### 3. HOCBF 的二阶项不完整

代码把 \(\gamma\) 和 `_brwt` `detach` 掉，只对原始 barrier \(h(x)\) 求二阶导，再线性加权。\(m=2\) 的 HOCBF 是

\[
h_{t+1}-(1-\gamma_t)h_t
\]

这类组合。若 \(\gamma_t=\gamma(x_t)\)，精确 Hessian 还应包含 \(\gamma\) 对状态的导数，以及相邻时刻之间的交叉块。当前实现默认“HOCBF 之前各时刻独立”，因此 \(H\) 是按时刻分块对角的。这对 barrier 本身成立，对 \(\gamma(x)\) 进入的高阶 CBF 并不完整。

### 4. 灵敏度和论文的要求差得更远

论文 Theorem 3、Theorem 5 和 Remark 3 的核心是：

- 求解可以用近似、正则化 Hessian；
- 用 IFT 求 \(\partial z^\star/\partial\theta\) 时，KKT 矩阵里必须放精确的 \(Q^\star=\nabla_{zz}^2 L\)；
- 近似 Hessian 或对角正则都会让灵敏度明显偏离真值，Example 2 里 Gauss–Newton IFT 就是反例。

你现在的反向传播仍然走同一个 `_solve_qp_subproblem(..., grad=True)`，而这里用的是修正后的 `Q`：

```295:303:.codex/workspace/dy_convergence/diffmpc_cbf_cp/dmcf_adad.py
        if self._two_order_mode == 'reduced':
            # Freeze the Hessian correction during the implicit backward pass.
            # This avoids differentiating the eigenvectors at repeated eigenvalues.
            corrected = reduced_curvature(self, zeta, params, _Qv.detach())
            _Qv = _Qv + (corrected - _Qv.detach())
        # reg Q
        _Qv = _Qv + self._qp_regs.unsqueeze(-1).unsqueeze(-1) * self._cQI[:self._vardim, :self._vardim].unsqueeze(0)
```

因此反向 KKT 矩阵里是：

- 约化并凸化后的 \(Q\)，不是 \(\nabla_{zz}^2 L\)；
- 再加上 `qp_regs * I`；
- 曲率修正对参数的导数被冻住。

这正是论文说的 approximate Hessian pitfall。它可以作为求解器的 Gauss–Newton/凸化替代，但不能当成论文里的可微 NMPC 灵敏度。

## 哪些地方和论文是对齐的

- 用当前乘子加权动力学和不等式的二阶导，方向是对的；这比纯 Gauss–Newton 更接近精确 Lagrangian Hessian。
- 代价部分用 `order=2` 的精确 Hessian，没有把代价再做成 \(J^\top WJ\)。
- 动力学 Hessian 按时刻分块计算，和多重射击结构一致。
- `Z` 用线性化动力学把控制映到状态，作为求解阶段的 reduced Hessian，在数值优化里是常见做法。
- 非有限值时退回原 `Q`，避免把坏曲率写进 QP。

## 结论

若目标是**把 SQP 解出来**，这段代码是一种有针对性的求解 Hessian：补上真实动力学和 barrier 曲率，再约化、截断负特征值。它和论文允许的“求解阶段 Hessian 近似”同类，只是近似方式不是 Gauss–Newton，而是 reduced exact curvature 加凸化。

若目标是**复现论文的可微 NMPC**，差别是原则性的。论文要求灵敏度求解器在收敛点组装精确全空间 \(\nabla_{zz}^2 L\)，并且不要把求解用的近似或正则化 Hessian 直接拿去分解 KKT 矩阵。当前实现把同一套约化凸化 \(Q\) 同时用于前向 SQP 和反向 ImplicitStep，因此梯度是近似的。

若要贴近论文，求解和求导需要拆开：前向继续用现在的 `reduced_curvature`；收敛后再单独组装未截断、未做 2% 缩放的全空间 Lagrangian Hessian，用它做 IFT。HOCBF 若依赖 \(\gamma(x)\)，这一项的二阶导也要算进去。