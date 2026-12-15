# BarrierNet / HOCBF 代码核对（2026-12-13）

## 结论

perception 在单次 MPC 前计算、SQP 内固定输出的设计正确；W 的带状布局和 WJ 张量乘法正确。当前代码尚未正确实现题述的时变离散 HOCBF：系数递推缺少时间移位，约束方向反了，尾部 slack 未完成维度迁移。此外存在初始化标志不匹配、最终 QP 解包错误和 QP 返回梯度断开。

这是代码审查及独立数学测试，不是完整 MetaDrive 仿真验收。所有写入限于 `.codex/workspace`；已同步最新源文件，旧副本备份在本目录 `backup/`，同步记录 `sync.json`。未向根目录代码合入修改。

## 论文究竟支持什么

本地 `refpaper/BarrierNet.pdf` 印刷页 2291–2294：

- 式 (2)/(5) 使用连续时间导数：psi_i = dot(psi_{i-1}) + p_i(z) alpha_i(psi_{i-1})。
- 式 (5)/(6) 包含输入特征及其时间导数；可学习 p 必须为正。
- Corollary 1 针对线性 alpha、分段常数 p，并要求当前状态处于全部低阶集合的交集。论文确实允许先固定 p 再构造 dCBF，以免计算其时间导数；但没有说任意时变离散系数都能按常数展开。
- 论文强调 HOCBF 是硬约束，并讨论模型、控制界、采样等条件。给最高阶约束加 slack 后不能直接宣称原定理的硬安全保证。

你的 psi_i[t]=psi_{i-1}[t+1]-(1-p_t^{i-1})psi_{i-1}[t] 是线性 alpha 的离散高阶递推，可独立采用；不是直接照抄连续时间定理。若从前向差分近似连续时间式子推导，线性 alpha 的斜率和采样周期必须吸收到离散 gamma（例如 gamma=dt*p_cont*k）。若直接定义离散 gamma，它可以作为无量纲参数，不需要再机械乘 dt。

离散高阶屏障也要求低阶集合初始条件，参见原始研究综述段落：
https://globals.ieice.org/en_transactions/fundamentals/10.1587/transfun.2024MAP0003/_f （第 2 节式 3–7）。此引用支持初始集合条件，不把其中固定函数定理直接推广为当前神经时变 MPC 的完整安全证明。

## 时变系数的正确展开

沿用用户的零起始阶编号，令 a_t^i=1-p_t^i。

    psi_1[t] = b[t+1] - a_t^0 b[t]
    psi_2[t] = psi_1[t+1] - a_t^1 psi_1[t]
             = a_t^1 a_t^0 b[t]
               - (a_(t+1)^0 + a_t^1) b[t+1]
               + b[t+2]

所以 W 的第 t 行非零项必须是：

    [(1-p_t^1)(1-p_t^0), -(1-p_(t+1)^0)-(1-p_t^1), 1]

当前 `src/diffmpc_cbf/system.py:145` 只移动系数轴，没有取下一时刻的低阶系数，得到的中间系数是 `-(1-p_t^0)-(1-p_t^1)`。本地反例 p_t^0=.2、p_(t+1)^0=.4、p_t^1=.3：当前返回 [.56,-1.5,1]，正确应为 [.56,-1.3,1]。

这是“对同一条时间序列递推”的错误。如果有意让每个窗口单独固定一组 p，则当前代码可以解释为该窗口的常系数多项式；但相邻窗口不再共享同一个 psi_1[t+1]，不能与用户写的时变序列递推混用，也不能自动得到串联的安全归纳。

数据长度：最高阶约束数 N=T+1-m 不等于各阶所需 gamma 时间长度。零起始阶 i 需要 t=0,...,T-i-1。二阶 p^0 需要 T 个时间点，p^1 需要 T-1 个。实现上可统一输出 [B,T,nb,m]，忽略每阶尾部不用的元素。若要每阶沿整个预测时域常数，可输出 [B,nb,m] 再广播，此时当前常系数展开才与全局递推一致。

参考实现 `reference.py` 使用：

    w_0[t] = [1]
    w_(i+1)[t] = pad_left(w_i[t+1])
                 - (1-p_t^i)*pad_right(w_i[t])

已对 m=1/2/3 验证 Wb 与直接递推一致、状态 Jacobian 中心差分一致、gamma 梯度中心差分一致。不是未经测试的伪代码，但尚未接入当前 MPC。

注意 GammaNetwork 最后一层权重初始化为零、偏置相同，因此初始化时所有时间点输出一致，恰好会掩盖这个时间移位错误。测试必须显式使用时变 gamma。

## W/Jacobian 数学及代码符号

固定单次 MPC 的 perception 后，W 对优化变量 z 是常量，对网络参数 theta 仍应可微。对每个 batch/障碍 j：

    c[t,j] = sum_k W[t,j,k]*b_j(x_k) + s[t,j] >= 0
    dc[t,j]/d tau_k = W[t,j,k]*b_{j,x}(x_k)*c_{x,tau}

因此用户给出的块对角 Jacobian 思路正确，W 维度为 (T+1-m)x(T+1)。当前 `_perception:165–168` 的 scatter 和 `_update_one_order_term:488–491` 的 diag_embed/permute 都能正确形成 W 和正号 WJ，测试后者最大误差为 0。可以用广播/einsum 避免显式对角矩阵，但这属于性能优化。

然而 qpth 使用 `G*d <= q`，对应 c>=0 的线性化必须是：

    q = Wb + s
    G_state = -WJ
    G_slack = -I

当前 `_update_zero_order_term:449` 使用 -Wb，`_update_one_order_term:491` 使用 +WJ，实际表达 `-Wb+s>=0`，也就是 Wb<=s。活跃区间内这两者彼此导数一致，但约束了相反的不等式。只做“当前 q 与当前 G 的差分”会漏掉此类语义错误。

一阶立即可见：p=.2、b_t=b_(t+1)=1、s=0，应得到 q=.2，当前却得到 -.2。需要同时纠正 q 和 G 的符号，不能只改其中一个。

## 尚缺少安全条件与相对阶核对

即使修好符号和递推，只加最高阶 psi_m>=0 仍不充分。固定一致的离散系数序列，0<p<=1 且 psi_i[0]>=0（i=0,...,m-1），才能由 psi_m>=0 逐层归纳得到 b>=0。二阶至少需要 b[0]>=0、psi_1[0]>=0。MPC 每次重算 gamma 后应重新验证/约束这些条件，不能沿用上一组 gamma 的证书。

反例：p^0=p^1=.5、b=[1,-.1,-.3]，psi_2[0]=.05>=0，但下一步已经不安全；缺失的是 psi_1[0]=-.6>=0。当前代码没有组装这个低阶边界条件。加入 slack 则进一步允许违反最高阶条件，应独立报告 hard-safe/soft-feasible。

GammaNetwork 的 .05+.95*sigmoid 在实数数学上处于 (.05,1)，适合上述非负传播系数，但仅限值并不保证低阶初始条件。

不能仅因为想用 HOCBF 就统一设 m=2。当前单轨模型 steering delta 已直接影响下一步位置和航向，因此一般情况下 b(x_(t+1)) 对 delta 的导数非零。最小测试一个邻车、两条道路边界的导数分别约 -6.027、-.25、+.25，而对加速度的一步导数为 0。这是输入间相对阶不同的情形。可以将二阶差分作为多步轨迹约束，但不能不加论证地称为论文“相对阶二的安全滤波器”。论文印刷页 2291 也专门提及多输入相对阶不一致的问题。

## 其他确定的集成问题

1. **运行失败：初始化标志。** `reset():212` 改用 `_first_update`，但 `:473/:517` 仍访问 `_first_one/_first_two`；新实例分别抛 AttributeError。main/temp 读写必须统一迁移。
2. **收敛后解包失败。** `forward():133` 仍解包三项，`:299` 附近实际返回四项。应接收 qp_ok 并将其用于最后的 accept，不能把失败返回的零步当成功。
3. **训练梯度断开。** `_solve_qp_subproblem` 在 no_grad 内把解 detach 后写入缓存并返回。mock QP 输入有 requires_grad 的解，实际返回 step.requires_grad=False。应在 no_grad 外用可微 index_copy 等组装结果；只把残差检查和状态判断放在 no_grad 内。perception 固定值不等于 detach 网络输出。还应在所有样本成功后结束重试，避免空 batch。
4. **尾部 slack/约束不一致。** HOCBF 只有 N=T+1-m 行，但 G/q/slack 仍有 T 组。`q[:,N:,:nb]=0` 且非负 slack 的尾部 q 也保持零，G 却仍给这部分放 -I。这样值函数与 Jacobian 不一致，产生额外的 `delta_s>=0` 约束。测试尾部 s=.001、q=0、G 非零；这些 s 的 cost 梯度仍存在，可能形成停滞。建议分离 N*nb 个 HOCBF、2*T*nu 个控制界、N*nb 个非负 slack 约束，slack 也只保留 N*nb 个。若保留 padding，必须同时处理值、Jacobian、目标和无效变量，不能只置 q=0。
5. **warm start 未迁移。** `_reconstruct():388` 仍使用旧的标量 gamma 一阶 CBF 初始化 slack，并在新 dynamic hidden 计算前 rollout。它不能保证新固定模型的动力学/高阶约束初始可行。此项属于初始化质量问题，不代表允许不可行初值的 SQP 本身非法。建议先构造感知参考轨迹，固定输出，再按固定 dynamics rollout，最后用真实 psi_m 初始化 s=max(-psi_m,0)+eps。
6. **full Hessian 暂无实现。** `_update_two_order_term():521` 起约束曲率已全部注释；即使设置 full 也不生效。对固定 W，正确 HOCBF 曲率系数是 `c[k,j] = -sum_t lambda[t,j]*W[t,j,k]`，再乘 b_j 的状态 Hessian，嵌回 tau 对角块。可以明确保留前向近似 Hessian，但不能把它标成完整 NLP Hessian。
7. **线搜索失败状态有遗漏。** 当前 retry_reg 仅包含 no_descent；若方向下降但所有步长被拒绝且 can_retry=True，没有状态分支接住该样本，可能保留 INIT 或 NEXT_SQP。此项不是 HOCBF 推导错误，应在集成修复时补齐。

## perception 的判断

现在 `_perception` 只在 forward 入口执行一次，cost hidden、dynamic hidden 和 W 在 SQP 中固定；这符合“优化固定感知条件下 NLP”的语义。此前每轮改变 cost 权重的问题已经得到设计层面的修正。更准确说，固定的是网络输出，不是训练参数 theta（原先 SQP 也未执行 optimizer.step）。

网络输入可以 detach；输出应保留到网络参数的图。实测 perception 自身的动态网络反向可通过；当前主要梯度阻断发生在 QP 结果的 no_grad/detach 聚合处。

## 建议修复顺序

1. 统一初始化标志、QP返回契约和可微聚合，恢复最小前向/反向可运行性。
2. 确定采用全时间一致的时变递推，还是整个预测时域常系数；避免逐窗口常系数与时变 psi 定义混用。
3. 同时修正 q/G 方向，完成 N/T 的约束和 slack 布局迁移。
4. 加入低阶边界条件；明确相对阶和 soft/hard 安全语义，再改 warm start。
5. 用非恒定 gamma 跑 reference 对照，然后检查完整 MPC 梯度，最后进入多环境仿真。

运行：

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python .codex/workspace/barriernet_review/check.py
    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python .codex/workspace/barriernet_review/reference.py

`check.py` 为诊断脚本：捕获当前错误后，仅在测试实例上补 legacy flags 来继续检查张量代数，并用 mock QP 隔离梯度聚合。输出见 `results.json`。它不意味着当前原始主程序能完整运行。
