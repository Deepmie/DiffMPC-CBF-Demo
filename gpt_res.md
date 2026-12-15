**你的 `perception → 固定权重 → 组装 W → 计算约束和 Jacobian` 总体结构成立，但当前实现还不正确。主要问题是时变 gamma 的递推缺少时间移位，以及传入 QP 的 HOCBF 不等式方向反了。**

我阅读了 :codex-file-citation{path="/home/deepmiemie/Projects/workspace/DiffMPC-CBF-Demo/refpaper/BarrierNet.pdf" purpose="source"}，并对当前代码做了独立张量验证。详细记录在[审查报告](/home/deepmiemie/Projects/workspace/DiffMPC-CBF-Demo/.codex/workspace/barriernet_review/REVIEW.md)。

**1. 固定 perception 的方向正确，但需要区分两种“固定”。**

当前 `_perception()` 在每次 MPC 入口执行一次，SQP 内复用 hidden 和 gamma，解决了此前每轮改变目标的问题。

不过：

- **SQP 迭代间固定**：整张 gamma 张量不随优化迭代改变。
- **预测时间轴上固定**：要求 \(p_t^{(i)}=p_{t+1}^{(i)}\)。

你实现了前者，但网络输出仍可以沿预测时间变化，不能按后者展开递推。更准确地说，这里固定的是**网络输出**；网络训练参数本来就不会在 SQP 内更新。

论文印刷页 2294 的 Corollary 1 确实讨论了先确定 penalty、再将其作为分段常数构造 dCBF，但同时要求线性 class-\(\mathcal K\) 函数和低阶安全集合条件。论文主要使用连续时间导数，你的差分形式属于离散推广，不能直接继承全部安全保证。

**2. 你的二阶递推定义合理，但 `get_highorder_weight()` 没有实现它。**

令 \(a_t^{(i)}=1-p_t^{(i)}\)。根据你给出的定义：

\[
\psi_1(t)=b_{t+1}-a_t^{(0)}b_t,
\]

因此

\[
\begin{aligned}
\psi_2(t)
&=\psi_1(t+1)-a_t^{(1)}\psi_1(t)\\
&=a_t^{(1)}a_t^{(0)}b_t
-\left(a_{t+1}^{(0)}+a_t^{(1)}\right)b_{t+1}
+b_{t+2}.
\end{aligned}
\]

正确权重是：

\[
\boxed{
w_t=
\left[
(1-p_t^{(1)})(1-p_t^{(0)}),
-\left(1-p_{t+1}^{(0)}\right)-\left(1-p_t^{(1)}\right),
1
\right]
}
\]

而当前 [get_highorder_weight](/home/deepmiemie/Projects/workspace/DiffMPC-CBF-Demo/src/diffmpc_cbf/system.py:136) 只移动最后的系数轴，没有读取下一时刻的低阶权重，实际上用了 \(p_t^{(0)}\) 代替 \(p_{t+1}^{(0)}\)。

实测反例：

| 输入 | 当前结果 | 正确结果 |
|---|---|---|
| \(p_t^{(0)}=.2,\ p_{t+1}^{(0)}=.4,\ p_t^{(1)}=.3\) | \([.56,-1.5,1]\) | \([.56,-1.3,1]\) |

一般递推应当是：

\[
w_{i+1,t}
=
\operatorname{padLeft}(w_{i,t+1})
-(1-p_t^{(i)})\operatorname{padRight}(w_{i,t}).
\]

这也意味着：**最高阶约束只有 \(T+1-m\) 行，不代表所有阶的 gamma 只需要这么多时间点。** 二阶时，第一层 penalty 需要 \(T\) 个时间点，第二层需要 \(T-1\) 个。可以统一输出 `[B,T,nb,m]`，忽略各高阶层不用的尾部元素。

另外，GammaNetwork 初始化时末层权重全零，输出在时间上相同，会暂时掩盖这个错误。

**3. 你的 \(Wb\) 和 \(WJ\) 思路正确，但 QP 中需要负号。**

在一次 MPC 内固定 \(W\)，令软约束为

\[
c(z)=Wb(x)+s\ge0.
\]

则你写出的

\[
J_c=W\,\operatorname{blkdiag}(b_x(x_k)c_{x,\tau})
\]

确实是状态/控制部分的 Jacobian。当前代码的 scatter 带状布局和 `diag_embed/permute` 乘法也正确，测试与直接计算的 \(WJ\) 完全一致。

但求解器使用的是

\[
G\Delta z\le q,
\]

所以应组装为：

\[
\boxed{
q=Wb+s,\qquad G_{\tau}=-WJ,\qquad G_s=-I.
}
\]

当前代码却是：

- [零阶项](/home/deepmiemie/Projects/workspace/DiffMPC-CBF-Demo/src/diffmpc_cbf/diffmpc_cbf_parallel.py:449)：`q = -Wb + slack`
- [一阶项](/home/deepmiemie/Projects/workspace/DiffMPC-CBF-Demo/src/diffmpc_cbf/diffmpc_cbf_parallel.py:488)：`G_state = +WJ`

因此实际约束的是 **\(Wb\le s\)**。这两个表达式彼此导数一致，但与期望的安全不等式相反，必须同时修改。

**4. 仅约束最高阶，仍不足以保证安全。**

即使修好上述两项，二阶还需要低阶初始条件：

\[
b_0\ge0,\qquad \psi_1(0)\ge0.
\]

例如取所有 penalty 为 \(0.5\)，并令

\[
[b_0,b_1,b_2]=[1,-0.1,-0.3].
\]

此时 \(\psi_2(0)=0.05\ge0\)，但下一步已经不安全；缺失的是 \(\psi_1(0)=-0.6\ge0\)。离散高阶屏障同样依赖低阶集合的初始条件。[相关研究第 2 节](https://globals.ieice.org/en_transactions/fundamentals/10.1587/transfun.2024MAP0003/_f)

每次 MPC 重新生成 gamma 后，这些条件需要重新验证。加入 slack 后，也应区分“软约束可行”和“硬安全满足”。

此外，当前模型的转角 \(\delta_t\) 已经影响 \(b(x_{t+1})\)。测试得到邻车和道路屏障对转角的一步导数非零，所以不能未经相对阶分析就把所有屏障统一解释为论文中的“相对阶二”。二阶差分可以作为轨迹约束，但需要单独说明其安全依据。

**5. 当前代码还有几处直接影响运行、训练的问题。**

| 问题 | 影响 |
|---|---|
| `reset()` 改成 `_first_update`，更新函数仍访问 `_first_one/_first_two` | 新实例直接抛 `AttributeError`，已复现 |
| 最后一次 QP 返回四项，`forward()` 仍解包三项 | 一旦进入 converged 分支就报错 |
| QP 解在 `no_grad` 内 `detach` 后写入返回缓存 | gamma 网络收不到经过优化解的梯度，已验证 |
| HOCBF 行数变成 \(T+1-m\)，但尾部 slack 的 `G=-I` 仍保留、`q=0` | 值与 Jacobian 不一致，产生额外的 \(\Delta s\ge0\) 约束 |
| `_reconstruct()` 仍按旧标量 gamma 的一阶 CBF 初始化 slack | 不能保证新 HOCBF 初值可行 |

建议先修这些运行与梯度问题，再修递推、符号和约束维度，最后加入低阶条件并验证闭环安全。

我在工作区提供了一个[独立参考实现](/home/deepmiemie/Projects/workspace/DiffMPC-CBF-Demo/.codex/workspace/barriernet_review/reference.py)，已通过 **一至三阶的递推一致性、状态 Jacobian 有限差分、gamma 梯度有限差分**检查。尚未接入主算法；本次未修改根目录源码，也未进行完整 MetaDrive 仿真。