我认为你的方案是合理的，而且建议将**动力学模型预训练独立成一个完整的实验阶段**。预训练完成后冻结动力学网络，再进行 Cost Network 和 Barrier Network 的训练。

不过，采样方案上我有一个比较重要的建议：**不要完全依赖 MetaDrive 内置的 IDMPolicy 进行采样。** 需要有意识地覆盖 MPC 在紧急避障时可能产生的控制动作。

下面是我建议的第一版实验方案。

# 1. 实验总体设计

| 项目 | 建议配置 |
|---|---|
| 实验场景 | Seed 201–210 |
| 车辆模型 | 与当前 MLE 实验保持一致 |
| 控制周期 | 0.1 s |
| 采样策略 | IDMPolicy + 控制扰动 + 随机控制 |
| 数据规模 | 初期 5–10 万条状态转移 |
| 网络结构 | Residual MLP |
| 训练方式 | Offline Supervised Learning |
| 预测时域 | 1、3、5、10、15 steps |
| 优化器 | AdamW |
| 训练目标 | 单步动力学精度、多步递推精度、控制响应精度 |

整个过程分为三个阶段。

```text
Stage 1   MetaDrive 数据采集
                    ↓
Stage 2   Residual Dynamics 监督学习
                    ↓
Stage 3   多步预测与控制响应验证
                    ↓
          冻结 Dynamics Network
                    ↓
          接入 DiffMPC-CBF
```

# 2. 数据采集方案

## 2.1 采样策略

我检查了当前代码，你已经在 [env/config.py](/workspace/DiffMPC-CBF-Demo/examples/metadrive-parallel/experiments/ct-br-mle/env/config.py) 中预留了 IDMPolicy 的接口。

```python
config = get_config(
    num_scenarios=10,
    start_seed=201,
    use_policy=True,
)
```

但是，MetaDrive 内置 IDMPolicy 的默认目标速度为 30 km/h，即约 8.33 m/s，而且正常驾驶过程中很少主动执行极端转向动作。

如果全部使用它采样，很可能导致网络在正常行驶时非常准确，真正需要避障时却表现不佳。

因此建议采用三种采样策略。

| 采样方式 | 比例 | 目的 |
|---|---:|---|
| 原始 IDMPolicy | 30% | 正常驾驶、跟车、转弯 |
| IDMPolicy + Noise | 50% | 扩展正常驾驶附近的状态分布 |
| 随机控制序列 | 20% | 大转角、急刹车、转向饱和等极端工况 |

如果已有此前 MPC 的训练轨迹，也建议将其作为额外数据加入，因为它们最符合未来实际部署时的控制分布。

### IDMPolicy + Noise

设 IDMPolicy 产生的控制为 \(u_t^{IDM}\)，加入具有时间连续性的扰动。

\[
u_t=\operatorname{clip}
\left(u_t^{IDM}+\epsilon_t,u_{\min},u_{\max}\right)
\]

\[
\epsilon_t=\rho\epsilon_{t-1}
+\sqrt{1-\rho^2}\sigma\xi_t
\]

其中 \(\xi_t\sim\mathcal N(0,I)\)。

```python
rho = 0.85

sigma = np.array([
    1.5,                 # acceleration, m/s²
    np.deg2rad(10.0),    # steering, rad
])

noise = (
    rho * noise
    + np.sqrt(1 - rho**2)
    * sigma * np.random.randn(2)
)

u = np.clip(u_idm + noise, umin, umax)
```

这里的 `u_idm` 需要先转换到 MPC 的控制量空间。

另外，建议随机设置 IDM 的目标速度，例如 20、30、36、45 km/h，使数据覆盖当前 MPC 的 10 m/s 目标速度及其附近工况。

### Random Control

直接在 MPC 的控制范围内采样。

\[
a\in[-5,2.8]\ \mathrm{m/s^2}
\]

\[
\delta\in[-40^\circ,40^\circ]
\]

建议每隔 3–5 个控制步生成一个新的随机目标控制量，中间通过线性插值过渡，并保留部分突然转向、反向转向的样本。

这样能够同时覆盖平稳运动和快速动态响应。

---

## 2.2 特别注意控制量的一致性

这是数据采集过程中最容易出现问题的地方。

MetaDrive 内置策略输出的是

```python
action = [steering, throttle_brake]
```

而你的 MPC 使用的是

```python
control = [acceleration, delta]
```

两者不能直接混用。

根据当前 [worker.py](/workspace/DiffMPC-CBF-Demo/examples/metadrive-parallel/experiments/ct-br-mle/env/worker.py#L93) 的转换逻辑，可以使用以下逆映射。

```python
steer = np.clip(action[0], -1., 1.)
throttle = np.clip(action[1], -1., 1.)

delta = steer * np.deg2rad(ego.max_steering)

if throttle >= 0:
    a = 4 * f_engine * throttle / mass
else:
    a = 4 * f_brake * throttle / (mass * physics_dt)
```

这里的 `physics_dt` 是 MetaDrive 物理仿真步长，当前为 0.02 s，区别于 MPC 的 0.1 s。

我更推荐将 IDM 作为外部动作生成器，经过逆映射、扰动和 MPC 控制范围裁剪之后，统一调用现有的 `ctrl2act` 执行动作。此时环境自身应关闭自动 IDM 接管。

这样可以保证采样过程中使用的控制接口与以后 MPC 使用的接口完全一致。

**尤其不要使用实际速度差分 \((v_{t+1}-v_t)/\Delta t\) 作为加速度控制输入。** 它是车辆执行控制后的结果，会引入未来信息。

# 3. 数据集设计

## 3.1 状态与控制量

建议沿用上一次实验效果较好的七维状态。

\[
\boxed{
x_t=[p_x,p_y,\psi,v,v_y,r,\delta_{t-1}]
}
\]

\[
\boxed{
u_t=[a_t,\delta_t]
}
\]

| 变量 | 含义 |
|---|---|
| \(p_x,p_y\) | 世界坐标位置 |
| \(\psi\) | 航向角 |
| \(v\) | 速度大小 |
| \(v_y\) | 车体坐标系横向速度 |
| \(r\) | 横摆角速度 |
| \(\delta_{t-1}\) | 上一时刻实际执行转角 |

其中横向速度可以这样获取。

```python
psi = ego.heading_theta
vx_world, vy_world = ego.velocity

vy = (
    -np.sin(psi) * vx_world
    + np.cos(psi) * vy_world
)

yaw_rate = ego.body.getAngularVelocity()[2]
```

建议额外保存原始世界坐标速度向量，便于后续重新构造数据集。

## 3.2 数据存储结构

每个 episode 独立保存。

```python
episode = {
    "seed": seed,
    "states": states,        # (T+1, 7)
    "controls": controls,    # (T, 2)
    "actions": actions,      # (T, 2)
    "terminated": terminated,
    "crash": crash,
    "out": out,
}
```

注意以下几点。

- 保留完整连续轨迹，后续可以构建多步训练样本。
- 排除受到碰撞冲量影响的状态转移。
- 保留出界之前的大转角、高风险样本。
- 不允许训练窗口跨越 episode。
- 摄取不同随机扰动种子的轨迹，避免反复采集相同的确定性 IDM 数据。

# 4. 动力学残差建模

我建议第一版直接沿用之前验证过的形式。

## 4.1 基础动力学模型

使用车体坐标系中的惯性运动作为基础模型。

\[
v_x=\sqrt{\max(v^2-v_y^2,\varepsilon)}
\]

\[
f_{\mathrm{base}}=
\begin{bmatrix}
v_x\Delta t\\
v_y\Delta t\\
r\Delta t\\
v+a\Delta t\\
v_y\\
r
\end{bmatrix}
\]

这里假设车辆处于正常前进工况。

## 4.2 监督学习标签

首先将真实位置变化投影到当前车辆坐标系。

\[
\begin{bmatrix}
\Delta x_b\\
\Delta y_b
\end{bmatrix}
=
R(-\psi_t)
\begin{bmatrix}
p_{x,t+1}-p_{x,t}\\
p_{y,t+1}-p_{y,t}
\end{bmatrix}
\]

构造真实状态转移标签。

\[
y_t=
\begin{bmatrix}
\Delta x_b\\
\Delta y_b\\
\operatorname{wrap}(\psi_{t+1}-\psi_t)\\
v_{t+1}\\
v_{y,t+1}\\
r_{t+1}
\end{bmatrix}
\]

最终网络学习

\[
\boxed{
y_t^{\mathrm{res}}
=
y_t-f_{\mathrm{base}}(x_t,u_t)
}
\]

预测时

\[
\hat y_t
=
f_{\mathrm{base}}(x_t,u_t)
+
f_\theta(x_t,u_t)
\]

再通过旋转矩阵恢复世界坐标系的位置，并令下一时刻的历史转角为当前执行转角。

该设计的好处是模型不需要学习道路位置、地图形状以及全局航向角与动力学之间无关的关系。

# 5. 神经网络设计

建议直接复用上一次实验的网络规模。

```python
class ResidualDynamics(nn.Module):

    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(16, 48),
            nn.SiLU(),
            nn.Linear(48, 48),
            nn.SiLU(),
            nn.Linear(48, 6),
        )
```

输入特征使用之前验证过的 16 维特征。

```python
features = torch.stack([
    v, vy, r, delta_prev, a, delta,
    vy * r,
    vy.square(),
    r * v,
    delta * v,
    a * delta,
    a.abs(),
    delta.abs(),
    v.square(),
    delta - 0.1 * vy,
    delta_prev - delta,
], dim=-1)
```

输入和残差输出分别进行标准化。

\[
\tilde z=\frac{z-\mu_z}{\sigma_z}
\]

\[
\tilde y^{res}=
\frac{y^{res}-\mu_y}{\sigma_y}
\]

归一化参数只使用训练集计算，并通过 `register_buffer` 与模型一起保存。

由于后面需要接入 SQP，激活函数建议保持 SiLU。正式接入前，可以将绝对值特征替换为平滑近似，并重新验证控制梯度。

具体实现可以直接参考之前的 [transition.py](/workspace/DiffMPC-CBF-Demo/.codex/workspace/mle_gap/transition.py)。

# 6. Loss 与训练流程

我建议第一版不要加入太多复杂的 Loss。

## 阶段一：单步监督学习

\[
\mathcal L_{\mathrm{one}}
=
\operatorname{SmoothL1}
\left(
f_\theta(\tilde z_t),
\tilde y_t^{res}
\right)
\]

```python
loss = F.smooth_l1_loss(
    pred_residual,
    target_residual,
    beta=0.2,
)
```

推荐初始超参数。

| 参数 | 数值 |
|---|---:|
| Batch size | 512 |
| Learning rate | 0.003 |
| Weight decay | \(10^{-5}\) |
| Epoch | 50–100 |
| Optimizer | AdamW |
| Scheduler | CosineAnnealingLR |
| Early stopping patience | 10 |

## 阶段二：多步递推微调

当单步模型收敛后，再考虑加入多步损失。

\[
\hat x_{t+j+1}
=
f_{\mathrm{dyn}}(\hat x_{t+j},u_{t+j})
\]

\[
\mathcal L_{\mathrm{roll}}
=
\frac1H
\sum_{j=1}^{H}
\operatorname{SmoothL1}
\left(
W(\hat x_{t+j}-x_{t+j})
\right)
\]

其中航向角误差需要进行 wrap，\(W\) 用于平衡不同物理量的尺度。

最终

\[
\mathcal L=
\mathcal L_{\mathrm{one}}
+\lambda\mathcal L_{\mathrm{roll}}
\]

建议从 \(H=5,\lambda=0.1\) 开始尝试，学习率降低到 \(3\times10^{-4}\)。

不过，如果单步训练得到的多步递推精度已经足够好，可以直接跳过第二阶段。

**第一版暂时不建议加入 Barrier Loss、Tracking Loss 或直接针对最低余量的 Loss。** 先让动力学网络尽可能准确地描述物理运动，保持各个网络的职责独立。

# 7. 数据集划分与验收标准

尽管你只研究这 10 个场景，我仍然建议第一版按照场景划分。

| 数据集 | Seed |
|---|---|
| Training | 201–207 |
| Validation | 208 |
| Testing | 209–210 |

不要随机打乱所有状态转移后直接划分数据集，否则相邻状态极其相似，容易得到过于乐观的验证结果。

最终确定模型结构之后，可以进行十折交叉验证，再使用全部十个场景的数据训练最终部署模型。

## 建议验收标准

以下是结合上次实验结果给出的初步目标，并非硬性理论要求。

| 指标 | 第一版目标 |
|---|---:|
| 单步位置 MAE | < 0.01 m |
| 单步航向 MAE | < 0.2° |
| 单步速度 MAE | < 0.05 m/s |
| 5 步位置 MAE | < 0.05 m |
| 15 步位置 MAE | < 0.15 m |
| 15 步最低道路余量 MAE | < 0.10 m |
| 大转角下一步道路余量 MAE | < 0.03 m |

另外，必须单独统计以下工况。

- \(|\delta|>20^\circ\)
- \(|\delta_t-\delta_{t-1}|>10^\circ\)
- 高速转弯
- 紧急制动
- 转向方向发生反转

最后再使用少量相同初始状态、不同控制动作的分叉仿真，检查网络对控制输入扰动的响应是否准确。

这对于未来接入 SQP 尤其重要。

---

# 8. 建议的实验目录

可以新建一个独立实验，例如 `dyn-pretrain`。

```text
dyn-pretrain/
├── env/
│   ├── config.py
│   └── collector.py
├── collect.py
├── dataset.py
├── dynamic.py
├── trainer.py
├── main.py
├── evaluate.py
└── config.py
```

其中 `dynamic.py` 最好直接按照后续 DiffMPC 使用的接口设计，避免预训练完成后重新编写一套动力学方程。

---

**我的最终建议是，你目前的方案完全可以开始实施。**

第一版就做最简单的组合。

> IDM 混合扰动采样 + 七维车辆状态 + 惯性模型残差 + 16-48-48-6 MLP + 单步 SmoothL1Loss。

暂时不需要引入 RNN、Transformer、复杂的轮胎动力学或者额外的安全性损失。此前实验已经证明这个规模的模型具有很强的拟合潜力。

这一阶段最重要的是**数据覆盖范围、控制量映射一致性以及多步预测能力**。这三点做好之后，再考虑进一步增加模型复杂度。