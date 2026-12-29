# 动力学残差内嵌后的 SQP 收敛性实验

[候选补丁](sqp_convergence.patch) 只涉及 DmcfAdad、新的曲率与校正函数、实验动力学和 main.py。按 AGENT_READ.md 留在独立副本，未改动源目录、模型、训练损失或原日志。补丁对现有其他调用保留默认行为，只在本实验打开新选项。已用 git apply --check 校验。

## 实验口径

实验使用用户已修复的内嵌 DymNet、dynamic_hidden='nouse'、原预训练权重、T=15、float64、m=2、slack_weight=[1000,1000] 和 0.1 秒控制周期。固定 torch 随机种子 42。除 trained 外使用初始化的 Cost 和 Gamma。CPU 测试用独立单环境运行，按每个时刻的观测和缓存求解。GPU 测试覆盖了批处理、缩小批量和反向传播。未进行多轮训练。

[汇总数据](results/summary.txt) 的 calls 是外层调用 _forward 的次数，包括正则化重试，不等同于内点法迭代数。各组没有放宽 QP 和 SQP 收敛判据。原训练日志 epoch 0–3 的 sqp_sr 是 64.51%、63.96%、64.79%、65.69%。训练日志的场景进度和缓存与离线试验不同，不能将它与固定状态混作严格配对结果。

## 冷启动消融

每个 seed 从 MetaDrive 的 IDM 驾驶轨迹每 5 步记录一次，再在记录中等距取 12 个时刻。每次重置 MPC，控制初值为零。203–207 的 60 个状态用于调试，另取同组剩余 123 个状态和 208–212 的 60 个状态复核。后者只表示与调试场景分离，不能据此主张动力学训练集外泛化。

| 203–207 的配置 | 收敛 | 平均 calls |
|---|---:|---:|
| 当前原实现 | 23/60 | 58.05 |
| 仅将 QP 目标除以 10 | 24/60 | 62.03 |
| 缩放、平滑控制特征 | 41/60 | 59.95 |
| 缩放、约化曲率、全部校正，保留 abs | 36/60 | 41.35 |
| 缩放、平滑、约化曲率 | 56/60 | 16.40 |
| 再校正动力学和松弛量 | 56/60 | 16.28 |
| 再校正活跃的安全约束 | 60/60 | 12.90 |

基线有 5 次 QP 失败、9 次线搜索失败、23 次达到迭代上限。仅缩放后这三项分别为 0、11、25。还有大量非线性优化失败需要处理。208–212 相同初值下原实现 20/60，核心改动版 60/60。

## 完整闭环及独立复核

核心改动版使用统一缩放 10、平滑、约化曲率和全部校正，仍用原返回逻辑，每次最多 80 次 SQP 迭代。各场景最多 500 步。数据保存在 results/active*.txt。results/final*.txt 是较早的对照版本，只做动力学校正和松弛量恢复，文件名沿用当时实验记录。

| Seed | 收敛步数 | 场景完成度 | 结果 |
|---:|---:|---:|---|
| 203 | 234/234 | 97.94% | 到达 |
| 204 | 276/276 | 98.17% | 到达 |
| 205 | 255/255 | 97.94% | 到达 |
| 206 | 127/130 | 59.59% | 出界 |
| 207 | 261/261 | 97.86% | 到达 |

按 Trainer 先按场景算比例再取均值为 99.54%，合并所有步为 99.74%。206 的第 75、112、120 步失败。第 125–129 步都收敛，转角在接近正负 40 度的边界上切换，最后出界。收敛只说明满足当前软约束优化的数值条件。

在相同的前 36 步闭环预算下，基线合计 97/180，增加返回点检查和 QP 重试的改进版 180/180。两组从相同初始条件独立驾驶。另选核心改动版每个 seed 的第 5、15、…、115 步冻结观测和 warm start 进行配对测试，原版 36/60，改进版 60/60。该状态分布来自改进版，见 [warm.ndjson](results/warm.ndjson)。加载用户 epoch 3 的完整权重，在 208–212 冷启动复测，原版 19/60，改进版 60/60，见 [trained.ndjson](results/trained.ndjson)。

## 补丁实现和边界

1. 等比缩放正则化后的 Q 和 p，内层 eps 一起缩放，乘子还原后再按原尺度检查。默认试 10，仅失败的子问题用 100 重试。没有降低 slack 的相对惩罚。
2. 只在实验配置启用 smooth_control_abs，将 DymNet 的两个绝对值特征替换为 sqrt(u²+ε²)，加速度取 0.01，转角取 0.003 rad。该项会轻微改变模型，网络参数保持冻结。[预训练集回放](results/model.txt) 的 3463 个有界 15 步窗口中，平均末端位置误差从 0.34776 m 变为 0.34745 m，P95 从 0.88852 m 变为 0.88853 m。
3. 原 heading 仍为自行车模型近似，方向向量的第 5 列现在代表横摆角速度。新方法用上次对偶变量加权真实动力学和 HOCBF 的二阶导数，通过线性动力学消元将曲率投影到 30 维控制空间。保留 2% 基础代价 Hessian，将剩余约化曲率的负特征值截到零，写回控制块。它是凸化近似。当前实现要求逐时刻可分的模型和二阶 HOCBF。
4. 线搜索中校正非线性动力学误差。用乘子筛出活跃且未依赖正松弛量的 HOCBF 行，在控制边界内做带正则化的最小二乘校正。将软约束松弛量恢复为当前轨迹所需的最小非负值。仍用原 merit 函数和 Armijo 判据接受候选点。
5. 原逻辑在检查 zeta 后又返回 zeta + delta。243 个状态中 242 个通过原迭代点检查，使用同一组乘子复算，47 个在额外步后驻点残差超过 0.001。该现象不表示不存在其他符合条件的乘子。补丁前向直接返回已检查点，反向沿用原隐式 QP 导数，冻结曲率校正的导数。梯度属于近似，未进行完整训练效果验证。
6. 返回点修正和 QP 重试后 242/243 通过。将初始正则全局提高到 0.1 仍是 242/243，失败样本发生变化。最终补丁仅对到达迭代上限的样本从同一初值、同一 Cost 和 Gamma 用 0.1 正则再试一轮，最多增加 80 次外层迭代。若第二轮也失败则恢复第一次结果。243 个状态只有一个触发重启，全部通过独立残差复核，见 [verifycheckedrestart.ndjson](results/verifycheckedrestart.ndjson)。数组依次为等式、正部不等式、驻点、互补、负乘子、步长的无穷范数。
7. [三个失败快照](results/failed.ndjson) 在最终补丁下都通过，只有第 112 步触发重启。新动作未滚入后续快照。完整闭环表对应核心改动版，不能当作含返回点修正和重启的完整闭环。补丁提高了最坏时延预算，若有实时要求可关闭 restart_reg。批内残余样本仍会造成额外计算。

## 复现

在仓库根目录执行下列命令。先前保存的 IDM 快照可以直接复用，重新运行 collect 会覆盖本目录对应数据。测试不启动原训练入口，其初始化会重建训练日志目录。

```bash
cd .codex/workspace/dy_convergence
source runenv.sh
uv run --no-sync python summary.py
# 如需重新采集，依次运行各个 seed
for seed in {203..212}; do uv run --no-sync python collect.py "$seed"; done
for mode in base scale smooth newtonactivesoc smoothnewton smoothnewtonsoc smoothnewtonactivesoc; do
  uv run --no-sync python evaluate.py "$mode" 8
done
uv run --no-sync python holdout.py
uv run --no-sync python unseen.py base 8
uv run --no-sync python unseen.py smoothnewtonactivesoc 8
uv run --no-sync python verify.py checkedrestart
uv run --no-sync python trained.py
uv run --no-sync python batch_check.py cuda:2
uv run --no-sync python mixed.py cpu
uv run --no-sync python mixed.py cuda:2
# 完整闭环示例，最后一条命令使用补丁的全部配置
uv run --no-sync python -u probe.py smoothnewtonactivesoc 203 500
uv run --no-sync python -u probe.py smoothnewtonactivesoccheckedrestart 203 500
```

GPU 编号按可用设备替换。混合批测试同时放入正常状态和需要重启的状态，CPU 与 CUDA 均只有第二个样本触发重启，第一个控制与独立求解一致，反向梯度有限。见 [GPU 日志](results/mixedcuda.log) 和 [批量缩小日志](results/gpu_checked.log)。
