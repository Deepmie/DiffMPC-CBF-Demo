# 对照设计与复现

## 代码与输入

本次以当前工作树的 [DmcfAdad](../../../src/diffmpc_cbf/dmcf_adad.py) 和 [dy-ctbr-mle](../../../examples/metadrive-parallel/experiments/dy-ctbr-mle/main.py) 为准。实验原始求解器文件 SHA-256 为 `e164d1fb68bb8001b68edc598736e0a40bebab5e5148085ff737456e4c0ef73d`。[补丁](active.patch) 只给求解器增加可选的 active 线搜索，保留默认 dynamics。可在仓库根目录用 `git apply --check .codex/workspace/active_hessian/active.patch` 检查适用性。没有应用到源目录。

[实验副本](diffmpc_cbf_cp/dmcf_adad.py) 还把动力学及 barrier 二阶张量的乘子加权提取为 `_constraint_blocks`，便于对照两种计算顺序。[probe.py](probe.py) 中设置 `fast=False` 时沿用主代码先逐输出计算二阶张量、再加权的实现。CPU 回放、闭环和灵敏度使用 `fast=True`，先加权求和再自动微分，同时显式构造代价 GN。GPU 测试使用 `fast=False`。加速路径依赖当前模型逐时刻可分和固定的参数，不适用于任意跨时刻耦合的网络。

- T=15，状态 7 维，控制 2 维，5 组 barrier，m=2，步长 0.1 秒，float64。两个 slack 权重均为 1000。按主入口采用动态残差内嵌、平滑控制特征、`dynamic_hidden='nouse'`、`only_grad=True`。Cost 与 Gamma 使用种子 42 初始化。冻结的动力学权重从当前 `log/dy-ctbr-mle/predym/ckpt/pretrain_latest.pt` 复制为 [dynamics.pt](dynamics.pt)，附 [校验值](weights.sha256)。旧实验的动力学文件哈希不同，旧的 epoch 4 整体权重在原路径缺失。此处不混用两代统计。
- [固定帧](compare.py) 共 180 个。冷启动为 [IDM 数据](../dy_convergence/data) 中 seed 203–212 各等距取 12 个记录，暖启动为旧控制器在 203–207 第 5、15、…、115 步保存的 60 组观测和缓存。暖启动缓存来自旧 active 轨迹，可能偏向该控制器。各臂独立重建相同初值和参数。帧间相关，不能按 180 个独立场景解释。
- [闭环](drive.py) 用 MetaDrive 0.5.0 单环境分别跑 seed 203–207，复用当前环境的路径、车流预测及动作换算。每个控制器从重置开始使用自己的缓存和动作，遇终止或截断退出，上限 500 步。与 Trainer 一样，失败步也执行返回的动作。单环境使用模拟器直接读取的自车状态。浮点精度、批内同步和仿真分支可能导致与并行训练轨迹不同。各臂后续状态不同，闭环步数不能逐帧配对。
- [GPU 复核](batch.py) 使用同样的 180 个固定状态，每批 5 个，36 批，交替测试顺序。两张 RTX 4090 各跑 18 对，分别预热并检查反向梯度有限，正式计时只算同步后的前向，不含初始化和输入读盘。批内困难样本会拖长整批求解。CPU 多进程并发计时受负载影响，均未做实时性保证。

## 收敛与校正

最多 80 轮 SQP，每轮最多 8 次求步，正则从 1e-4 开始，无整轮重启。表中的 calls 统计进入 `_forward` 的次数，含正则重试，可能大于 80。失败样本计入均值。20 次内收敛按完整运行中实际用掉的 calls 统计。QP 和 NLP 判据沿用主代码，CPU 对返回点重新组装约束和一阶项。成功样本的等式、正部不等式、驻点、互补、负乘子和末步六项无穷范数均须小于 1e-3。GPU 复核使用最终缓存的一阶项和成功时保存的乘子与末步。状态 1 表示收敛，3 表示迭代上限，5 表示没有下降方向，8 表示 QP 未通过检验且重试耗尽。

`dynamics` 在试探点修正非线性动力学缺陷并恢复最小非负松弛。两步之间插入 [`_active_correct`](diffmpc_cbf_cp/dmcf_adad.py#L408) 即为 `active`。对尚未接受步长的样本，用 0.001 到 999.999 之间的乘子筛选接近绑定且不依赖正松弛的 HOCBF 行。按线性化动力学构造控制到状态及控制的映射 Z，在未饱和控制上用 1e-7 正则的最小二乘逼近线性预测余量。控制裁到边界，校正范数须小于原试探步的一半，随后再修动力学并恢复 slack。两组共用 merit 与 Armijo 接受判据。`eligible` 记录满足乘子筛选的线搜索轮数，无法说明所有候选校正都获接受。`backtracks` 记录发生过缩步的搜索轮数。

主对照沿用入口 `qp_objective_scale=1`。固定帧以及闭环的附加对照只将此值改为 10，等比缩放正则后的 QP 目标和内点容差，乘子还原后按原尺度检查，未添加 `qp_retry_scale`。两种缩放均保留原相对 slack 代价。

## Hessian 与局部灵敏度

[论文附录 A.3](../../../refpaper/Differentiable%20nonlinear%20model%20predictive%20control.pdf#page=18) 给出 GN 公式。[当前代价](exp/system.py#L35) 采用参考系内纵横误差、航向差、速度差、加速度和转角。单次求解内参考和网络权重固定，航向误差避开 ±π 跳点时局部仿射，[显式 JᵀWJ](curvature.py) 等于目标函数 Hessian。slack 另加二次项，终端占位控制保留数值对角。因此该任务中 `two_order_mode='none'` 就能表示 GN 数学基线。

约化法额外用上一轮乘子加权真实动力学和 HOCBF 曲率。设 Q 为基础代价 Hessian、H 为完整拉格朗日 Hessian。对 Zᵀ(H−0.02Q)Z 做特征值非负截断并回填控制块，状态控制块保留 0.02Q。无截断时，沿齐次动力学切空间的二次型与 H 一致。完整 H 在局部解处可能不定，不能直接送入要求凸性的 QP 求解器。

[validate.py](validate.py) 在 45 个重建初值上核对 GN 和代价自动微分。在 seed 203 的 6 个初值上另用非零测试乘子，分别核对整个时域的标量拉格朗日函数自动微分与组装 H、当前源实现的约化矩阵与加速路径。最大绝对误差依次为 3.55e-15、3.55e-15、7.96e-13，见 [matrix.txt](results/matrix.txt)。

[论文 Remark 3 和第 4 节](../../../refpaper/Differentiable%20nonlinear%20model%20predictive%20control.pdf#page=6) 及 [cursor_res.md](../../../cursor_res.md) 都提醒应区分求解和求导。当前 `_perception` 在整个 SQP 之前只运行一次。γ 和权重相对于本次优化变量为常量，计算网络参数偏导时仍需保留梯度。若改为随决策轨迹更新 γ，就要另计其导数和跨时刻项。

[局部灵敏度](sensitivity.py) 按 [旧实验](../hessian_compare/README.md) 的 45 个位置重新取样，含 30 个冷启动和 15 个暖启动。前向使用 reduced + active、缩放 1。删去占位变量后，取 217 个真实变量及 112 条等式，加上乘子大于 1e-5 且余量小于 1e-5 的不等式。用完整 H 精化原始对偶解，若违反遗漏行则补入后重试。要求 KKT 残差小于 1e-8，非活跃余量、活跃乘子、约束 Jacobian 最小奇异值和切空间最小特征值均大于 1e-9。

在同一精化点，分别用完整 H、GN、约化回填、约化加末次正则解转置 KKT 系统。另记录原停止点的实际 ImplicitStep 反向。参数方向为 Cost 末层偏置 (0,1,0,0.5,0,−0.5) 和车辆、道路 γ 网络各自第一个末层偏置同步变化。中心差分用 1e-4 与 5e-5 两档，在固定活跃集上重解非线性 KKT。相对误差为首步加速度及转角对两方向的 2×2 导数矩阵与小步长差分之差的 Frobenius 范数，除以差分矩阵范数与 1e-8 中较大者。截断组按 max|Zᵀ(H_reduced−H)Z| > 1e-7 划分。该检验只覆盖局部解分支，未检验跨活跃集、多解跳转、动力学训练或长期训练效果。

## 复现

在仓库根目录执行以下命令。脚本使用现有虚拟环境、MetaDrive 资源以及相邻实验保存的输入，重写本实验 results，不启动 Trainer。可用环境变量 WORKERS 和 DEVICE 指定 CPU 进程数和 CUDA 设备。

```bash
cd .codex/workspace/active_hessian
bash reproduce.sh
```

只复核已有统计可执行 `../../../.venv/bin/python -B summary.py`。全部原始记录在 [results](results/)。

对缩放 10、active、seed 204 单独重跑一次。逐步断言控制、状态码、场景进度、碰撞和出界标记与原闭环一致。[trace 记录](results/trace_scale10_active_204.jsonl) 中的 h0 和 h1 是当前及下一预测时刻的原始 barrier 值，slack_max 为各 barrier 在整个时域的两类松弛变量中最大值。前三列对应车辆，后两列对应道路。车辆按距离排序，列索引不保证跨帧跟踪同一车辆。车辆 barrier 是椭圆模型的无量纲量，不能直接解释成距离。

本次闭环执行期间进程收到终止信号。对未完成的 16 条轨迹从相同初态重跑，去除计时字段后所有重叠记录完全一致，见 [重跑核对](results/replay_check.txt)。统计只使用完整轨迹。
