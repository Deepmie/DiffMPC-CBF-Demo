# dy-ctbr-mle 训练诊断

本目录按 AGENT_READ.md 使用当前源文件的独立副本。原始数据、日志和 checkpoint 只读。求解器副本增加了可选残差记录和停滞阈值开关，默认阈值仍是 12。实验采用 CPU、float64、单环境，固定 seed 203 的闭环用初始 cost 和 gamma 以及预训练动力学，未重跑 10 环境 GPU 训练。

## 证据

* [replay.txt](replay.txt) 包含 log/ct-br-mle/tsb 的 epoch 0–7 和检查点比对。预训练权重全部一致。cost 输出层的转角代价一行权重和偏置仍严格为零。sqp_sr 是每个场景各自收敛比例的均值。日志未记录逐步状态码，不能定位所有失败。
* [latest.txt](latest.txt) 使用最新策略权重、8 m/s、T=15、无障碍、左右各 4 m 余量、相同 heading 近似。第 1 行是故意传 6 维的反例，现有 Trainer 已补齐第 7 维。随后 7、8 列按零起始编号表示加速度、转角。左右目标均能收敛，原模型的首拍转角近零，改为动力学方程内部逐行计算残差后分别为 +0.19449 和 −0.20661 rad。cost grad 表示首拍转角对代价网络参数的梯度绝对值之和。
* [replay.txt](replay.txt) 的回放按策略和环境编号分组，相邻终态和初态最大差超过 1e-4 即分段。在 3463 个动作满足 MPC 上下限的 15 步重叠窗口中，首拍使用记录动作，随后仍输入记录动作。固定首拍残差与逐拍重算的末端位置误差均值为 2.861 和 0.348 m，航向绝对误差均值为 36.52 和 2.12 度。属于预训练集的开环诊断，实际 MPC 用热启动首拍计算固定残差。
* [orig.txt](orig.txt) 记录 78 次闭环控制，63 次 CONVERGED，15 次 FAILED，最大绝对转角约 2.54e-21 rad，最终撞车。第 61 和 64–77 步的状态、参数和优化前缓存保存为 orig_203_*.pt。calls 包括正则化重试。失败时被置零的 QP 增量不能用于解释实际残差，应看 [test_orig.txt](test_orig.txt) 的 QP 检验数据。
* [scale1.txt](scale1.txt) 和 [scale10.txt](scale10.txt) 只检验上述 15 个快照的首个 QP。原配置 1 个通过，12 个因连续 12 次未刷新最优值提前退出，2 个用满 40 次。仅延长停滞容忍度到 40 时通过 4 个，见 [delay1.txt](delay1.txt)。将正则化后的 Q 和 p 同除以 10、内部 eps 同除以 10、返回的等式及不等式乘子乘回 10，15 个全部通过。保留原尺度的外层 QP 残差检查和 SQP 收敛判据。约束和 slack 相对代价不变。
* [scaled_steps.txt](scaled_steps.txt) 对这些快照独立重跑完整 SQP，缩放后 15 个均收敛。第 61 步加速度从 +2.8 变为 −5 m/s²。未将新动作滚入后续快照。不能据此推断修复后的闭环到达率。
* [embednone.txt](embednone.txt) 只测试前 24 步，逐拍嵌入网络并关闭 heading 近似，未缩放，出现一次线搜索失败和三次迭代超限。对第 61 步的原始快照，嵌入网络后仍有 [QP 失败](test_embednone.txt)，加入缩放后出现 [线搜索失败](fullembednone.txt)。应再检查模型局部导数、非光滑输入及曲率近似。分别验证转向和数值修正后仍需联合闭环评估。

## 复现

在仓库根目录执行以下命令。现有快照可直接用于 scaling 和 allsteps。重新运行 probe 会在本目录重写同名快照。

```bash
cd .codex/workspace/dy_sqp_check
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/../../../thirdparty/metadrive"
uv run --no-sync python replay.py
uv run --no-sync python latest.py
uv run --no-sync python probe.py orig 203 100
uv run --no-sync python variants.py 61 orig,1000 orig,1000,latest consistent,1000 embednone,1000
uv run --no-sync python scaling.py 1
PATIENCE=40 uv run --no-sync python scaling.py 1
uv run --no-sync python scaling.py 10
for i in 0 1 2 3; do uv run --no-sync python allsteps.py 10 "$i"; done
uv run --no-sync python scaling.py 10 embednone
```
