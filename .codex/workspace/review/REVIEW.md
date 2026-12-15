# 当前手工迁移版的训练复核

当前版可以完成训练和反向传播，但建议先补航向曲率再开始长训。自动微分版 get_cost 可以保留。

## 对照实验

2026-12-14，RTX 5070，float64，种子 42，4 个 MetaDrive 环境，T=15，二阶 CBF。四组运行串行执行，各自重新初始化，前 20 步包含两次优化器更新。计时从 Trainer.train 开始，包含重置和反向传播，不含进程初始化。每步统计一批 QP 求解调用次数，包括重试。短跑在构造训练器后截断步数，损失仍按原入口 N=200 归一化。

| 版本 | 训练耗时 | 收敛 | 每步 QP 调用中位数 | MPC 前向中位数 |
|---|---:|---:|---:|---:|
| [当前](current.log) | 39.48 s | 75/80 | 28 | 1504 ms |
| [仅解析代价导数](analytic.log) | 31.00 s | 75/80 | 28 | 1170 ms |
| [仅航向补偿](heading.log) | 5.34 s | 80/80 | 3 | 194 ms |
| [两项都加](both.log) | 4.45 s | 80/80 | 3 | 144 ms |

当前版第 14 步两个样本、第 15 步三个样本触及 80 次迭代上限。解析代价导数能减少每轮求导开销，没消除这些失败。航向补偿加入位置乘子沿 psi + beta 的正半定曲率项，改善了本例的搜索方向。它仍是近似 Hessian，启用后隐式梯度也会变化。当前 two_order_mode='full' 仅有注释，没有执行逻辑。当前 QP 预测校正、隐式反传、残差网络初值、动力学误差配对与前版基本一致。全量同步调用时直接复制共享数组能保证编号顺序，若使用子集或超时返回则可能读取未更新的行。

## 额外发现

- [压力测试](stress-current.log) 使用真实求解器和模拟接口，强制每次只迭代一次。当整个缓存都失败时，trainer.py 第 181 行对无计算图的损失调用 backward 会中断训练。修复后跳过该次策略反传，保留动力学更新。
- 配置两组 qp_config 时，第一组全部成功后第二组仍向 qpth 传空 batch，触发 NoneType 异常。默认单组不受影响。修复还加入正定检查，并复用已切片的矩阵。
- trainer.py 第 219 行先把分项清零，第 229 行才返回。当前 20 步返回 (5.607295, 0, 0)，而日志分项为 5.595951 和 0.011344。修复保存了最后一次更新值，且取消了启动时删除原 TensorBoard 目录的行为。
- 未收敛时仍将最近迭代控制传入环境，屏蔽策略损失不保证控制可行。两项对照都未评估碰撞率、策略质量和跨种子长期稳定性。

## 文件与复现

[推荐补丁](recommended.patch) 包含航向补偿和上述训练、QP 防护，保留自动微分。[仅航向补偿](heading-only.patch) 是精简替代版，二者选一。[仅解析代价导数](analytic-only.patch) 独立可选。补丁基于本次根源码制作，均已通过 git apply --check。推荐补丁在临时源码副本通过五项测试，两项都加的对照版通过六项测试，包括解析导数和参数梯度对照。两项异常复测见 [stress-fixed.log](stress-fixed.log)。

在 .codex/workspace/review 下运行。current 是仅改导入的副本。每次训练使用独立日志目录。

```bash
STEPS=20 bash current/run.sh
STEPS=200 bash recommended/run.sh
python current/summarize.py current.log analytic.log heading.log both.log recommended.log
PYTHONPATH="$PWD/recommended" OMP_NUM_THREADS=1 uv run --no-sync python -B stress.py
```

## 推荐版完整单轮

[种子 42 的 200 步日志](recommended.log) 记录训练耗时 54.79 秒，20 次更新，800/800 个样本收敛。MPC 前向中位数 219 ms，P95 为 373 ms，最慢 921 ms。QP 调用中位数 4，最大 21。代价、动力学和障碍网络参数变化的二范数分别为 0.06455、0.03570、0.01564。此轮没有手写 get_cost，未放宽收敛阈值。
