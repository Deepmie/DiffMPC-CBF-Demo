# dy-ctbr-mle 预训练复查

原始实验与日志保持原样。[补丁](pretrain_dynamic_v2.patch) 只新增 pretrain_dynamic_v2.py、predy/collect.py、predy/offline.py 和 predy/mpc_sampler.py。已经对仓库运行 git apply --check，并在隔离副本应用补丁后跑通采集、训练和评估。

## 直接运行

从仓库根目录运行以下命令，使用工作区副本，输出到新目录。CPU 也可运行。第一次可用 1 次重复做验证，扩大数据量时改用新的目录并增加 --repeats。

```bash
cd .codex/workspace/dy_review
../../../.venv/bin/python -m dy.pretrain_dynamic_v2 both \
  --data runs/v1/data --out runs/v1/fit --repeats 1 --epochs 200 --device cpu
```

单独采样使用 collect 子命令，单独训练使用 train。选项 --modes idm noisy random 为默认值，每个种子每轮各跑一条。每条最多 320 步，扰动和随机控制在 18–48 步正常驾驶之后开始。不同轮次的 IDM 目标速度按 36、30、42、24 km/h 循环。额外的 --modes mpc 使用自行车模型生成动作，求解失败回退到 IDM，记录 sqp_status。该模式按环境串行求解，耗时较长，建议先限制 --steps。重复固定策略可能得到相同轨迹，扩大数据量优先增加带扰动的样本。

如需把代码放回原实验，从仓库根目录运行以下命令。补丁不包含已有实验文件和权重。

```bash
git apply .codex/workspace/dy_review/pretrain_dynamic_v2.patch
.venv/bin/python examples/metadrive-parallel/experiments/dy-ctbr-mle/pretrain_dynamic_v2.py both \
  --data log/dy-v2/data --out log/dy-v2/fit --epochs 200
```

## 原始运行

- [audit.py](audit.py) 检查 1,062 行。场景设置为 203–212，CSV 仅存相对 env_id。第 0 个节点控制的最大转角绝对值 3.73e−21 rad。主图上的 true 和 pred 都是逐点的一步后状态，横轴为绝对世界坐标，不能用来判断 15 步递推。
- dynamic_hidden='nouse' 令 hid 为零。基础方程中转角只写入第 7 维，往后的基础方程也不读它。原残差网络末层初始化为零，改用 use 仍然不能解决冷启动。DmcfAdad._perception 还会把首节点残差作为固定量传给全时域。原 heading_curv 把转角梯度写在下标 5，那里是横摆角速度，转角在下标 8。直接改下标仍不能为惯性模型恢复转向能力。
- [losses.py](losses.py) 复算原始分量加权 MSE。env4 和 env5 最后保留的两行贡献训练前 99.91%、训练后 99.53% 的平方误差。原始 CSV 未记录碰撞或终止标记，不能确定这两行的事件类型。仅分析了这两行的误差占比，未修改原数据。
- 原始训练只采集一次，200 个 epoch 共 200 次全批更新。zeta 为求解轨迹，后缀 _pred 的列实际是仿真下一状态。只有第一步有对应实测值。筛除未收敛样本会打断连续性。新代码每条轨迹保存 T+1 个实测状态和 T 个由实际执行动作还原的控制，切断碰撞转移，不跨轨迹。出界与到达前的无碰撞转移仍保留。

## 验证结果

[样本](sample) 共 30 条轨迹，3918 步，剔除 3 步碰撞，3915 步中 623 步转角超过 20°、874 步制动。201–207 训练 3264 步，208 验证 226 步，209–210 测试 425 步。测试按实际执行控制递推，第 H 步欧氏位置误差均值如下。所有预测共用相同初值和控制序列。

| 模型 | H=1，425 个窗口 | H=5，401 个窗口 | H=15，341 个窗口 |
|---|---:|---:|---:|
| 惯性外推 | 0.661 cm | 13.10 cm | 124.37 cm |
| 用户原权重 | 0.414 cm | 11.99 cm | 121.18 cm |
| 新样本沿用原优化设置 | 0.296 cm | 5.95 cm | 39.43 cm |
| 新样本和新训练方法 | 0.028 cm | 0.46 cm | 2.79 cm |

[对照结果](fit/compare.json) · [原训练方法对照](ablation.log) · [新模型](fit/dynamic_best.pt) · [验证与测试](fit/metrics.json)

使用每个候选状态和控制重新计算残差。原权重使用同样的递推方法，避免旧求解器固定残差干扰对照。新方法沿用原 16→48→48→6 网络，对训练集的特征和车体系残差标准化，使用 Smooth L1、AdamW、每批 256 条、200 个 epoch，验证集单步损失最低的第 198 轮保存。标准化已折叠进首尾层，加载时不再额外缩放。优化器、更新次数、损失等均有变化，无法把改进归因于某一项。

[跨策略验证](holdout.log) 另取以前 SPE 策略在 209、210 的原计划执行分叉，限定完整 15 步且未碰撞的 259 个窗口。原权重与新权重的末端位置误差分别为 1.558 m、0.0387 m，最低道路余量 MAE 分别为 1.067 m、0.0224 m。窗口重叠，种子与旧训练有交集。这些是特定仿真条件下的离线指标。

## 后续接入

权重只包含动力学。在本工作区目录可以这样加载。

```python
import torch
from dy.predy.offline import make_dynamic
dynamic = make_dynamic('cpu')
checkpoint = torch.load('fit/dynamic_best.pt', map_location='cpu', weights_only=True)
dynamic.load_state_dict(checkpoint['dynamic'], strict=True)
dynamic.requires_grad_(False).eval()
```

[compare.py](compare.py) 核对 15 个非零转角的自动微分与中心差分。[check_mpc.py](check_mpc.py) 复查 206 号同一个偏航状态。原基础模型收敛并给出近零转向，采样用自行车模型收敛并给出 0.336 rad。LearnedDynamic 逐节点计算网络残差，去掉旧自行车曲率项，该例冷启动和使用自行车动作序列初始化时均达到迭代上限。此类只供后续集成验证。原正式 trainer.py 还需要把环境返回的六维状态补上上一拍实际转角才能调用七维求解器。尚未验证闭环成功率或新模型的 SQP 收敛率。
