# dy-ctbr-mle 动力学预训练复核

本目录保存检查用副本和离线实验。源码副本来自检查时的工作区，导入改为相对导入及 diffmpc_cbf_cp。CSV 和 checkpoint 从项目原路径只读加载。未启动原训练入口，其初始化会删除已有 checkpoint 目录。可在仓库根目录执行以下命令。

```bash
export PATH="$PWD/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd .codex/workspace/predy_check
python audit.py
python compare.py
python integration.py
```

## 数据和评估

- audit.py 用现有权重做训练集回放。IDM 1895 条、带噪声 IDM 838 条、MPC 1868 条。按策略和环境编号分组，若前一条目标与后一条初值七维最大绝对差超过 1e-4 则拆段，MPC 有 47 处。只适用于这份单次采集文件，后续应记录 seed、episode_id、step、碰撞、出界、求解状态和动作。
- 窗口内只在第一步使用真实状态，以后输入预测状态和记录的控制。结果是窗口末端误差，窗口可重叠。没有评估闭环车辆运动、道路余量或碰撞率。CSV 未标注碰撞，不假定最后一条必定发生碰撞。
- audit.txt 和 comparison.txt 的数值列依次为步数、窗口数、方法、位置欧氏距离均值和 P95（米）、航向绝对误差均值（度）、速度和横向速度绝对误差均值（米每秒）、横摆角速度绝对误差均值（弧度每秒）。
- compare.py 将三种策略的相同 env_id 放在同一组，0–6 训练、7 验证、8–9 测试。只跑了一种划分和初始化。每 10 轮按验证集 15 步平均位置误差选模型。orig200 用原始全批量、加权 MSE 和 Adam，norm100 用训练集特征与车体系残差标准化、SmoothL1(beta=0.2)、batch 512、AdamW(lr=0.003, weight_decay=1e-5) 和余弦调度。后缀 val 表示验证集选中版本。这是组合对照，两者更新次数也不同，无法将改善归因给单项。未保存对照权重。若用于正式训练，须将标准化参数通过 register_buffer 随模型保存。
- comparison.txt 末尾的 within MPC accel limits 对全部 15 步分别检查加速度是否在 [-5, 2.8] 内，容差为 1e-5。原配方重训后部分强制动窗口发散，不能从其全量均值估计常规驾驶误差。应同时保留极端工况报告。

## 接入建议

1. 将 integration.py 的 Embedded 逻辑合并进实验目录的 MetaDriveDynamic。当前 _define_dynamic_equation 在 vmap 内收到的是 [T,9]，可直接调用 _get_hidden(tau, params) 输出 [T,6]，与 xnext_base 相加。训练和推理都调用这一条路径。取消 trainer 中外部重复计算 hid。无须修改通用求解器。
2. 加载已有检查点可参考 audit.py，筛选 _dynamic. 前缀并严格加载。正式训练冻结动态网络参数，保留对状态、控制的导数。每个环境 reset 时清零转角历史，按环境编号更新实际转角。当前代码的 heading 近似沿用了自行车模型，测试中对 Embedded 关闭了这项附加曲率。
3. integration.txt 的 status 1 表示 SQP 收敛。算例为无障碍直路、8 m/s、参考横向偏移正负 0.5 m。三种模式均加载相同的原有 checkpoint，补齐七维状态。cost grad 是首拍转角对全部代价网络参数的梯度绝对值之和。有限差分验证的是网络本身的数值导数，不能证明其与仿真器的控制响应一致。后续应从相同初始状态执行正负小扰动并比较响应。
