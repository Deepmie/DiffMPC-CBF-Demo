from analysis import *
def read_csv(f):return list(csv.DictReader(open(f+'.csv')))
def pct(v):return f'{100*float(v):.1f}%'
def score(row):return dict(arrive='到达',yellow='压黄线',white='压白线',out='出界',crash='碰撞',timeout='超时')[row['outcome']]
base=read_csv('base_summary')
slow=read_csv('slow_summary')
risk=read_csv('base_risk')
share=read_csv('base_share')
def stats(d):
    success=sum(t['outcome']=='arrive' for t in d)
    crash=sum(t['veh_crash']=='True' for t in d)
    out=sum(t['outcome'] in ('out','white','yellow') for t in d)
    return f"{success}/10 | {crash}/10 | {out}/10 | {pct(np.mean([float(t['sqp']) for t in d]))} | {pct(np.mean([float(t['completion']) for t in d]))}"
s=f"""# MLE 十场景复查

固定 SPE 的 epoch_199.pt、场景 201–210、DmcfAdap、道路裕量 0.15 m、松弛罚系数 [1000,1000]。每组各一个并行批次，保留原有未收敛时的动作执行方式。参考速度对照只改环境生成参考速度和参考点的目标值，保留网络归一化常数 10。结果来自仿真，不能推断独立测试集的成功率。

| 参考速度 | 安全到达 | 车辆碰撞 | 出界 | 场景平均 SQP 收敛率 | 平均完成度 |
|---|---:|---:|---:|---:|---:|
| 10 m/s | {stats(base)} |
| 8 m/s | {stats(slow)} |

[交互式道路余量图](episodes.html) · [原视频末帧](end.jpg) · [原速度统计](base_summary.csv) · [8 m/s 统计](slow_summary.csv)

下表后三列均为 10 m/s。最长连续未收敛和风险步数以控制步为单位。风险步数统计最后 10 次控制中 SQP 收敛、未来 15 个节点任一侧道路余量小于 0.2 m 的次数。

| 场景 | 10 m/s | 8 m/s | 收敛步数 | 最长连续未收敛 | 末 10 步道路风险步数 |
|---|---|---|---:|---:|---:|
"""
for a,b,r in zip(base,slow,risk):
    assert a['seed']==b['seed']==r['seed']
    s+=f"| {a['seed']} | {score(a)} | {score(b)} | {a['converged']}/{a['steps']} | {a['longest_bad']} | {r['tail_within20cm']} |\n"
s+=f"""
## 训练信号

评估脚本的道路阈值是 0，更新后的训练器使用未来节点最大风险、道路阈值 0.2 m 和 30% 均值加 70% 最危险 10% 均值。按训练器重算 10 m/s 轨迹，208 贡献了道路风险损失数值的 {pct(share[7]['share_road'])}。这个比例没有测量各样本的梯度。201、206 的道路项为零，调大该项权重仍无法为这些样本提供直接的道路梯度。206 最后五步均被丢弃。205 在最后两步才出现连续的有效风险信号。208 在已经明显偏出预测边界时仍多次以最大转角并加速，需检查非收敛动作、转向饱和和道路恢复逻辑。

[风险统计](base_risk.csv) · [风险损失归因](base_share.csv) · [逐步诊断](base_steps.csv) · [原视频面板抽查](video_check.csv)

## 终点采样

209、210 共 20 次原始 FAILED 同时出现了终点零宽截面。对每步回放原动作，在同一状态下以上一步返回的规划作为共同初值，比较原宽度和只在退化端点向内取 1 cm 的宽度。初值未包含求解器全部内部缓冲。20 次对照的原始组均为 FAILED，修正组 17 次收敛、3 次达到上限。参考位置、航向和速度不变。该项验证限于固定输入，未用补丁重测到达率。

[道路采样补丁](endpoint.patch) · [固定输入结果](endpoint.csv) · [采样测试](query_test.log)

## 实验边界

[训练入口补丁](aligned.patch) 使用独立输出目录，加载权重并新建 Adam，默认学习率 1e-5，默认一轮用于核对同一批场景。仅在隔离副本上测试 10 环境 × 4 步的参数更新。两组完整评估另对 perf-mle.py 的目标做反向传播，不作优化器更新。后续微调应把 201–210 作为回归场景，另设训练和留出场景。只有在比较了多轮闭环、碰撞和出界后才能判断微调价值。

在本目录执行 bash summaries.sh 可以用现有数据重建结果。bash reproduce.sh 需要两张 GPU、原始权重与视频，会覆盖本目录的复现实验输出。两个补丁均未应用到项目源码。
"""
Path('REPORT.md').write_text(s)
