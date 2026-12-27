# 最少指令数规划的创新性复核

**适合投稿的主张**　在串联机械臂逐轴运动的约束下，联合覆盖目标位置容差球的逆像及最多三条指令的全部约简顺序，从而可以跨 IK 终点排除过短路径。与任一经过验证的可行路径配对，得到最少指令数区间。区间相等时报告数值判定。贡献范围限于这个组合和实现。

## 与最接近工作的逐项比较

| 文献与本轮核对范围 | 已有内容 | 本文应回答的问题 |
| --- | --- | --- |
| Noborio 等 [[Nob90]](https://doi.org/10.9746/SICETR1965.26.1435)，摘要 | 在关节构型图上自适应扩展，以关节角变化构成连续无碰序列 | 可行图搜索已有先例。为什么没有漏掉更短序列？见引理一和定理。 |
| Mann 等 [[Man19b]](https://doi.org/10.1177/1729881419831586)，摘要及[期刊原文](https://journals.sagepub.com/doi/full/10.1177/1729881419831586) | 减少移动驱动器的往返，以消除关节空间路径弯折为目标 | 约简后非空序列的换轴数就是指令数减一。论文应正面承认目标重合。固定终点改编对照单列，不据此声称跨任务胜出。 |
| [Cohen 等，2024](https://arxiv.org/abs/2408.06143)，摘要 | 使用学习式 IK 和 MASR-RRT*，以执行时间衡量代价 | 移动驱动器行程、转角与指令条数的代价不同。没有实机时间证据就不作速度结论。 |
| [Wang，2017](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.SoCG.2017.60)，会议论文摘要 | 平面正交域中同时考虑段数与长度，明确区分两种排序 | 指令数优先对应 shortest minimum-link 的排序。本文只对首要目标给出界，未求得次要目标的连续最优，也没有将关节障碍假设为正交多面体。 |
| Yang 等 [[Yan21]](https://arxiv.org/abs/2104.12183)，摘要 | 区间分支定界结合数值 IK，覆盖冗余臂解流形 | 终点覆盖与局部探测已有先例。本文额外检查同一终点盒内每个短序列的扫掠可行性。 |
| Ge 等 [[Ge26]](https://arxiv.org/abs/2612.08832)，预印本摘要及[上轮方法对照](../phase1815.md) | 用专用误差界与分支定界衡量 IK 最优性差距，可导出树供独立检查 | 不把雅可比投影或余项界单独作为原创。本文的量是指令数。当前归档不具备其逐树复验能力。 |

## 哪些结论有数据支撑

- **主结论 C1**　固定同一见证池，位置组 274/384 增至 344/384。取两个下界的最大值使判定数在逻辑上不会下降。实质是多判定了多少、哪些层被排除和哪些例子仍未决。
- **主结论 C2**　在线对照只在两种方法三轮共同成功的 369 例上比较条数。平均 6.30 降至 3.66。全样本通过率差的区间跨零，不主张等效或非劣。没有用离线复核的耗时替代在线耗时。
- **解释性结果**　样本中存在仅动两个不同关节、最少却要发三条指令的案例。重复轴是覆盖短序列所需考虑的情形，现有数据没有隔离出它对判定率的单独贡献。见[案例及实际分支计数](PROOF_AUDIT.md)。
- **避免的表述**　首创逐轴避障、全局最短转角、完整连续数值证书、200 ms 硬实时、证明强化学习必要、已优于全部公开算法。

## 检索记录与限制

2026-12-28，沿用 [18.15 的 20 条注释书目](../phase1815-references.md)，另用 Undermind 全库按两个方向各取前 12 项，未将重复条目计为独立研究。语义查询聚焦以下两句组。

1. Our manipulator rotates only one joint at a time. We minimize the number of axis-aligned links in collision-free joint space paths with arbitrary inverse kinematics endpoints.
2. A branch and bound algorithm certifies global optimality of inverse kinematics for redundant serial manipulators. We bound the number of actuated joints required to reach the tolerance ball.

另用公开网页检索 one joint at a time、minimum-link、joint space、inverse kinematics、minimizing bends 的组合，回看期刊、会议和预印本页面。检索对 IK 条目有明显偏重，因此保留上轮逐轴规划文献作定向对照。现有证据支持把“跨终点排除所有更短指令序列”作为论文的核心问题。没有找到完全相同的组合，仍可能存在使用不同术语的近邻工作。摘要不足以证实某篇论文完全没有某种技术。
