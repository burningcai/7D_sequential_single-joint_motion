# Phase 18.25 补充实验记录

2026-12-28 · [计划](ablation_plan.md) · [结果解释](ablations.md) · [发现](findings.md)

运行前先在三台机械臂的三个开发案例检查六种配置及完整方法复现，随后固定补充方案与代码哈希。正式脚本重复开发检查，四进程执行 72 × 6 × 3 次配对搜索，GPU 用时为零。各配置的共同上界判定与独立判定次数如下，分母均为 72。

| 配置 | 共同 | 独立 | 观测 |
| --- | ---: | ---: | --- |
| full | 71 | 71 | 与原 Memo DFS 的结构和路径一致 |
| generic_bb | 71 | 57 | 共同上界下无判定率差异，平均耗时差区间包含零 |
| no_chord | 71 | 70 | 位置节点增加 28.0% |
| no_projection | 71 | 60 | 位置节点增至 3.38 倍 |
| no_box_collision | 55 | 54 | 71 条可行路径仍不足以判定全部最少指令数 |
| no_repeat | 71 | 68 | 8 个重复路径中 5 个有同长度替代 |
| 单独使用场景几何界 | 53 | 不适用 | 与完整下界取最大值无增益 |

三轮逐例计数一致，92 条去重路径通过逐弧与密集复验。另在进入第四层的 17 例做事后检查，把每层位置预算从 30 万提高至 120 万。完整方法仍找到 16 条，逐序列 B&B 从 2 条增至 4 条。该轮不纳入计时主表。

[配置与源码摘要](../../examples/phase1825/ablation/settings.json) · [开发检查](../../examples/phase1825/ablation/smoke.jsonl) · [原始数据](../../examples/phase1825/ablation/trials.jsonl) · [统计汇总](../../examples/phase1825/ablation/summary.json) · [事后试验](../../examples/phase1825/ablation/sensitivity.jsonl)
