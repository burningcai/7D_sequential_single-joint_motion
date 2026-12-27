# Phase 18 实验记录与复现

[设计](plan.md) · [结果与局限](findings.md) · [机器可读汇总](../../examples/phase18/summary.json) · [五次主实验的配置和原始日志](../../examples/phase18/logs.zip)

2026-12-25 在工作区使用锁定环境，MuJoCo 3.17.0、NumPy 2.5.5、CPU 四进程。未训练模型。输入为 [Phase 17.5 冻结场景](../../examples/phase175/dev.jsonl)，规范为 LF 后 SHA-256 为 `f94f176e984a5821112f0b1ab2f757fcc7b9ce6f17f792b51630223bb178a3d7`。

| 运行 | 方法 | 规划次数 | 位置通过数 | 受阻通过数 |
| --- | --- | ---: | --- | --- |
| b200-r1 | 七方法 | 1,848 | 165 / 166 / 149 / 150 / 158 / 168 / 171 | 60 / 61 / 42 / 47 / 53 / 63 / 60 |
| b200-r2 | 七方法 | 1,848 | 165 / 166 / 149 / 151 / 158 / 168 / 171 | 60 / 61 / 43 / 48 / 52 / 63 / 60 |
| b200-r3 | 七方法 | 1,848 | 165 / 165 / 146 / 151 / 158 / 168 / 172 | 60 / 61 / 41 / 47 / 51 / 63 / 60 |
| b50-r1 | 三方法 | 792 | 124 / 162 / 164 | 20 / 46 / 57 |
| b500-r1 | 三方法 | 792 | 163 / 169 / 174 | 55 / 63 / 63 |

七方法依次为 grid_first、grid_any、continuous_first、continuous_any、dense_any、warm、rrt。三方法依次为 continuous_any、warm、rrt。每例按种子打乱运行顺序。合计 7,128 次规划、5,796 条复检通过的路径。无复检失败。每个运行目录包含 config.json 和 episodes.jsonl，汇总程序核对日志摘要、场景顺序与关节终点。

[预搜索前缀对照](../../examples/phase18/prefix.json)、[逐例记录](../../examples/phase18/prefix.jsonl) 和 [两个事后案例](../../examples/phase18/cases.json) 分开统计，不加入上述次数。预搜索阶段已解决位置组全部 168 个成功案例，追加传播仅在受阻组多解决两例。三个预算与所有主对照均保留，包括关闭预搜索后连续角的通过数低于网格的结果。

## 快速复核

无需重新计时。新目录用于避免覆盖既有结果。

```powershell
uv sync --locked
$root = "runs/phase18/check-$(Get-Date -Format yyyyMMdd-HHmmss)"
uv run --locked python -m arm7.report18 --input examples/phase18/logs.zip --output "$root/report"
uv run --locked python -m arm7.plot18 --input "$root/report/summary.json" --output "$root/report/blocked.svg"
uv run --locked python -m arm7.phase18 --seed 22250041 --ms 2000
uv run --locked python -m arm7.phase175 --seed 22250041 --ms 2000 --view
uv run --locked python -m pytest -q -p no:cacheprovider
```

## 全量重跑

```powershell
$root = "runs/phase18/replay-$(Get-Date -Format yyyyMMdd-HHmmss)"
foreach ($i in 1..3) {
    uv run --locked python -m arm7.phase18 --ms 200 --repeat $i --output "$root/b200-r$i"
}
foreach ($ms in 50,500) {
    uv run --locked python -m arm7.phase18 --ms $ms --methods continuous_any warm rrt --output "$root/b$ms-r1"
}
uv run --locked python -m arm7.report18 --input $root --output "$root/report"
uv run --locked python -m arm7.plot18 --input "$root/report/summary.json" --output "$root/report/blocked.svg"
uv run --locked python -m arm7.prefix18 --output "$root/prefix"
uv run --locked python -m arm7.audit18 --output "$root/cases.json"
```

墙钟预算对硬件负载敏感。运行主实验时保持各轮串行，使用相同进程数。离线汇总不重新运行规划器。
