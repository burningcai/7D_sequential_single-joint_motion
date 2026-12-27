# Phase 18.5 复现指南

[预先锁定的协议](protocol.md) · [结果解读](findings.md) · [测试场景](../../examples/phase185/frozen/test.jsonl) · [原始运行记录](../../examples/phase185/results/logs.zip)

## 从保存的记录重建结果

在项目根目录运行以下 PowerShell 命令。分析过程不重新计时。脚本只读取 ZIP 内预期的配置与日志，不解压执行文件。

```powershell
uv sync --locked
$root = "runs/phase185/check-$(Get-Date -Format yyyyMMdd-HHmmss)"
uv run --locked python -m arm7.report185 --input examples/phase185/results/logs.zip --output "$root/report"
uv run --locked python -m arm7.plot185 --input "$root/report/summary.json" --output "$root/report/paired.svg"
uv run --locked python -m pytest -q -p no:cacheprovider
```

在 VS Code 选择 `Evaluate | Phase 18.5 Optimized RRT` 检查开发案例。也可执行以下命令。

```powershell
uv run --locked python -m arm7.phase185 --seed 22050014
```

单例仅从原 Phase 17.5 开发组读取。输出中 `rrt_first` 是首次连通后保留的路径，`rrt_opt` 是同一计时器下的最终结果，`grid_any` 是粗网格传播，`warm` 是含预搜索的连续传播。优化器停止原因为 `time` 时仍可能有复检通过的解，判断成功请看 `status`。

## 重新运行计时对照

```powershell
$root = "runs/phase185/replay-$(Get-Date -Format yyyyMMdd-HHmmss)"
uv run --locked python -m arm7.phase185 --dev "$root/dev-final"
uv run --locked python -m arm7.phase185 --test examples/phase185/frozen --output "$root/test"
uv run --locked python -m arm7.report185 --input $root --output "$root/report"
uv run --locked python -m arm7.plot185 --input "$root/report/summary.json" --output "$root/report/paired.svg"
```

时间上限以墙钟计，受机器、并发和负载影响。四个进程并行处理不同场景，同一场景内三种算法按打乱的顺序串行运行。三轮只改变方法顺序。每条路径均在计时结束后复核。原始数据目录保留一轮最终开发组运行和三轮冻结组运行。早期用于排查静止轴舍入差异的试跑未计入最终开发组。

## 重建场景与版本核对

```powershell
uv run --locked python -m arm7.sets185 --output "$root/regenerated"
Get-Content "$root/regenerated/seal.json"
Get-Content examples/phase185/frozen/seal.json
```

[protocol.json](../../examples/phase185/frozen/protocol.json) 记录预算、关键源码与模型摘要、依赖版本和开发集摘要。[seal.json](../../examples/phase185/frozen/seal.json) 记录场景与协议摘要。文本摘要将 CRLF 转为 LF，二进制 STL 按字节计算。重新生成同一批种子只复现本轮实验，不增加独立样本。

若将来修改了模型、算法或环境，冻结组评估入口会报告版本不符。可以用原始压缩日志复算历史统计。要开展新方法实验，请保留这份记录，用新目录生成新版本的清单，并明确原测试场景已经观察过。

## 实现位置

- [优化 RRT](../../arm7/optimize185.py) 使用单关节边重排子路径，局部收缩中间角，再以随机起步的新树寻找候选。未在碰撞空间中使用多轴直线捷径。
- [评估入口](../../arm7/phase185.py) 复用位置 IK、时间计量、原始几何检查和独立重放。
- [统计脚本](../../arm7/report185.py) 检查日志摘要、场景顺序、关节终点与首解保留。按场景做配对重采样，另给出两端各去除 10% 后的转角差均值作为事后稳健性检查。
- [测试组生成](../../arm7/sets185.py) 先保存设置，再从预定义种子块生成测试场景并检查重叠。
