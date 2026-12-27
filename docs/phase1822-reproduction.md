# Phase 18.22 · 复算、复检与重新计时

[实验报告](phase1822.md) · [冻结协议](phase1821.md) · [清单](../examples/phase1821/lock.json) · [正式归档](../examples/phase1822/logs.zip)

请从仓库根目录运行。原测环境为 Python 3.12.10、MuJoCo 3.17.0、NumPy 2.5.5。协议要求数值环境、锁文件、模型和指定源码与记录一致。旧版代码与新版本若有差异，请使用匹配快照复算，保留原锁。命令中的输出文件与目录应使用未占用的名称。

## 1. 核对归档与重建图表

```powershell
uv run --locked python -m arm7.phase1821
uv run --locked python -m arm7.report1822 --input examples/phase1822/logs.zip --output runs/phase1822/rebuild
uv run --locked python -m arm7.audit1822 --root runs/phase1822/rebuild --csv runs/phase1822/rebuild/evidence.csv --calls runs/phase1822/rebuild/calls.csv
uv run --locked python -m arm7.plot1822 runs/phase1822/rebuild
uv run --locked python -m pytest -q tests/test_phase1821.py tests/test_phase1822.py
```

`report1822` 核对输入及日志摘要、历史场景、运行顺序、路径、终点、时限和配对关系，重算统计。`audit1822` 核对各层几何排除、碰撞排除与交叉复核计数，重建可行上界来源。以上复算沿用归档的物理复核结果，不会重新计时或重跑所有碰撞检查。

| 文件 | 可追踪的内容 |
| --- | --- |
| [logs.zip](../examples/phase1822/logs.zip) | `settings.json` 的版本记录、`config.json` 的输入和历史核对摘要、`scenes.jsonl` 的起点、目标和障碍物、`r1.jsonl` 至 `r3.jsonl` 的逐条指令、`audit.jsonl` 的离线见证与分层统计 |
| [summary.json](../examples/phase1822/summary.json) | 全组及按机型汇总、方法对的配对区间与单方成功种子、诊断子集及两项预定判据 |
| [calls.csv](../examples/phase1822/calls.csv) | 每行一次调用，保留失败行和实际运行次序。失败时空白的路径代价不得填成零 |
| [evidence.csv](../examples/phase1822/evidence.csv) | 每行一个位置任务。几何下界、连续下界和二者最大值分别为 `geometric`、`continuous`、`lower`。在线、离线和合并上界分别为 `online`、`offline`、`upper`。缺上界时留空 |

上界来源按指令数、转角、方法名和轮次依次排序，便于定位一条最短已知路径。离线记录的轮次为 0。该排序不会改变主指标，也不能据此认定某个方法独占该解。每组样本以 `seed` 关联。每次在线调用的唯一键为 `seed, repeat, method`。

## 2. 单例回放

用下列命令选择一条已验证路径，在独立模型上重做扫掠检查和密集回放。可在命令末尾加入 `--view` 打开 MuJoCo。界面逐条执行绝对角度指令。目标位置任务可选择 `first64`、`guard64`、`sparse_direct`、`sparse`，受阻任务可选择 `anytime`、`order`、`refined`、`rrt_opt`。选 `offline` 时要求该场景存在离线见证。

```powershell
$case = Import-Csv examples/phase1822/evidence.csv | Where-Object { $_.witness_repeat -gt 0 } | Select-Object -First 1
uv run --locked python -m arm7.audit1822 --seed $case.seed --method $case.witness_method --repeat $case.witness_repeat
```

## 3. 从头重跑同一批场景

```powershell
uv run --locked python -m arm7.phase1822 --development
uv run --locked python -m arm7.phase1822 --output runs/phase1822/replication
uv run --locked python -m arm7.report1822 --input runs/phase1822/replication --output runs/phase1822/replication-report
uv run --locked python -m arm7.audit1822 --root runs/phase1822/replication-report --csv runs/phase1822/replication-report/evidence.csv --calls runs/phase1822/replication-report/calls.csv
uv run --locked python -m arm7.plot1822 runs/phase1822/replication-report
```

每轮按场景将四种方法的成套结果写入带摘要的检查点，半写入文件保留为 `.partial`。若因外部中断需要恢复，先保留中断记录。已存在配置和完整场景清单时，可运行 `uv run --locked python -m arm7.phase1822 --resume runs/phase1822/replication`。恢复时核对锁、已完成的整轮日志、成套检查点和场景编号。遇到校验失败应先调查原因。请勿删除特定结果或挑选较优轮次。

相同场景重跑只衡量计时与结果的重复性。本批场景已经用于评测，后续若据此修改算法，需要另取独立样本。
