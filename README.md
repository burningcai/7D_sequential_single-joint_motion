# 七轴机械臂的逐关节避障

给定末端目标位置和静态障碍物，七轴机械臂必须在 **32 条指令内** 到达目标。Phase 2～10 的位置容差为 **40 mm**，Phase 11 收紧至 **1 mm**。每条指令只指定一个关节和它的绝对目标角。控制器严格按下发顺序执行，其他关节保持原位，允许连续选择同一关节。

[Phase 11](#phase-11) 在两批共 800 个四障碍物场景中，多解 IK 搜索配合 Phase 10 绕行与精调通过 **799/800**，成功回合平均误差 **0.281 mm**。新训练的 IK 引导 PPO 加预检单独通过 **640/800**。

在 [Phase 10 独立测试](#phase-10-results) 的 400 个四障碍物场景中，同一个学生策略单独运行时成功 329 次（82.25%），仅加预检时成功 334 次（83.5%），加上按需搜索后成功 **394 次（98.5%）**，超时 6 次，未检测到碰撞。这些数据来自 MuJoCo 理想位置控制和离散采样，无法保证连续路径或实机安全。

## 快速运行

在项目根目录打开 PowerShell。先安装 uv，再同步锁定的依赖。项目使用 Python 3.12 和工作区内的 `.venv`，Windows x64 使用 CUDA 12.8 版 PyTorch 2.10.0。回放直接加载 [examples](examples) 中的权重，无需重新训练。

```powershell
uv sync --locked

# Phase 11 · 毫米级定位
uv run --locked python -m arm7.phase11 --mode combined --seed 12000048 --view

# Phase 10 · 学生策略在需要时切换到三步搜索
uv run --locked python -m arm7.demo --policy examples/phase10/student.pt --adaptive --level 4 --seed 9800140 --view
```

也可在 VS Code 安装 Python 调试器扩展，从「运行和调试」选择 `MuJoCo | Phase 11 Combined` 或 `MuJoCo | Phase 10 Adaptive`，按 F5。其他入口见 [launch.json](.vscode/launch.json)。

绿色球体表示目标，黄色点线记录末端轨迹。窗口停在最终姿态，手动关闭即可。去掉 `--view` 可直接查看终端输出。结果中的 `commands` 按执行顺序记录关节编号和绝对角度。Phase 11 输出 `distance_mm`（毫米），早期版本输出 `distance`（米）。

## 阶段导航

| 阶段 | 这一阶段解决的问题 | 策略输入或接口 |
| --- | --- | --- |
| [Phase 1](#phase-1) | 按给定顺序逐个转动关节 | 手动输入关节编号和目标角 |
| [Phase 2](#phase-2) | 把到达与避障定义为 Gymnasium 任务 | 16 维观测，42 个离散动作 |
| [Phase 3](#phase-3) | 用 REINFORCE 学习候选动作的评分 | 几何与运动特征，9 个共享权重 |
| [Phase 4](#phase-4) | 用 MLP 和 PPO 选择离散动作 | 16 维，单个球形障碍物 |
| [Phase 5](#phase-5) | 同时学习关节选择和连续角度 | 16 维，混合动作 |
| [Phase 5.1](#phase-5-1) | 减少冗余动作，评估几何脱困 | 16 维，调整奖励 |
| [Phase 6](#phase-6) | 处理随机起点和多个不同形状的障碍物 | 53 维，含 4 个障碍物槽位 |
| [Phase 7](#phase-7) | 感知整条机械臂的碰撞风险 | 95 维，增加 28 个间距和 14 个方向特征 |
| [Phase 8](#phase-8) | 减少同一关节反复微调导致的超时 | 135 维，增加最近 4 条指令的历史 |
| [Phase 9](#phase-9) | 估算关节旋转途中何时会碰到障碍物 | 149 维，增加 14 个方向的估计接触角 |
| [Phase 10](#phase-10) | 用多步搜索规划绕行，并验证策略蒸馏 | 沿用 149 维，搜索在网络外执行 |
| [Phase 11](#phase-11) | 用多解 IK 精确定位，比较顺序搜索和引导学习 | 170 维，增加目标角、角度差和到位标记 |

[训练与监控](#training) · [独立测试结果](#phase-10-results) · [复现 Phase 10](#reproduce-10)

### Phase 3～10 的回放选项

| 回放选项 | 执行方式 |
| --- | --- |
| `--no-guard` | 纯策略。关闭候选指令的预检，执行中仍检测接触，碰撞即终止 |
| 只指定 `--policy` | 默认预检。在独立 MuJoCo 状态中试走候选，拒绝发生接触的指令 |
| `--recover` | 预检加几何脱困，适用于 Phase 5 起的混合动作模型 |
| `--beam 3 --width 8` | 固定深度搜索。深度可选 1～5，默认宽度为 8 |
| `--adaptive` | 先逐条预检，触发条件满足后改用三步搜索 |

两种搜索模式使用 Phase 9 或 Phase 10 的模型，均与 `--no-guard`、`--recover` 互斥。不同阶段的障碍物数量、起始姿态和测试种子会变化。比较改动效果时，优先看同一张表中场景和辅助条件相同的两行。

<a id="phase-1"></a>

## Phase 1 · 七轴模型与顺序控制

[机械臂模型](arm7/arm.xml) 采用 7 个旋转关节和胶囊形连杆。单球场景中，红球半径 8.5 cm，绿球半径 4 cm。接触检测使用连杆胶囊体、地面、障碍球和非相邻连杆，深色装饰盖和底座仅供显示。

从全零姿态开始，依次让 J1 转到 90°、J3 转到 10°、J2 转到 100°。在 VS Code 选择 `MuJoCo | J1 - J3 - J2`，或运行下面的命令。

```powershell
uv run --locked python -m arm7.demo --commands 1:90 3:10 2:100 --view
```

同一队列也可以直接交给 [Arm 控制器](arm7/controller.py)。`arm.degrees` 按关节编号排列，执行顺序由队列决定。

```python
from arm7.controller import Arm

arm = Arm(speed=90)  # 度/秒
arm.execute([(1, 90), (3, 10), (2, 100)])
print(arm.degrees)  # 按关节编号排列，得到 [90, 100, 10, 0, 0, 0, 0]
arm.execute([(3, -5), (3, 0)])  # 允许重复选择同一关节
```

- 关节从 1 编号到 7。指令中的角度是绝对角度，可以是小数。未指定的关节原位保持。执行前检查整批指令的编号和角度范围。
- 默认每 0.01 s 插值一次，每次转动不超过 0.9°。若 MuJoCo 检测到接触，立即回到上一个无碰撞采样点并抛出 `Collision`，队列后续指令不会执行。
- `arm.can_execute(关节编号, 目标角)` 在当前姿态下预检一条指令，不改变实际状态。手动队列严格遵循输入，不会自动改序。
- 控制器直接写入当前关节的 `qpos`，调用 MuJoCo 的位置计算和接触检测。这是理想位置控制。模型未模拟电机力矩、重力下的保持误差、制动和控制延迟。采样检测不能保证连续路径处处无碰撞。

修改 [arm.xml](arm7/arm.xml) 时保持关节顺序、`g1` 至 `g7` 胶囊体与 `tcp` 的对应关系。若更换拓扑或动作集合，需同步调整环境、几何特征和测试，并重新训练策略。

<a id="phase-2"></a>

## Phase 2 · Gymnasium 到达与避障环境

[ReachEnv](arm7/env.py) 把一条完整的关节指令视为一个环境步。基础任务只约束末端位置，目标和障碍物坐标使用世界坐标系，单位为米。

- **起点与场景**　默认起始角为 `[0, 35, 0, -65, 0, 40, 0]` 度。随机目标来自一个无碰撞构型，障碍物随机放置在起点到目标连线附近。生成时检查起终姿态，未验证每个场景都存在 32 步以内的可行路径。
- **观测与动作**　16 维观测包括 7 个除以 180 的关节角，以及末端、目标、障碍物的三维位置。离散策略的动作空间是 7 个关节乘以 6 个步长（±4°、±12°、±30°）。环境先把步长加到当前角度，按限位截断，再发送绝对角度。离散策略屏蔽原地不动的动作。
- **奖励与终止**　每步奖励为 `10 × (上一步距离 − 当前距离) − 0.04`，距离单位为米。误差不超过 4 cm 时额外奖励 4，碰撞时额外扣 4。达到目标或碰撞即终止，最多 32 条指令。

例如，离散动作 `5` 代表 J1 增加 30°。从默认起点执行时，控制器收到的目标角是 30°。

```python
from arm7.env import ReachEnv

env = ReachEnv()
obs, info = env.reset(seed=2000003)
print(obs.shape, env.command(5))  # (16,) (1, 30.0)
obs, reward, terminated, truncated, info = env.step(5)
print(info["command"], info["distance"], info["collision"])
env.close()
```

<a id="phase-3"></a>

## Phase 3 · 线性策略基线

[线性策略](arm7/policy.py) 使用当前 MuJoCo 的关节轴、关节位置及连杆几何，预测各动作中点和终点的净空、距离变化等特征，并使用上一条运动方向。9 个共享权重通过 REINFORCE 和 Adam 从零学习，折扣系数 0.93。训练不启用逐帧预检，因此策略能从碰撞惩罚中学习。它需要已知机器人几何和球体位置。

选择 `MuJoCo | RL obstacle avoidance` 或运行下面的命令回放 [线性策略权重](examples/policy.json)。

```powershell
uv run --locked python -m arm7.demo --policy examples/policy.json --seed 2000003 --view
```

![MuJoCo 仿真。黄色轨迹从下方出发，绕过红色球形障碍物，到达绿色目标。](examples/trajectory.png)

图中为线性基线在种子 `2000003` 下的轨迹。机械臂依次执行 J2 到 65°、J1 到 −30°、J2 到 53°、J3 到 −12°、J7 到 −12°。末端与目标中心相距 3.73 cm。

| 同一批 300 个测试场景 | 成功 | 检测到碰撞 | 超时 | 平均最终误差 |
| --- | ---: | ---: | ---: | ---: |
| 随机动作，启用预检 | 0 | 0 | 300 | 75.58 cm |
| 学习策略，关闭预检 | 231 | 29 | 40 | 6.60 cm |
| 学习策略，启用预检 | 258 | 0 | 42 | 3.45 cm |

<details>
<summary>训练线性策略、指定单球场景和复核评估</summary>

```powershell
# 指定目标和障碍物中心，单位为米，按 x y z 排列
uv run --locked python -m arm7.demo --policy examples/policy.json --seed 2000003 --goal 0.60 -0.48 0.67 --obstacle 0.685 -0.183 0.462 --view

# 默认进行 100 轮更新，每轮 12 个回合，再评估 300 个场景
uv run --locked python -m arm7.train --output runs/linear_demo

# 使用已有策略单独评估，结果写到独立目录
uv run --locked python -m arm7.train --evaluate examples/policy.json --output runs/eval
```

示例指定了 `runs/linear_demo/`，省略 `--output` 时写入 `runs/default/`。其中 `policy.json` 保存策略参数，`history.json` 记录各批次统计，`metrics.json` 保存评估指标，`episodes.json` 记录启用预检后的场景、关节指令和结果。重用同一个输出目录会覆盖同名结果，可用 `--output runs/another` 切换目录。演示自带的模型保存在 `examples/`。

[完整指标](examples/metrics.json) 使用训练种子 42 至 1241、评估种子 2000000 至 2000299。评估时学习策略以温度 0.35 采样。预检在独立的 MuJoCo 状态中模拟候选指令，若发现碰撞则排除该动作并重新采样。随机基线也使用相同预检。表中的零碰撞只描述这批离散采样结果。预检无法保证到达目标，策略仍可能在障碍物附近反复调整。

</details>

<a id="phase-4"></a>

## Phase 4 · 离散动作的 MLP 与 PPO

用两层 MLP 根据 16 维观测给 42 个动作打分，再用 PPO 联合训练策略头和价值头。完整训练使用 1,024,000 个环境步，在 300 个单球测试场景中，无预检成功率从线性基线的 77.0% 提升到 96.0%。两者训练步数不同。

在 VS Code 选择 `MuJoCo | MLP + PPO`，或运行下面的命令。

```powershell
uv run --locked python -m arm7.demo --policy examples/ppo/policy.pt --seed 2000003 --view
```

[完整评估](examples/ppo/comparison.json) · [等步数评估](examples/ppo/equal_steps.json) · [训练配置](examples/ppo/config.json) · [模型文件](examples/ppo/policy.pt) · [训练曲线](examples/ppo/training.svg)

<details>
<summary>网络结构、并行采样和完整训练命令</summary>

- [Actor-Critic](arm7/ppo.py) 只使用 16 维观测。对关节角和末端坐标做缩放，用目标相对末端的方向和距离、障碍物相对末端的偏移表示另外六维。两个 256 单元 Tanh 隐藏层由策略头和价值头共享，分别输出 42 个动作分数和 1 个价值，共 81,195 个可训练参数。仅屏蔽触及限位后无法移动的动作。
- [并行采样](arm7/rollout.py) 在 Windows 下通过 Gymnasium 的多进程环境运行 MuJoCo。每轮在 CPU 上批量推理，收集 8 × 256 个动作，再将整批数据传给优化器。CUDA 模式下，GPU 更新网络，下一轮前同步权重。单进程调试可指定 `--envs 1`。
- [PPO 训练](arm7/train_ppo.py) 使用 GAE、折扣 0.97、λ 为 0.95、概率比裁剪 0.2、熵系数 0.015。每批更新 5 遍，默认小批量 512，Adam 学习率由 0.0005 线性衰减。超时时用末帧价值估算剩余回报，到达或碰撞时终止回报。动作和奖励沿用[Phase 2 的环境定义](#phase-2)。
- [对比评估](arm7/compare.py) 使用独立测试种子，在每个场景开始前重设随机数生成器，并核对两策略的目标和障碍物坐标完全一致。演示和评估默认使用模型记录的采样温度。预检、关节限位、控制器和到达阈值在两种策略间共用。

```powershell
# 默认使用 8 个 MuJoCo 进程和 500 轮更新。也可用 --device cpu
uv run --locked python -m arm7.train_ppo --device cuda

# 用同一批 300 个场景重新评估两个模型
uv run --locked python -m arm7.compare --policy examples/ppo/policy.pt --output runs/ppo/comparison
```

</details>

<details>
<summary>等步数对照、完整评估与训练曲线</summary>

### 如何复现训练步数相同的对比

线性基线 1,200 个回合共执行了 15,312 个动作。这个数字来自 `runs/default/history.json` 中各批次回合数乘以平均步数后求和。以下设置使 PPO 也采集 8 × 58 × 33 = 15,312 个动作。两种策略只匹配了环境步数，算法、输入、采样批次和计算开销仍有差异。

```powershell
uv run --locked python -m arm7.train_ppo --device cpu --envs 8 --rollout 58 --minibatch 116 --updates 33 --output runs/ppo/short_reproduction
uv run --locked python -m arm7.compare --policy runs/ppo/short_reproduction/policy.pt
```

该次短训练的 PPO 在未预检和预检下分别成功 8/300、10/300。完整训练使用 1,024,000 步，约为短训练的 67 倍。下方训练曲线反映采样期间的策略表现，测试成功率取自单独的评估。

![PPO 训练曲线](examples/ppo/training.svg)

### Phase 4 测试结果

在相同的 300 个场景（种子 2000000 至 2000299）中，两种模型都用温度 0.35 采样。每个回合最多 32 步，位置误差不超过 4 cm 即成功。完整 PPO 模型在 RTX 5070 Ti Laptop 上更新 500 轮，完成 86,155 个训练回合。此处使用最后一轮的权重。温度选择另用了 200 个验证场景（种子从 500000 开始）。

| 策略 | 成功 | 碰撞 | 超时 | 全部回合平均最终误差 |
| --- | ---: | ---: | ---: | ---: |
| 线性，关闭预检 | 231（77.0%） | 29 | 40 | 6.60 cm |
| PPO，关闭预检 | 288（96.0%） | 10 | 2 | 4.45 cm |
| 线性，启用预检 | 258（86.0%） | 0 | 42 | 3.45 cm |
| PPO，启用预检 | 298（99.3%） | 0 | 2 | 2.95 cm |

启用预检后，两种策略都成功的 256 个场景中，PPO 平均使用 8.97 条指令、累计转动 133.63°、仿真用时 1.54 s。线性策略对应为 8.13 条、138.85°、1.59 s。PPO 发出的指令更多，累计转角略小。实机若存在固定的指令切换开销，耗时比较可能改变。

PPO 的两个超时场景为 `2000017`、`2000289`，可用演示命令更换种子复现。单次训练和这批场景中的零碰撞不能保证其他场景或实机的表现。短训练、完整训练间的差异也说明不能单独把提升归因于网络结构。

本机完整训练时，CPU 约 8,135 步/秒，CUDA 约 6,619 步/秒，均为各自单次训练的采样和参数更新合计吞吐量，包含首次计算开销。本项目的小型网络可直接用 CPU 训练。

</details>

<a id="phase-5"></a>

## Phase 5 · 关节选择与连续目标角

将 42 个离散动作改为“选一个关节，再给出该关节的连续目标角”。开启预检后，混合 PPO 成功 292/300，离散 PPO 成功 298/300。在两者都成功的 290 个场景中，平均指令数从 9.07 降到 7.53。

回放配置为 `MuJoCo | Hybrid PPO`。

```powershell
uv run --locked python -m arm7.demo --policy examples/hybrid/policy.pt --seed 2000003 --view
```

[混合模型](examples/hybrid/policy.pt) · [训练参数](examples/hybrid/config.json) · [三种策略的完整对比](examples/hybrid/comparison.json) · [训练曲线](examples/hybrid/training.svg)

<details>
<summary>连续角度的计算、混合动作接口与训练命令</summary>

[混合策略](arm7/hybrid.py) 与离散 PPO 共用 16 维观测和两层 256 单元的 Tanh 网络结构，分别从零训练。混合模型有 75,798 个可训练参数，包含关节选择头、角度均值头、角度标准差头和价值头。

1. 先从 7 个关节中抽取一个关节。只从该关节对应的高斯分布抽取一个连续值 `z`，其余关节保持原位。
2. 设该关节限位的中点为 `m`，半区间为 `h`，当前角度为 `q`。计算 `c = clip((q - m) / h, -0.98, 0.98)`，再计算 `u = tanh(atanh(c) + 30 × z / h)`。这让初始采样靠近当前姿态，30° 是局部缩放系数，没有设成单步上限。
3. Gymnasium 混合环境 `ReachEnv(hybrid=True)` 接受 `(关节编号 1…7, 长度为 1 的 float32 数组 [u])`。环境将 `u` 从 [-1, 1] 换算成绝对目标角 `m + h × u`。直接调用控制器时仍传入度数，例如 `arm.execute([(2, 47.36)])`。

PPO 更新使用选中关节的对数概率加上该关节的条件对数密度。训练保留采样时的 `z`，避免靠近限位时对输出角度做数值不稳定的逆变换。对同一状态和关节，变换的雅可比项在新旧策略概率比中抵消。TensorBoard 中的混合策略熵是关节熵与连续变量条件微分熵的和，可能为负，不能与离散熵直接比较。

训练时关闭预检。评估温度为 0.35，关节概率使用带温度的 Softmax，连续变量标准差乘以温度的平方根。若预检拒绝了一个角度，允许同一关节尝试其他角度，每个关节最多 6 次，总计最多 42 次。所有候选均被拒绝时记作 `blocked`，单独报告。预检仅检查离散采样位置，不保证连续运动或真实机械臂绝对安全。

```powershell
# 指定目标与障碍物球心的世界坐标，单位为米
uv run --locked python -m arm7.demo --policy examples/hybrid/policy.pt --seed 2000003 --goal 0.60 -0.48 0.67 --obstacle 0.685 -0.183 0.462 --view

# 从零训练。可改成 --device cpu，日志写入 runs/ppo/hybrid-时间戳
uv run --locked python -m arm7.train_ppo --hybrid --device cuda

# 在相同的 300 个测试场景下比较线性基线、离散 PPO 和混合 PPO
uv run --locked python -m arm7.compare --hybrid examples/hybrid/policy.pt --output runs/ppo/hybrid_comparison
```

</details>

<details>
<summary>与离散 PPO 的配对结果、失败案例和训练曲线</summary>

两种 PPO 在同一硬件上各训练 1,024,000 个环境步，使用相同的目标生成方式、初始姿态、观测、奖励和 4 cm 阈值。混合策略取 GPU 训练第 500 轮的权重，训练过程中共完成 83,678 个回合。下表使用相同的 300 个场景（种子从 2000000 到 2000299）。

| 策略 | 成功 | 碰撞 | 超时 | 预检候选用尽 |
| --- | ---: | ---: | ---: | ---: |
| 离散 PPO，关闭预检 | 288（96.0%） | 10 | 2 | 0 |
| 混合 PPO，关闭预检 | 279（93.0%） | 19 | 2 | 0 |
| 离散 PPO，开启预检 | 298（99.3%） | 0 | 2 | 0 |
| 混合 PPO，开启预检 | 292（97.3%） | 0 | 7 | 1 |

开启预检后，两者都成功的 290 个场景中，混合 PPO 平均用了 7.53 条指令，离散 PPO 用了 9.07 条。累计转角从 136.33° 降至 121.37°，仿真运动时间从 1.57 s 降至 1.39 s，平均末端误差分别为 2.87 cm 和 2.82 cm。运动时间不含推理、预检或实际硬件开销。两种策略在这次实验中体现出成功率和动作开销的取舍，数据来自一次训练和同一分布的场景。

种子 `2000003` 下，混合模型先发出 J2 到 65.70°、J1 到 −35.54°，共用 6 条指令到达目标，误差约 3.56 cm。失败案例可用 `2000062` 观察关节接近限位时的反复微调，或用 `2000202` 复现候选全部被拒绝。后者只表明采样的动作没有通过预检，不能判定目标不可达。

![混合 PPO 训练期间各类结果的比例](examples/hybrid/training.svg)

本次训练和评估的原始文件位于 `runs/ppo/hybrid_cuda/`，其中 `eval/episodes.csv` 有 1,800 行数据。另一次 CPU 训练及其 200 个验证场景的结果位于 `runs/ppo/hybrid_cpu/`。两次训练均使用同一随机种子，硬件和运算精度会导致轨迹差异。

</details>

<a id="phase-5-1"></a>

### Phase 5.1 · 运动成本与几何脱困

从 Phase 5 权重出发，分别用原奖励和增加运动成本的奖励微调。留出集中，两组仅开启预检时均成功 295/300。新奖励组在推理时额外开启几何脱困后成功 298/300。

选择 `MuJoCo | Hybrid PPO 5.1` 观察单独预检，或选择 `MuJoCo | Phase 5.1 + Recovery` 查看脱困示例。用相同种子可直接比较两种模式。

```powershell
uv run --locked python -m arm7.demo --policy examples/phase51/policy.pt --seed 2000202 --view
uv run --locked python -m arm7.demo --policy examples/phase51/policy.pt --seed 2000202 --recover --view
```

[微调权重](examples/phase51/policy.pt) · [原奖励对照权重](examples/phase51/control.pt) · [训练配置](examples/phase51/config.json) · [训练曲线](examples/phase51/training.svg) · [原测试集](examples/phase51/comparison.json) · [补充集](examples/phase51/fresh.json) · [留出集](examples/phase51/holdout.json)

<details>
<summary>奖励项、微调命令和三批测试结果</summary>

#### 奖励如何计算

在原奖励上扣除以下成本。权重定义在 [efficiency.py](arm7/efficiency.py)，只用于训练。所有模型在评估时使用相同的原奖励和 4 cm 到达条件。

| 成本 | 计算方式 |
| --- | --- |
| 指令 | 每条再扣 0.07，加上原来的 0.04，共 0.11 |
| 时间和转角 | 0.15 × 实际仿真秒数 + (0.15 / 90) × 实际转过的度数 |
| 微调 | 单步实际转角小于 1° 扣 0.12，包括零位移 |
| 反向 | 连续两步操作同一关节且方向相反扣 0.12 |
| 碰撞 | 再扣 3，合计 7 |
| 靠近障碍物 | 动作结束时连杆胶囊与球体的最小间隙从 2.5 cm 减至 0，扣分从 0 线性增至 0.18 |

到达目标的最后一步免除微调与反向扣分，仍计入次数。发生碰撞后，只按停下前的实际运动计算成本。固定转速下时间和转角高度相关，二者平分每秒约 0.30 的成本。间隙只用于评价终点姿态，沿途仍由 MuJoCo 采样检查。上一条动作只用于计算奖励和统计，策略输入维度保持不变。

两组均重新初始化 Adam，使用相同的初始模型、种子和超参数，各追加 614,400 个环境步。训练时回合长短会分化，评估时逐个核对场景坐标。TensorBoard 的 `episode/base_return` 保留原始回报，`episode/episode_return` 使用实际训练奖励。另可查看 `episode/micro_steps`、`episode/reversals`、`episode/rotation_deg` 和 `episode/time_s`。

#### 脱困辅助与评估结果

默认加载模型时只做碰撞预检。`--recover` 额外启用[单关节几何计算](arm7/recovery.py)。如果最近 3 步合计接近目标不到 5 mm，或当前决策已有 4 个候选被拒绝，程序会把目标投影到各关节转动产生的末端圆周上。它将候选转角限制在 ±45° 及关节限位内，并考虑原幅度的 1/2、1/4 和 1/8。候选按预测末端距离排序，仅尝试能接近目标至少 1 mm 或能直接到达的动作。逐段预检通过后才发出指令，未找到合适动作则继续按网络采样。每次决策合计最多预检 42 次。

该辅助模块需要机械臂几何数据，仅在推理时使用。它与 `--no-guard` 互斥。用种子 `2000202` 可以看到，微调策略单独预检时用尽候选，开启辅助后有 1 条指令由几何计算给出，合计 4 条指令到达目标。演示输出中的 `recovery_steps` 和评估中的 `assisted` 分别记录实际执行的辅助指令数和使用辅助的场景数。

下表每列为 300 个场景的成功次数。前两批用于分析失败轨迹，第三批在加入脱困功能后首次评估。各组场景均来自同一任务分布。所有开启预检的组在这三批中都未检测到执行碰撞。

| 策略 | 原测试集（2000000 起） | 补充集（3000000 起） | 留出集（4000000 起） |
| --- | ---: | ---: | ---: |
| Phase 5，无预检 | 279 | 281 | 289 |
| 原奖励继续训练，无预检 | 285 | 281 | 294 |
| 新奖励继续训练，无预检 | 284 | 285 | 292 |
| Phase 5，预检 | 292 | 285 | 294 |
| 原奖励继续训练，预检 | 290 | 285 | 295 |
| 新奖励继续训练，预检 | 290 | 289 | 295 |
| 新奖励继续训练，预检与脱困辅助 | 296 | 297 | 298 |

留出集中，原奖励与新奖励微调组都成功的 292 个预检场景里，换用新奖励后，平均指令数从 6.90 降至 6.72，立即反向从 0.315 次降至 0.274 次，小于 1° 的微调从 0.226 次升至 0.240 次。关闭预检时，两组分别发生 3 次和 6 次碰撞。这次实验未证明新奖励单独提高了自主避障能力。

新奖励加脱困辅助在留出集的 56 个场景中执行了辅助指令。最终 1 个场景候选用尽（4000031），1 个超时（4000063）。与 Phase 5 原模型共同成功的 293 个场景里，平均指令数从 7.39 降至 6.52，累计转角从 120.78° 降至 116.66°，仿真运动时间从 1.38 s 降至 1.33 s，平均末端误差从 2.89 cm 降至 2.67 cm。这是整个方案的对比，时间不含推理和预检耗时。

```powershell
# 从同一个起点重新微调，去掉 --efficiency 即为原奖励对照组
uv run --locked python -m arm7.train_ppo --hybrid --init examples/hybrid/policy.pt --efficiency --device cuda --seed 31415 --updates 300 --lr 0.00013 --entropy 0.008

# 比较五种策略及脱困辅助。添加 --seed 4000000 并更换输出目录可复核留出集
uv run --locked python -m arm7.compare --efficient examples/phase51/policy.pt --control examples/phase51/control.pt --output runs/ppo/phase51_comparison
```

三份逐场景记录在 `runs/ppo/phase51/` 的 `eval`、`fresh`、`holdout` 子目录内，文件名均为 `episodes.csv`。

</details>

<a id="phase-6"></a>

## Phase 6 · 多障碍物与随机起点

从单球扩展到球、长方体和圆柱体。策略用注意力汇总最多 4 个障碍物的信息，训练时逐步增加障碍物数量和起点扰动。在只用于评估的 100 个四障碍物场景中，纯策略成功率从 Phase 5.1 的 36% 提高到 55%。

在 VS Code「运行和调试」中选择 `MuJoCo | Phase 6 Multi-obstacle`，按 F5。红色代表球体，橙色代表长方体，紫色代表圆柱体，绿色是目标。黄色点线记录末端每个仿真采样点。

```powershell
uv run --locked python -m arm7.demo --policy examples/phase6/policy.pt --level 4 --seed 7000078 --view
```

| 难度 | 更新轮次 | 障碍物 | 起始关节角 |
| --- | --- | --- | --- |
| 1 | 1–50 | 1 个随机半径球体 | 固定 HOME |
| 2 | 51–200 | 随机 1–2 个，三种形状 | HOME 附近小范围扰动 |
| 3 | 201–500 | 随机 1–3 个，三种形状 | HOME 附近大范围扰动 |
| 4 | 仅评估 | 固定 4 个，三种形状随机抽取 | 与第 3 档相同 |

本轮在 RTX 5070 Ti Laptop 上完成 500 轮 PPO 更新，共 1,024,000 个环境步。可查看[模型权重](examples/phase6/policy.pt)、[训练参数](examples/phase6/config.json)、[训练曲线](examples/phase6/training.svg) 和[评估汇总](examples/phase6/metrics.json)。

<details>
<summary>回放轨迹、编辑场景和导出图片</summary>

![四障碍物示例的 MuJoCo 仿真末帧及末端轨迹](examples/phase6/trajectory.png)

图中是种子 `7000078` 的成功示例。机械臂依次运动 J2、J1、J1、J2、J2、J2、J4、J5，共 8 条绝对角度指令，仿真耗时 1.94 秒，最终误差 3.72 cm。预检没有拒绝动作，未启用脱困。

[场景生成器](arm7/scene.py) 在回合边界切换难度。第三档各关节相对 HOME 的最大扰动为 ±[25, 15, 23, 22, 25, 20, 25]°，第二档取该范围的 45%。随机球半径为 4.5–9.5 cm。箱体沿世界坐标轴放置，圆柱竖直，尺寸均随机。生成时检查障碍物包围球间距、初始姿态和目标构型的接触，起终点至少相隔 32 cm。起终构型可行不能保证一定存在 32 步内的逐关节路径。

自定义 [scene.json](examples/phase6/scene.json) 中，`angles` 为七个初始角度（度），`goal` 与 `center` 为世界坐标（米）。`size` 依次使用球半径、长方体三轴半长、圆柱半径和半高，格式取决于 `kind`。各类型允许的尺寸上限见 `MAX_SIZE`。自定义场景需自行确认目标可达和障碍物不重叠。自定义场景下种子仍控制动作采样。

```powershell
# 加载可编辑的场景并导出末端轨迹
uv run --locked python -m arm7.demo --policy examples/phase6/policy.pt --scene examples/phase6/scene.json --seed 7000078 --snapshot runs/path.png
```

</details>

<details>
<summary>注意力模型、训练命令和四档评估</summary>

[策略实现](arm7/attention.py) 使用 53 维输入。前 13 维为七个关节角、末端位置和目标位置，其余为四组障碍物数据，每组包含中心、三轴半尺寸、形状独热编码和有效标记。空槽在 Softmax 前被屏蔽。机器人状态产生查询向量，各障碍物共享编码器。注意力分数包含可学习的点积和偏向末端附近物体的距离项，距离项采用轴对齐包围盒近似。真正的碰撞检查和训练中的净空成本使用 MuJoCo 对应几何体。

该模型共 85,814 个参数。保留上一版网络的状态通道和动作头，新增障碍物编码和加权汇总通道。仍由混合 PPO 选择关节和连续角度。训练关闭预检与脱困，沿用 Phase 5.1 奖励。TensorBoard 的 `run/curriculum` 记录当前难度，`episode/level`、`episode/obstacles` 记录已结束回合的平均难度与障碍物数量。

```powershell
# 从 Phase 5.1 混合模型迁移，在 8 个环境中进行课程训练
uv run --locked python -m arm7.train_ppo --multi --efficiency --init examples/phase51/policy.pt --device cuda --seed 61234 --lr 0.00023 --entropy 0.012 --updates 500

# 评估两个模型、三种推理模式，每档 100 个场景
uv run --locked python -m arm7.eval_multi --policy examples/phase6/policy.pt --count 100
```

本次逐回合记录在 `runs/ppo/phase6/eval/episodes.jsonl`，上面的评估命令默认写入 `runs/ppo/multi_eval/`。

下表为成功率。每档 100 个新场景，种子从 6000000 到 6000399。同一场景以两个模型和三种模式各运行一次，共 2,400 回合。每回合最多执行 32 条指令，在无碰撞的情况下，指令结束时末端距目标中心不超过 4 cm 即为成功。

| 难度 | 5.1 纯策略 | 6 纯策略 | 5.1 预检 | 6 预检 | 5.1 预检和脱困 | 6 预检和脱困 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 94% | 90% | 94% | 95% | 99% | 99% |
| 2 | 86% | 93% | 94% | 97% | 97% | 97% |
| 3 | 60% | 77% | 80% | 85% | 88% | 95% |
| 4 | 36% | 55% | 59% | 72% | 79% | 86% |

Phase 5.1 仅接收离末端最近的障碍物中心，Phase 6 能读取全部物体的形状、尺寸和位置，且接受过多障碍物训练。因此差异反映整套策略的变化，无法单独归因于注意力。两者启用预检时都检查所有物体。

在训练未覆盖的四障碍物场景中，Phase 6 纯策略有 38 次碰撞、7 次超时。启用预检后有 26 次超时、2 次找不到可执行动作。加上脱困后有 10 次超时、4 次找不到可执行动作，86 次成功中有 56 次实际使用了脱困。两种预检模式在本批场景都没有记录到碰撞。预检只检查仿真采样点，不能保证采样点之间或真实硬件上的安全。

</details>

<a id="phase-7"></a>

## Phase 7 · 连杆间距与关节转动方向

加入七根连杆与障碍物的表面间距，用雅可比矩阵估计正反转对间距的影响。对同一批 200 个四障碍物场景，纯策略的碰撞次数从 83 降至 39，超时次数从 12 增至 39。其中 22 次超时的最后 8 条指令都在动同一个关节。

在 VS Code「运行和调试」选择 `MuJoCo | Phase 7 Pure PPO`，按 F5。这个配置关闭碰撞预检和几何脱困，直接执行网络采样的指令。仿真仍会在检测到碰撞时终止回合。

```powershell
uv run --locked python -m arm7.demo --policy examples/phase7/policy.pt --level 4 --seed 7000078 --no-guard --view
```

[权重](examples/phase7/policy.pt) · [场景](examples/phase7/scene.json) · [训练配置](examples/phase7/config.json) · [训练曲线](examples/phase7/training.svg) · [评估统计](examples/phase7/metrics.json) · [课程切换曲线](examples/phase7/curriculum.svg)

<details>
<summary>回放轨迹、逐连杆间距图和导出命令</summary>

![Phase 7 四障碍物回放](examples/phase7/trajectory.png)

示例沿用 Phase 6 的种子 `7000078`。本次纯策略用了 10 条指令、2.13 秒仿真时间，最终误差 3.72 cm。最小间距出现在初始姿态，连杆 4 距第 2 个障碍物 6.13 cm。

![七根连杆在运动过程中与最近障碍物的表面间距](examples/phase7/clearance.svg)

间距图的每一行代表一根连杆，运动轴标注在上方，较短的指令可能没有足够空间显示轴号。颜色表示该连杆到所有障碍物中最近一个的表面间距，白圈表示全程最小采样值。间距图单独按仿真帧测量，包含初始姿态，排除触碰后被控制器回退的姿态。它不参与动作决策，也不包含地面或自碰撞间距。

```powershell
# 也可以编辑初始角、目标和障碍物，再导出轨迹和间距图
uv run --locked python -m arm7.demo --policy examples/phase7/policy.pt --scene examples/phase7/scene.json --seed 7000078 --no-guard --snapshot path.png --clearance-plot clearance.svg
```

</details>

<details>
<summary>95 维观测、迁移训练和配对评估</summary>

[观测计算](arm7/scene.py) 在原有 53 维输入后增加 42 维，合计 95 维。

- 28 个表面间距对应 4 个障碍物和 7 根连杆。MuJoCo 计算各几何体之间的距离，超过 35 cm 按 35 cm 记录。空槽不参与汇总。
- 14 个方向特征对应 7 个关节的正反转。用连杆最近点的雅可比矩阵估计关节旋转时该点朝障碍物移动的速度。距离越小，同样的接近速度权重越高。每个方向取所有连杆和障碍物组合中的最大值，再用 `log1p` 压缩。它只反映当前姿态附近的趋势，不能预测整段路径。

[网络](arm7/attention.py) 同时保留注意力加权的接近程度和每根连杆最接近障碍物的程度，避免遗漏靠近肘部的物体。每个关节共用一个小型 MLP，根据两个方向的接近趋势和角度分布参数，调整关节选择分数、角度分布的均值和对数标准差。训练和纯策略推理均不预演候选动作。

模型有 93,273 个参数。从 Phase 6 迁移时将新增输入的权重和调整网络的输出层初始化为零，保留原有策略的初始输出。沿用 Phase 6 的运动成本和奖励，新增调整网络使用主网络 3 倍的学习率。8 个 MuJoCo 环境每轮各采样 256 步，先在第 3 档训练 100 轮，随后切换到第 4 档训练 400 轮，在回合重置时生效。共 1,024,000 个环境步。

```powershell
uv run --locked python -m arm7.train_ppo --clearance --efficiency --init examples/phase6/policy.pt --device cuda --seed 71234 --lr 0.00022 --entropy 0.010 --updates 500
uv run --locked python -m arm7.eval_multi --policy examples/phase7/policy.pt --baseline examples/phase6/policy.pt --seed 8100000 --count 200 --output runs/ppo/clearance_eval
```

使用种子 8100000 至 8100799，每档 200 个新场景。两个模型使用相同的初始关节角、目标、障碍物、采样种子和温度 0.35。成功要求在 32 条指令内无碰撞地到达目标中心 4 cm 以内。第四档的障碍物数量在 Phase 7 训练中已出现，评估检验的是新布局。

每个场景分别运行两种模型的纯策略、预检、预检加脱困三种模式，并额外测试一次屏蔽新输入的 Phase 7 纯策略，共 5,600 回合。本次逐回合日志保存在 `runs/ppo/phase7/eval/episodes.jsonl`。评估文件中 `attention` 对应 Phase 6，`clearance` 对应 Phase 7，`ablated` 表示保持 Phase 7 权重不变，将距离全部置为 35 cm、方向特征置零。该对照只能说明推理时对这些输入的依赖程度。两版之间还存在训练步数、训练场景和网络结构差异。

| 难度 | 6 纯策略成功率 | 7 纯策略成功率 | 6 纯策略碰撞率 | 7 纯策略碰撞率 | 7 预检成功率 | 7 预检加脱困成功率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 96% | 96% | 3% | 0.5% | 96% | 99.5% |
| 2 | 88% | 92% | 9.5% | 3% | 93.5% | 98% |
| 3 | 74% | 83% | 18.5% | 5.5% | 84% | 94.5% |
| 4 | 52.5% | 61% | 41.5% | 19.5% | 68.5% | 87% |

在 200 个四障碍物场景中，纯策略成功数从 105 提高到 122，碰撞数从 83 降到 39，超时数从 12 增至 39。按场景配对重采样 10,000 次，成功率差值的 95% Bootstrap 区间为 +2 至 +15 个百分点，碰撞率差值为 −29 至 −15 个百分点。区间只覆盖本次场景抽样的不确定性，未涵盖不同训练种子。屏蔽新增输入后，Phase 7 纯策略的成功率为 40.5%，碰撞率为 55.5%。

仅开启预检时，四障碍物成功率从 Phase 6 的 70.5% 降到 68.5%。同时开启脱困后从 80.5% 提高到 87%，其中 174 次成功里有 97 次使用了脱困。两种预检模式都没有记录到碰撞，仿真采样点之间仍可能漏检。

四障碍物纯策略超时的 39 个回合中，22 个回合最后 8 条命令都在调整同一个关节。可用下面的命令复现其中一例，检查关节选择和末端轨迹。

```powershell
uv run --locked python -m arm7.demo --policy examples/phase7/policy.pt --level 4 --seed 8100603 --no-guard --view
```

</details>

<a id="phase-8"></a>

## Phase 8 · 动作历史与停滞惩罚

把最近 4 条动作和每步进展加入观测，并对连续小幅、低进展的动作扣分。在 400 个新四障碍物场景中，最后 8 步只动同一关节且超时的回合从 39 个降到 1 个。纯策略成功率提高了 8.75 个百分点，碰撞率也上升了 1.75 个百分点。

在 VS Code「运行和调试」中选择 `MuJoCo | Phase 8 History PPO`，按 F5。演示关闭预检与几何脱困。绿色为末端目标，黄色点线为末端轨迹。

```powershell
uv run --locked python -m arm7.demo --policy examples/phase8/policy.pt --level 4 --seed 8100603 --no-guard --view
```

| 新四障碍物场景，400 个 | 成功率 | 超时率 | 碰撞率 | 最后 8 步同一关节并超时 |
| --- | ---: | ---: | ---: | ---: |
| Phase 7 | 69% | 17.5% | 13.5% | 39 次 |
| Phase 8 | 77.75% | 7% | 15.25% | 1 次 |
| Phase 8 屏蔽历史 | 69.25% | 19.75% | 11% | 55 次 |

[模型](examples/phase8/policy.pt) · [训练参数](examples/phase8/config.json) · [训练曲线](examples/phase8/training.svg) · [原场景复测](examples/phase8/metrics.json) · [新场景测试](examples/phase8/holdout.json) · [示例场景](examples/phase8/scene.json)

<details>
<summary>示例轨迹、历史编码与两项停滞惩罚</summary>

![Phase 8 四障碍物回放](examples/phase8/trajectory.png)

图中是种子 `8100603`。Phase 7 连续 32 步选择 J4，超时时距目标 30.87 cm。Phase 8 依次选择 J6、J2、J1、J2、J4、J1、J2、J2、J4、J6，仿真耗时 1.08 秒，末端误差 1.66 cm。[七根连杆的间距图](examples/phase8/clearance.svg) 显示最小采样间距为 2.24 cm。

### 策略怎样记住刚才的动作

[动作历史](arm7/history.py) 保存最近 4 条已执行指令，最近的一条排在最前面，回合重置时清空。每条记录用 7 维独热编码表示关节编号，另有带符号的实际转角（除以 30°）、末端接近目标的距离（除以 5 cm）、距离变化绝对值小于 5 mm 的标记。目标距离减少时进展为正。新观测共有 135 维，前 95 维和 Phase 7 相同。

[策略和价值网络](arm7/attention.py) 共用带有历史输入的 MLP。另一个小型 MLP 在七个关节间共享参数，分别根据各关节近期的运动情况调整选择分数、角度分布均值和对数标准差。采用固定窗口，因此普通 PPO 小批次训练就能利用历史。初始迁移保留 Phase 7 的输出，历史输入的新权重和新分支的输出层从零开始学习。

训练在 Phase 7 的成本上加两项互斥的[停滞惩罚](arm7/rollout.py)。成功或碰撞结束时不追加惩罚。每次判断均包含刚执行的动作。

- 最近 3 步都选了同一关节，每步转角绝对值不超过 6°，且累计靠近目标不足 5 mm，扣 0.25。
- 未触发上一条时，如果最近 4 步每步转角绝对值都不超过 6°，且每步目标距离变化的绝对值都小于 5 mm，扣 0.10。

选择同一关节多次仍然合法。训练时没有碰撞预检、几何脱困或强制换轴。TensorBoard 的 `episode/stall_steps` 和 `episode/stall_cost` 分别记录每回合平均触发次数和平均扣分。

</details>

<details>
<summary>训练命令、原场景复测和新场景统计</summary>

沿用 Phase 7 的课程比例，前 60 轮使用 1～3 个障碍物，从第 61 轮起新回合固定 4 个障碍物。每轮 8 个环境各采样 256 步，300 轮合计 614,400 步。新增历史分支的学习率为主网络的 5 倍。曲线以最近 10 轮完成的回合数加权，并标出切换难度的时间。

```powershell
uv run --locked python -m arm7.train_ppo --history --efficiency --init examples/phase7/policy.pt --device cuda --seed 81234 --lr 0.00012 --entropy 0.012 --updates 300
uv run --locked python -m arm7.eval_multi --policy examples/phase8/policy.pt --baseline examples/phase7/policy.pt --count 200 --seed 8100000 --output runs/ppo/history_eval
uv run --locked python -m arm7.eval_multi --policy examples/phase8/policy.pt --baseline examples/phase7/policy.pt --level 4 --raw-only --count 400 --seed 8800000 --output runs/ppo/history_holdout
```

复测使用 Phase 7 原有的 800 个场景，各档 200 个。每个场景运行两个版本的纯策略、预检、预检加脱困，并额外运行一次屏蔽历史输入的 Phase 8 纯策略。另用 400 个新四障碍物场景测试三种无辅助策略。模型均使用相同初始姿态、目标、障碍物、动作采样种子和温度 0.35。每回合最多 32 条指令，末端距目标不超过 4 cm 且无碰撞为成功。

评估中将超时且最后 8 条指令都选了同一关节的回合记作 `repeated_timeout`，以便与上一版复盘对齐。这个统计口径独立于训练的扣分条件。报告中 `clearance` 为 Phase 7，`history` 为 Phase 8，`ablated` 为仅在推理时把历史置零的 Phase 8。

| 原场景复测 | 7 纯策略成功率 | 8 纯策略成功率 | 8 预检成功率 | 8 预检加脱困成功率 | 纯策略超时次数 7 → 8 | 纯策略碰撞次数 7 → 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 个球 | 96% | 98% | 98% | 99.5% | 7 → 3 | 1 → 1 |
| 1～2 个障碍物 | 92% | 94.5% | 97% | 99% | 10 → 5 | 6 → 6 |
| 1～3 个障碍物 | 83% | 89% | 92% | 95.5% | 23 → 7 | 11 → 15 |
| 4 个障碍物 | 61% | 74% | 82% | 91% | 39 → 10 | 39 → 42 |

Phase 7 在四障碍物场景中有 22 次超时且最后 8 步只动一个关节。对应场景在 Phase 8 下有 12 次成功、7 次碰撞和 3 次其他超时。下图保留全部 22 个场景，未按 Phase 8 表现筛选。

![22 个原超时场景的逐指令对照](examples/phase8/commands.svg)

新场景中两版纯策略的成功率差为 +8.75 个百分点，按场景配对重采样 10,000 次得到的 95% 区间为 +5.50 至 +12.25 个百分点。碰撞率差为 +1.75 个百分点，区间为 −1.25 至 +4.75 个百分点。两批测试中碰撞数均有增加，仍需关注。上述区间未计入不同训练种子的波动。屏蔽历史只能测量当前策略对历史输入的依赖，无法单独区分额外训练、历史输入和停滞扣分各自的训练收益。

本次逐回合日志分别在 `runs/ppo/phase8/eval/episodes.jsonl` 和 `runs/ppo/phase8/holdout/episodes.jsonl`。两版开启预检时在原场景复测中都未记录到碰撞。控制器只检查采样点，不能据此保证连续路径或实机安全。

</details>

<a id="phase-9"></a>

## Phase 9 · 关节转动途中的碰撞风险

在 Phase 8 记录的 103 次碰撞中，有 39 次指令的目标姿态并未接触障碍物。Phase 9 对每个关节的正反转分别估计首次接触角。在 400 个新四障碍物场景中，纯策略碰撞率从 21% 降到 3.5%，超时率从 5.75% 升到 10.5%。

在 VS Code「运行和调试」中选择 `MuJoCo | Phase 9 Arc PPO`，按 F5。默认关闭 MuJoCo 碰撞预检和几何脱困。绿色为目标，黄色点线为末端轨迹。

```powershell
uv run --locked python -m arm7.demo --policy examples/phase9/policy.pt --level 4 --seed 8100684 --no-guard --view
```

[模型](examples/phase9/policy.pt) · [配置](examples/phase9/config.json) · [训练曲线](examples/phase9/training.svg) · [场景](examples/phase9/scene.json) · [连杆间距](examples/phase9/clearance.svg)

[四档复测](examples/phase9/metrics.json) · [旧四障碍物场景](examples/phase9/retest.json) · [新四障碍物场景](examples/phase9/holdout.json)

<details>
<summary>途中碰撞案例、接触角估计与风险评分</summary>

![Phase 9 四障碍物场景](examples/phase9/trajectory.png)

在种子 `8100684` 下，Phase 8 的第 4 条指令要求 J2 从 26.57° 转到 53.50°。目标姿态无接触，途中 J2 到达约 37.34° 时，连杆 7 碰到场景列表第 2 项的球体。把 Phase 9 的估算方法用于这条旧指令，得到约 34.61° 的首次接触角。实际运行 Phase 9 时，策略从第一步就选择了不同的角度，9 步到达目标，末端误差 3.51 cm，仿真耗时 1.95 秒。

![独立回放旧指令时的连杆间距及采样接触点](examples/phase9/contact.svg)

### 从当前姿态估算碰撞角

Phase 8 两批共 600 个四障碍物场景中，无辅助运行发生 103 次碰撞。首条指令发生 48 次，换轴后发生 52 次，连续同轴发生 3 次。用单独的 MuJoCo 数据对象将发生碰撞的关节直接置于目标角后，39 次的目标姿态无接触。只检查目标角会漏掉这些途中碰撞。

[几何计算](arm7/arc.py) 沿胶囊形连杆中心线每隔不超过 4 cm 取点。球体直接使用其球心和半径，箱体和圆柱体用多个球近似。对每个受当前关节影响的采样点，计算它绕关节轴旋转所画的圆与障碍球的交角，取两个方向最早的估计接触角，最多看 75°。每个关节得到两个角度，合计 14 维，与上一版的状态和动作历史拼成 149 维观测。

[策略网络](arm7/attention.py) 先根据 Phase 8 的角度分布均值计算对应转角，再将其与估计接触角比较。接近或超过估计值时，网络会降低该关节的选择分数。初始风险系数为 2，可参与训练。一个共享 MLP 同时学习调整选择分数和角度分布。所有关节仍可被选中，目标角只受机械关节限位约束。

这里的 `--no-guard` 关闭对具体候选指令的逐帧试走，仍然保留策略内部的几何估算。估算不覆盖自碰撞和地面，形状近似也可能高估或低估间距。实际执行沿用 MuJoCo 采样接触检测，不能据此保证连续运动或实机安全。

</details>

<details>
<summary>训练命令、三批配对测试与消融结果</summary>

由 Phase 8 迁移，保留动作历史、停滞惩罚和运动成本。模型共 108,096 个参数，新增分支和风险系数使用主网络 6 倍的学习率。前 40 轮训练 1～3 个障碍物，随后 160 轮训练 4 个障碍物，合计 409,600 个环境步。

```powershell
uv run --locked python -m arm7.train_ppo --arc --efficiency --init examples/phase8/policy.pt --device cuda --seed 91234 --lr 0.000105 --entropy 0.012 --updates 200
uv run --locked python -m arm7.eval_multi --policy examples/phase9/policy.pt --baseline examples/phase8/policy.pt --count 200 --seed 8100000 --output runs/ppo/arc_eval
uv run --locked python -m arm7.eval_multi --policy examples/phase9/policy.pt --baseline examples/phase8/policy.pt --level 4 --raw-only --count 400 --seed 8800000 --output runs/ppo/arc_retest
uv run --locked python -m arm7.eval_multi --policy examples/phase9/policy.pt --baseline examples/phase8/policy.pt --level 4 --raw-only --count 400 --seed 9800000 --output runs/ppo/arc_holdout
```

三批测试共 1,600 个布局、8,000 回合。两个版本使用相同布局、动作采样种子、温度 0.35、32 步上限和 4 cm 到达阈值。下表关闭预检和脱困，箭头从 Phase 8 指向 Phase 9。

| 场景 | 布局数 | 成功率 | 碰撞率 | 超时率 |
| --- | ---: | ---: | ---: | ---: |
| 第 1 档 | 200 | 98% → 98.5% | 0.5% → 0% | 1.5% → 1.5% |
| 第 2 档 | 200 | 94.5% → 99% | 3% → 0% | 2.5% → 1% |
| 第 3 档 | 200 | 89% → 93.5% | 7.5% → 2% | 3.5% → 4.5% |
| 第 4 档 | 200 | 74% → 81.5% | 21% → 4% | 5% → 14.5% |
| 第 4 档旧场景复测 | 400 | 77.75% → 88.25% | 15.25% → 2% | 7% → 9.75% |
| 第 4 档新场景 | 400 | 73.25% → 86% | 21% → 3.5% | 5.75% → 10.5% |

新场景中，首条指令碰撞由 36/400 降至 2/400。换轴指令碰撞由 47/3,252 降至 11/4,125，连续同轴碰撞分别为 1/735 和 1/708。仅运动中途碰撞而终点无接触的回合由 32 次降至 8 次。按场景配对重采样 10,000 次，成功率差值的 95% 区间为 +9.25 至 +16.5 个百分点，碰撞率为 −21.5 至 −13.75 个百分点，超时率为 +1.75 至 +7.75 个百分点。这里只评估了一次训练的权重。

新场景中 Phase 9 有 42 次超时，其中 38 次在最后 8 步使用了至少 3 个关节，未出现连续 8 步只动同一关节的超时。把 14 个新输入全部设为 75° 后，成功率为 68.5%，碰撞率为 29.75%。这项对照同时消除了几何偏好所依据的信号，只能说明已训练策略对该信息的依赖程度。

首批第 4 档的 200 个场景另测了两种辅助模式。Phase 9 开启预检时成功率为 83.5%，再加脱困时为 93%。后一组 186 次成功中有 81 次实际使用了脱困。两组均未记录到采样碰撞。

报告中的 `history`、`arc`、`ablated` 分别表示 Phase 8、Phase 9、屏蔽估计角的 Phase 9。分组碰撞统计见 `contacts`，分母为相应类型的指令数。逐回合日志在 `runs/ppo/phase9/` 下的 `eval`、`retest`、`holdout` 子目录。

</details>

<a id="phase-10"></a>

## Phase 10 · 多步规划、策略蒸馏与按需搜索

Phase 9 在种子 `9800000` 至 `9800399` 的 400 个场景中仍有 56 次失败。本阶段先检查失败场景是否有可行路径，再比较不同搜索深度，最后用三步规划的成功轨迹训练学生策略。

用 `MuJoCo | Phase 10 Three-step Beam` 回放固定三步搜索。下面的命令与快速运行使用同一场景，模型换为冻结的 Phase 9 权重。将 `--beam 3` 改为 `--beam 1` 可对照单步搜索。

```powershell
uv run --locked python -m arm7.demo --policy examples/phase9/policy.pt --beam 3 --width 8 --level 4 --seed 9800140 --view
```

![同一场景的两种末端距离曲线](examples/phase10/detour.svg)

图中使用冻结的 Phase 9 网络。种子 `9800140` 下，原策略执行 32 步后超时。三步规划第一条指令选择 J4，末端距离从 106.6 cm 增至 113.5 cm，之后按 J3、J2、J4、J1、J4、J2、J1 的顺序运动，最终误差 3.95 cm。这条可行路径允许暂时远离目标，不能据此断定所有可行路径都必须绕行。

[MuJoCo 轨迹](examples/phase10/trajectory.png) · [逐连杆间距](examples/phase10/clearance.svg) · [可编辑场景](examples/phase10/scene.json)

### 10.1 失败场景诊断

从上一轮种子 9800000～9800399 中提取 56 个失败回合。42 个超时回合中，10 个在最后 8 步内相对该段起点的最佳距离改善不足 5 mm，另 32 个曾改善至少 5 mm。14 个碰撞回合中，13 条指令沿运动方向的转角达到或超过估计接触角，仍被软风险模型采样。剩余一例是连杆 5 与连杆 7 的自碰撞，障碍物近似没有覆盖它。

对原始失败场景复测时，普通预检成功 8 次，预检加几何脱困 41 次，单步搜索 34 次，三步搜索 52 次，五步搜索 49 次。固定宽度下选用三步作为教师。三步未解的 4 例中，另外 3 例由五步、普通预检、几何脱困分别解决。种子 `9800109` 额外尝试更大预算后，在深度 4、宽度 32 时找到 8 步路径。**56 条成功路径已独立逐指令回放验证**。逐例选取的成功路径与追加搜索均不计入固定预算的算法成功率。

[逐场景对比 CSV](examples/phase10/failures.csv) · [失败轨迹和碰撞详情](examples/phase10/failures.jsonl) · [成功指令与逐步距离](examples/phase10/solutions.jsonl) · [诊断统计](examples/phase10/diagnosis.json)

### 10.2 搜索如何工作

[规划器](arm7/beam.py) 在独立的 MuJoCo 数据对象中试走，使用真实执行的相同角度采样间隔。每个节点最多生成 8 个候选，来自 PPO 高分关节的均值角、末端绕轴圆弧上最接近目标的角度、缩短的动作及反向探索。单步和多步使用相同候选生成规则。碰撞分支被丢弃，每层合并近似相同的关节姿态，保留最多 8 个节点。

评分采用累计折扣训练奖励加上末端状态的折扣 Critic 估值，折扣系数为 0.97。奖励包含 Phase 9 的运动、间距和停滞成本。优先返回最早到达目标的一层中累计奖励最高的路径。三步搜索每批最多 3 条指令，按序执行，真实执行前逐条复检，姿态偏离预期时丢弃剩余队列。每回合总预算仍为 32 条指令。

**按需搜索**先使用带逐条预检的网络。在出现候选被拒、最近 4 步净进展小于 1 cm 或已执行 10 条指令时，切换到该网络的三步规划，直至回合结束。学生模式和 Phase 9 模式均只加载各自的一份网络。

### 10.3 蒸馏与对照

在单独的 2,400 个训练场景中，三步教师成功 2,323 次。仅回放成功指令，按场景种子末位是否为 0 分离训练和验证集，共 2,088 个训练场景的 12,106 条指令、235 个验证场景的 1,346 条指令。学生从 Phase 9 权重启动，以关节交叉熵和所选关节的绝对角度回归为主要损失，保留对原策略分布和价值的约束。训练 10 轮，按验证损失选模型。随后进行 100 轮 PPO 微调，共 204,800 步。另从 Phase 9 直接续训相同种子和预算，作为对照。

[教师统计](examples/phase10/teacher.json) · [模仿学习记录](examples/phase10/distillation.json) · [模仿权重](examples/phase10/bc.pt) · [学生权重](examples/phase10/student.pt) · [学生训练曲线](examples/phase10/training.svg) · [等步数对照权重](examples/phase10/control.pt)

[学生训练配置](examples/phase10/student.json) · [续训对照配置](examples/phase10/control.json)

<a id="phase-10-results"></a>

### 独立测试

首批 400 个新场景用于比较方案，之后再用种子 10300000～10300399 的 400 个全新四障碍物场景确认结果。下表只使用后一批。目标误差上限为 4 cm。每个版本共享布局和采样种子，搜索使用确定性候选。

| 模式 | 成功 | 碰撞 | 超时 | 每条指令平均决策耗时 | 每回合平均决策总耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phase 9 无预检 | 333（83.25%） | 20 | 47 | 0.88 ms | 11.74 ms |
| Phase 9 逐条预检 | 341（85.25%） | 0 | 59 | 0.98 ms | 14.09 ms |
| Phase 9 预检加脱困 | 368（92%） | 0 | 32 | 1.01 ms | 12.91 ms |
| Phase 9 单步搜索 | 341（85.25%） | 0 | 59 | 5.05 ms | 62.83 ms |
| Phase 9 三步搜索 | 385（96.25%） | 0 | 15 | 14.33 ms | 96.89 ms |
| Phase 9 按需搜索 | 392（98%） | 0 | 8 | 3.86 ms | 40.16 ms |
| 学生无预检 | 329（82.25%） | 7 | 64 | 0.88 ms | 12.29 ms |
| 学生逐条预检 | 334（83.5%） | 0 | 66 | 0.97 ms | 13.83 ms |
| 学生按需搜索 | 394（98.5%） | 0 | 6 | 3.71 ms | 37.61 ms |
| 直接续训无预检 | 351（87.75%） | 12 | 37 | 0.88 ms | 11.69 ms |
| 直接续训按需搜索 | 392（98%） | 0 | 8 | 3.60 ms | 36.86 ms |

三步相对单步的成功率提升 11 个百分点，配对重采样 95% 区间为 +7.75 至 +14.5 个百分点。学生按需搜索相对 Phase 9 按需搜索的差值只有 +0.5 个百分点，区间为 −1.25 至 +2.25 个百分点。学生单独运行时也未超过等步数续训。当前证据支持多步规划，尚不能认定蒸馏本身提高了成功率。区间只反映场景差异。

学生按需模式在 223 个回合中启动过搜索。平均值包含队列中已有指令的快速取出，单次决策 P95 为 36.50 ms，实际启动一次搜索平均耗时 29.15 ms。计时使用本机 5 个 CPU 工作进程，包含动作生成和预检，排除环境执行及渲染。零次采样碰撞不代表连续路径或实机安全。

[方案比较](examples/phase10/comparison.json) · [独立测试和配对区间](examples/phase10/final.json)

<a id="reproduce-10"></a>

### 复现 Phase 10

只想复核上表的学生策略时，可直接评估现有权重。下面的命令会在同一批 400 个场景中比较纯策略、预检和按需搜索。

```powershell
uv run --locked python -m arm7.plan_eval --policy examples/phase10/student.pt --seed 10300000 --count 400 --workers 5 --modes raw guard adaptive --output runs/repro10/student_eval
```

<details>
<summary>从失败诊断到学生蒸馏、等步数续训和独立评估</summary>

训练输出目录需使用新路径。以下示例在 `runs/repro10` 下生成权重和逐回合记录。

如无本地 Phase 9 日志，可跳过 `arm7.diagnose`，将两条带 `--cohort` 的命令都指向 `examples/phase10/failures.jsonl`。

```powershell
# 1. 诊断失败回合，验证搜索路径
uv run --locked python -m arm7.diagnose --output runs/repro10/failures.jsonl
uv run --locked python -m arm7.plan_eval --cohort runs/repro10/failures.jsonl --modes raw guard recovery d1 d3 d5 --output runs/repro10/failures
uv run --locked python -m arm7.verify_paths --cohort runs/repro10/failures.jsonl --log runs/repro10/failures/episodes.jsonl --output runs/repro10/verified

# 2. 生成教师轨迹，进行行为克隆
uv run --locked python -m arm7.plan_eval --modes d3 --seed 10200000 --count 2400 --workers 7 --output runs/repro10/teacher
uv run --locked python -m arm7.distill --data runs/repro10/teacher/episodes.jsonl --output runs/repro10/bc

# 3. 微调学生并从 Phase 9 等步数续训作为对照
uv run --locked python -m arm7.train_ppo --arc --efficiency --init runs/repro10/bc/policy.pt --device cuda --seed 100234 --lr 0.00007 --entropy 0.009 --updates 100 --output runs/repro10/student
uv run --locked python -m arm7.train_ppo --arc --efficiency --init examples/phase9/policy.pt --device cuda --seed 100234 --lr 0.00007 --entropy 0.009 --updates 100 --output runs/repro10/control

# 4. 在相同场景上评估三组权重
uv run --locked python -m arm7.plan_eval --seed 10300000 --count 400 --workers 5 --modes raw guard recovery d1 d3 adaptive --output runs/repro10/final9
uv run --locked python -m arm7.plan_eval --seed 10300000 --count 400 --workers 5 --policy runs/repro10/student/policy.pt --modes raw guard adaptive --output runs/repro10/final10
uv run --locked python -m arm7.plan_eval --seed 10300000 --count 400 --workers 5 --policy runs/repro10/control/policy.pt --modes raw adaptive --output runs/repro10/finalControl
```

</details>

<a id="phase-11"></a>

## Phase 11 · 多解逆运动学、顺序搜索与 IK 引导的 PPO

本阶段把末端位置容差收紧到 **1 mm**。目标不约束姿态，仍然最多执行 32 条单关节绝对角度指令。场景生成器内部用于构造目标的关节角不会传给 IK 或策略。所有方法都从初始关节角、末端目标位置和场景几何出发。

**推荐回放**　选择 VS Code 的 `MuJoCo | Phase 11 Combined`，或运行下面的命令。若要观察新训练的网络，选择 `MuJoCo | Phase 11 IK PPO`。

```powershell
# 先搜 IK 关节顺序，无法直达时调用 Phase 10，再用 IK 精调
uv run --locked python -m arm7.phase11 --mode combined --seed 12000048 --view

# 在同一个可编辑场景中运行 170 维 IK 引导 PPO，加逐条预检
uv run --locked python -m arm7.phase11 --mode guard --seed 12000048 --scene examples/phase11/scene.json --view

# 只用 IK 和顺序搜索，查看一个固定顺序无法通过的场景
uv run --locked python -m arm7.phase11 --mode multi --seed 11000000 --view
```

![先绕开障碍物再精调的 MuJoCo 轨迹](examples/phase11/trajectory.png)

种子 `12000048` 的组合方案先用 9 条指令到达距目标 37.80 mm 的位置，再用 7 条指令将误差缩小到 0.032 mm。这个例子中，带预检的 IK 引导 PPO 用了 9 条指令，误差为 0.074 mm。绿色球沿用原模型的 40 mm 显示半径，实际判定使用末端到球心的距离。去掉 `--view` 可查看 `distance_mm`、`commands`、`stage` 和 `time_s`。

### 11.1 从末端目标求关节角

[逆运动学求解器](arm7/ik.py) 在独立的 MuJoCo 状态中用末端位置雅可比矩阵做阻尼最小二乘迭代。阻尼系数为 0.03，每轮最大单关节变化为 0.22 rad，投影到各自限位。首次从当前关节角求解，之后最多尝试 7 组高斯扰动起点。直接规划的标准差为 25°，近目标精调为 4°。只接受误差不超过 1 mm 且无采样接触的终点。

### 11.2 搜索逐关节运动顺序

每个候选构型中，每个关节最多直接转到目标角一次。用 7 位掩码表示哪些关节已完成，不同顺序到达同一子集时姿态相同。深度优先搜索最多访问 128 种子集，按 [控制器](arm7/controller.py) 相同的插值步长检查整段运动。找不到顺序时继续尝试下一组 IK 解。

`combined` 先用上述搜索。找不到完整路径时，调用冻结的 [Phase 10 学生模型](examples/phase10/student.pt) 和按需搜索进入 40 mm 区域，再用剩余指令预算做局部 IK。两段共用同一个 32 步上限。**组合方案没有调用 Phase 11 新训练的 PPO**，下表单独列出两者的结果。

### 11.3 IK 引导 PPO 与训练速度

[训练环境](arm7/rollout.py) 保留 149 维观测，增加 7 个 IK 目标角、7 个目标角与当前角之差、7 个到位标记。[策略网络](arm7/ik_ppo.py) 使用 128 和 64 单元的两层 MLP 及各关节共享的分支。策略选择某关节直接到达参考角，或给参考角加连续修正量 `30° × z`，最后按限位截断。参考角取首个有效 IK 终点，不搜索运动顺序。找不到解时只允许相对当前角度做修正。

三组都从零训练，每组 120 轮、122,880 个环境步、32,417 个参数，固定第 4 档场景，不做候选预检。训练种子均为 `111234`。每轮 8 个环境各采样 128 步，按最近 10 轮完成的回合数加权。

| 训练方式 | 首次达到 50% 成功率 | 最后 10 轮成功率 |
| --- | ---: | ---: |
| 无 IK，以当前角为参考 | 未达到 | 0% |
| 保留 IK 动作和到位掩码，屏蔽新增网络特征 | 63,488 步（第 62 轮） | 62.78% |
| 完整 IK 引导 | 38,912 步（第 38 轮） | 78.32% |

![相同采样预算下三种 PPO 的训练成功率](examples/phase11/learning.svg)

这次训练中，完整输入达到 50% 所用的环境步数比屏蔽特征组少约 39%。该指标衡量采样效率。只有一个训练种子，还不能推断不同随机初始化下的平均收敛速度。

[引导权重](examples/phase11/policy.pt) · [配置](examples/phase11/config.json) · [训练曲线](examples/phase11/training.svg) · [屏蔽特征权重](examples/phase11/blind.pt) · [屏蔽特征曲线](examples/phase11/blind.svg) · [无 IK 权重](examples/phase11/control.pt) · [无 IK 曲线](examples/phase11/control.svg)

### 11.4 同场景对比

两批各 400 个四障碍物场景，种子从 `11000000` 和 `12000000` 开始。每种模式都使用完全相同的起点、目标和障碍物。第一批用来比较方案，第二批用于独立复核。成功轨迹都在另一个 MuJoCo 状态中按原顺序逐条回放验证。

| 模式 | 首批成功 | 留出成功 | 碰撞次数合计 | 误差 mm | 指令数 | 运动 s | 计算 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed` 单解、固定 J1 到 J7 | 60 | 49 | 0 | 0.292 | 7.00 | 1.18 | 0.40 |
| `single` 单解、搜索顺序 | 230 | 221 | 0 | 0.276 | 7.00 | 1.27 | 4.58 |
| `multi` 多解、搜索顺序 | 359 | 359 | 0 | 0.277 | 7.00 | 1.54 | 17.96 |
| `control` 无 IK 的 PPO | 0 | 0 | 38 | — | — | — | 20.10 |
| `blind` 屏蔽 IK 特征 | 290 | 278 | 182 | 0.283 | 9.36 | 2.33 | 7.79 |
| `raw` IK 引导 PPO | 313 | 309 | 38 | 0.282 | 9.38 | 2.00 | 9.43 |
| `guard` IK 引导 PPO 加预检 | 323 | 317 | 0 | 0.284 | 9.44 | 2.00 | 11.27 |
| `phase10` 仍按 40 mm 停止 | 0 | 0 | 0 | — | — | — | 38.56 |
| `refine` Phase 10 加 IK 精调 | 395 | 391 | 0 | 0.335 | 16.61 | 1.98 | 38.76 |
| **`combined` 多解优先，必要时绕行并精调** | **399** | **400** | **0** | **0.281** | **8.05** | **1.61** | **22.64** |

成功统一要求最终误差 ≤1 mm 且无碰撞。末端误差、指令数和运动时间只对各自成功回合取平均，计算时间对全部回合取平均，包含求解、策略决策、预检及仿真执行，不含场景重置、独立验证和渲染。本机使用 5 个 CPU 工作进程。无可用规划时不会执行被拒绝的指令。原 Phase 10 在 40 mm 标准下通过 796/800，表中仅按更严阈值复核原停止位置。

组合方案直接解决 718 个场景，绕行后再解决 81 个。全部 800 个场景的平均误差为 0.317 mm。唯一失败场景 `11000342` 在 12 条指令后距目标 29.74 mm，两轮 IK 均未找到有效终点。有限尝试失败无法判定目标不可达。全部结论限于理想关节位置控制和采样接触检测，未评估实机回差、噪声和姿态精度。

[汇总及训练数据](examples/phase11/summary.json) · [首批统计](examples/phase11/metrics.json) · [留出统计和配对区间](examples/phase11/holdout.json) · [示例场景](examples/phase11/scene.json)

<details>
<summary>复现训练、配对评估和学习曲线</summary>

训练和评估使用新的输出目录。以下命令在 CPU 上复现实验。评估命令默认使用随项目提供的三份权重，此处显式指定刚训练的文件。

```powershell
$root = "runs/repro11"
$train = @("--envs","8","--rollout","128","--updates","120","--epochs","4","--lr","0.001","--seed","111234","--device","cpu")
uv run --locked python -m arm7.train_ppo --ik @train --output "$root/guided"
uv run --locked python -m arm7.train_ppo --ik-blind @train --output "$root/blind"
uv run --locked python -m arm7.train_ppo --ik-control @train --output "$root/control"

$models = @("--policy","$root/guided/policy.pt","--blind","$root/blind/policy.pt","--control","$root/control/policy.pt")
uv run --locked python -m arm7.eval_ik @models --seed 11000000 --output "$root/retest"
uv run --locked python -m arm7.eval_ik @models --seed 12000000 --output "$root/holdout"
uv run --locked python -m arm7.ik_report $root --output "$root/report"
```

[评估脚本](arm7/eval_ik.py) 将场景和各模式的指令写入 `episodes.jsonl`，并输出 `metrics.json`。[汇总脚本](arm7/ik_report.py) 合并两个互不重叠的场景集。本次工作区原始记录在 `runs/ppo/phase11/`。

</details>

<a id="training"></a>

## 训练、监控与测试

从 Phase 3 开始，展开各阶段的实验细节即可查看训练或评估命令。示例中指向 `examples/` 的命令评估随项目提供的模型。评估自己的训练结果时，将 `--policy` 或相应的模型参数换成新权重路径。`--init` 指定迁移训练的起始权重。

[PPO 训练脚本](arm7/train_ppo.py) 默认在 `runs/ppo/` 下新建带时间戳的目录。手动指定 `--output` 时请用新目录。训练默认每 25 轮和最后一轮写入 `policy.pt`，仅保存推理权重及相关信息，不含优化器状态。可将 `--device cuda` 改为 `--device cpu`。

### 查看训练曲线

在另一终端运行以下命令，打开 [本机 TensorBoard](http://127.0.0.1:6006/)。也可以直接选择 VS Code 的 `Monitor | TensorBoard`。

```powershell
uv run --locked tensorboard --logdir runs/ppo --host 127.0.0.1 --port 6006
```

TensorBoard 横轴为所有环境累计的动作数。先看 `episode/success`、`episode/collision` 和 `episode/timeout`，再看 `episode/distance_m`、`episode/steps`、`episode/rotation_deg` 和 `episode/time_s`。其中时间是机械臂仿真时间，`run/fps` 是采样和优化合计的每秒动作数。训练期间关闭碰撞预检，每轮曲线只统计当轮结束的回合。

**解读曲线突变时先核对难度。** Phase 6 到 Phase 9 在训练过程中切换场景。新难度从各环境下一回合开始生效，切换附近可能同时统计不同难度的回合。对照 `run/curriculum`、`episode/level` 和 `episode/obstacles`，再用固定场景评估同一份权重。可参考 [Phase 7 课程与结果曲线](examples/phase7/curriculum.svg)。

### 到哪里找结果

| 生成方式 | 文件 | 内容 |
| --- | --- | --- |
| `arm7.train_ppo` | `config.json`、`policy.pt` | 训练配置、设备、网络参数量和模型权重 |
| `arm7.train_ppo` | `history.jsonl`、`tb/`、`training.svg` | 每轮指标、TensorBoard 日志和最近 10 轮按完成回合数加权的曲线 |
| [单球对比](arm7/compare.py) | `comparison.json`、`episodes.csv` | 各策略的成功、碰撞、超时、运动开销和逐场景指令 |
| [多障碍物评估](arm7/eval_multi.py) | `metrics.json`、`episodes.jsonl` | 按难度、策略和辅助模式分组的指标及逐回合记录 |
| [规划评估](arm7/plan_eval.py) | `metrics.json`、`episodes.jsonl` | 搜索模式对比、决策耗时和逐回合轨迹 |

### 运行自动化测试

```powershell
uv run --locked python -m pytest -q
```
