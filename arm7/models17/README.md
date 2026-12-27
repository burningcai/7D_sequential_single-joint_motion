# Phase 17 模型来源

下列文件来自 [Google DeepMind MuJoCo Menagerie 固定版本](https://github.com/google-deepmind/mujoco_menagerie/tree/0b8773ab17a2472e819ac366cd9f73d4df352435)，按原目录保留各自的许可证。仅收录实验所需的 XML 和碰撞资源。源文件保留上游内容，适配由 [robots17.py](../robots17.py) 和 [native17.py](../native17.py) 在内存中进行。

| 上游目录 | 本地文件 | 许可 |
| --- | --- | --- |
| [franka_emika_panda](https://github.com/google-deepmind/mujoco_menagerie/tree/0b8773ab17a2472e819ac366cd9f73d4df352435/franka_emika_panda) | panda_nohand.xml、assets 下 7 个 STL 与 3 个 OBJ 碰撞网格 | [LICENSE](franka_emika_panda/LICENSE) |
| [kuka_iiwa_14](https://github.com/google-deepmind/mujoco_menagerie/tree/0b8773ab17a2472e819ac366cd9f73d4df352435/kuka_iiwa_14) | iiwa14.xml | [LICENSE](kuka_iiwa_14/LICENSE) |
| [universal_robots_ur5e](https://github.com/google-deepmind/mujoco_menagerie/tree/0b8773ab17a2472e819ac366cd9f73d4df352435/universal_robots_ur5e) | ur5e.xml | [LICENSE](universal_robots_ur5e/LICENSE) |

没有下载显示用网格，直接打开上游 XML 会缺少外观资源。请在项目根目录用 `uv run --locked python -m arm7.phase17 --seed 21350011 --view` 回放胶囊模型。原始碰撞复检去掉视觉几何，保留碰撞几何、排除对和末端安装点。各机型的模型转换、范围限制和离散复核口径见[实验说明](../../docs/phase17.md)。
