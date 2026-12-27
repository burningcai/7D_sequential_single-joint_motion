# Phase 18.15 · 注释书目

[综述与比较](phase1815.md) · [BibTeX](phase1815.bib)

按问题分组，条目中的年份采用所引版本。方括号是检索和引用键，个别键与卷期年份不同。每条末尾标明实际核对范围。

## 顺序驱动和冗余机械臂

**[Nob90]** Noborio, H., Watanabe, M., & Fujii, T. (1990). [A feasible algorithm for planning a continuous sequence of collision-free motions of a manipulator](https://doi.org/10.9746/SICETR1965.26.1435). *Transactions of the Society of Instrument and Control Engineers, 26*(12), 1435–1442.

[日文原文](https://www.jstage.jst.go.jp/article/sicetr1965/26/12/26_12_1435/_pdf) §2.1、图 3 及附录。平面臂沿单轴无碰撞角范围构图，直接挑战“首次自由排序和求可行角”的说法。

**[Maz98]** Mazer, E., Ahuactzin, J. M., & Bessière, P. (1998). [The Ariadne’s clew algorithm](https://doi.org/10.1613/jair.468). *Journal of Artificial Intelligence Research, 9*, 295–316.

正文 §3.1、§4.2。六轴示例用两轮既定轴顺序、量化转角和碰撞反弹。可重复动作，未给出任意顺序的连续最少指令下界。

**[Ahu99]** Ahuactzin, J. M., & Gupta, K. (1999). [The kinematic roadmap: A motion planning based global approach for inverse kinematics of redundant robots](https://doi.org/10.1109/70.781970). *IEEE Transactions on Robotics and Automation, 15*(4), 653–669.

摘要。把冗余 IK 与起点所在的可达分量联系起来。足以说明联合考虑 IK 和可达性已有先例。

**[Coh10]** Cohen, B. J., Chitta, S., & Likhachev, M. (2010). [Search-based planning for manipulation with motion primitives](https://doi.org/10.1109/ROBOT.2010.5509685). In *2010 IEEE International Conference on Robotics and Automation* (pp. 2902–2908).

作者版动作原语部分。包括 14 个单轴与 8 个复合原语。去掉复合动作后的格点搜索可用作改编基线。

**[Har18]** Harton, D., Laliberté, T., & Gosselin, C. (2019). [Modelling, trajectory optimisation and prototyping of sequentially actuated manipulators](https://doi.org/10.1017/S0263574718001017). *Robotica, 37*(2), 281–299.

出版商摘要。顺序驱动、转角与样机均有先例，驱动组合与本项目的独立单关节约束有差别。2018 年在线，按卷期标年。

**[Man19b]** Mann, M. P., Damti, L., & Zarrouk, D. (2019). [Minimally actuated hyper-redundant robots: Motion planning methods based on fractals and self-organizing systems](https://doi.org/10.1177/1729881419831586). *International Journal of Advanced Robotic Systems, 16*(2).

正文 Kinematic constraints、Path segment algorithm、图 4、Self-organizing systems path improvement、表 1。固定构型下最直接的减少路径段数对照，含后处理。

**[Gal22]** Gal, Y., & Zarrouk, D. (2022). [Task-based motion planning using optimal redundancy for a minimally actuated robotic arm](https://doi.org/10.3390/app12199526). *Applied Sciences, 12*(19), Article 9526.

正文 §4.1–4.2、§5.1。采样估计工作空间，选择关节子集，再做代价搜索和顺序转换。关节数与指令数需要分开比较。

**[Coh24]** Cohen, A., Sintov, A., & Zarrouk, D. (2024). [Motion planning for minimally actuated serial robots](https://doi.org/10.1109/LRA.2024.3448198). *IEEE Robotics and Automation Letters, 9*(10), 8587–8594.

[作者版](https://arxiv.org/pdf/2408.06143) §II-C、式 7–8、算法 1。带移动驱动器的平面臂，有位姿目标容差、障碍和中间构型，优化硬件动作耗时。

## 折叠顺序、正交路径和最少段数

**[Ark02]** Arkin, E. M., Fekete, S. P., & Mitchell, J. S. B. (2003). [An algorithmic study of manufacturing paperclips and other folded structures](https://doi.org/10.1016/S0925-7721(02)00133-5). *Computational Geometry, 25*, 117–138.

正文定理 1。平面折线各关节一次完全拉直的排序问题有弱 NP 完全性结果。不可直接移植到固定七轴位置任务。采用期刊年份。

**[Ber92]** de Berg, M., van Kreveld, M., Nilsson, B. J., & Overmars, M. H. (1992). [Shortest path queries in rectilinear worlds](https://doi.org/10.1142/S0218195992000172). *International Journal of Computational Geometry & Applications, 2*, 287–309.

[技术报告](https://pure.tue.nl/ws/files/4247739/373143.pdf)。高维轴平行盒障碍下讨论曼哈顿距离和转弯代价。高维本身不足以区分本工作。

**[Wag09]** Wagner, D. P., Drysdale, R. L. S., & Stein, C. (2009). [An $O(n^{5/2} \log n)$ algorithm for the rectilinear minimum link-distance problem in three dimensions](https://doi.org/10.1016/j.comgeo.2008.04.006). *Computational Geometry, 42*(5), 376–387.

摘要。三维正交域中的精确最少段问题。空间维数和障碍表示都要与机械臂模型区分。

**[Wang2017]** Wang, H. (2017). [Bicriteria rectilinear shortest paths among rectilinear obstacles in the plane](https://doi.org/10.4230/LIPIcs.SoCG.2017.60). In *33rd International Symposium on Computational Geometry (SoCG 2017), 77* (pp. 60:1–60:16).

论文定义与摘要。区分先最少段再最短、先最短再最少段及综合代价。前一种直接对应固定终点的字典序目标。

**[Sys20]** Sysikaski, M. (2019). [Rectilinear minimum link paths in two and higher dimensions](https://ethesis-old.helsinki.fi/repository/handle/123456789/13/browse?type=author&value=Sysikaski%2C+Mikko). [Thesis]. *University of Helsinki*.

校库学位论文摘要，按校库标年，检索索引为 2020。通过扩展可达区域构造最短路图，假设障碍也沿坐标轴。

## 构型空间、不可行性和逆运动学

**[Loz86]** Lozano-Pérez, T. (1987). [A simple motion-planning algorithm for general robot manipulators](https://doi.org/10.1109/JRA.1987.1087095). *IEEE Journal of Robotics and Automation, 3*(3), 224–238.

正文 §II。构型空间切片与投影提供几何先例，不能把关节空间降维本身作为贡献。按期刊年份。

**[Mat08]** Matsumoto, M. (2008). [107 Optimul motion planning of robot arms for collision-free path using interval analysis](https://doi.org/10.1299/JSMEOPTIS.2008.8.31). In *The Proceedings of OPTIS, 2008.8* (pp. 31–36).

正文 §2–3。区间铺砌、盒邻接搜索与样条计时。越过的盒边数不等于关节指令数。题名保留原拼写。

**[Li20]** Li, S. H., & Dantam, N. T. (2020). [Towards general infeasibility proofs in motion planning](https://doi.org/10.1109/IROS45743.2020.9340804). In *2020 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)* (pp. 6704–6710).

摘要。用分离结构讨论不连通。排除三条指令以内的解仍允许更长路径存在。

**[Yan21]** Yang, Y., Zhang, Z., Wu, Y., & Pan, J. (2021). [An interval branch-and-bound-based inverse kinemetics algorithm towards global optimal redundancy resolution](https://arxiv.org/abs/2104.12183). [Preprint]. *arXiv*.

预印本摘要。用区间分支定界做冗余 IK，提示需明确优化的是终点还是整条指令序列。题名保留原拼写。

**[Trutman2022]** Trutman, P., Safey El Din, M., Henrion, D., & Pajdla, T. (2022). [Globally optimal solution to inverse kinematics of 7DOF serial manipulator](https://doi.org/10.1109/LRA.2022.3163444). *IEEE Robotics and Automation Letters, 7*(3), 6012–6019.

[作者版摘要](https://arxiv.org/abs/2007.12550)。七轴 IK 全局优化的先例。给定终点代价的最优解不直接给出顺序避障的最少条数。

**[Ami22]** Amice, A., Dai, H., Werner, P., Zhang, A., & Tedrake, R. (2022). [Finding and optimizing certified, collision-free regions in configuration space for robot manipulators](https://arxiv.org/abs/2205.03690). [Preprint]. *arXiv*.

按预印本版本引用，正文 §4.3、算法 1。证明某区域无碰撞与排除所有更短路径是不同的量化问题。

**[Ge26]** Ge, H., Wang, M., Han, L., Shi, L., Zhou, G., & Huang, R. (2026). [How far is an IK solution from the closest reachable pose? Certified optimality gaps in inverse kinematics](https://arxiv.org/abs/2612.08832). [Preprint]. *arXiv*.

[预印本](https://arxiv.org/pdf/2612.08832) §III-B 引理 1、式 2 及 §III-C。雅可比投影与二阶余项最接近本项目的位置界，另有向外舍入和可独立检查的搜索树。
