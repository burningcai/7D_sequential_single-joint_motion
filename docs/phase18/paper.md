# Sequential single-joint planning under a command budget

*Development ablations. For the primary comparison against optimized RRT on independent scenes, see the [Phase 18.5 draft](../phase185/paper.md).*

## Experimental setup

We study a position-controlled serial manipulator that executes one absolute joint target at a time. A feasible path must reach the desired Cartesian position within 1 mm using at most 32 commands. For a fixed joint endpoint, we prioritize the command count and break ties by cumulative absolute joint displacement. A direct order moves each active joint once. A single split allows one active joint to stop at an intermediate angle, remain there while other joints move, and then reach its target.

We use the native collision geometries of three MuJoCo Menagerie models, the Franka Panda, KUKA LBR iiwa 14, and UR5e. Each robot contributes 64 position goals and 24 fixed joint targets with no direct order under the interval checker. The position task uses the first collision-free endpoint among up to eight inverse kinematics attempts. We report the two cohorts separately because the fixed-target cohort was selected for order infeasibility.

To isolate insertion timing and angle selection, we disable the initial feasible-path heuristic and vary only the admissible entry states of the same interval propagation algorithm. An entry may occur either before any target command or after any feasible prefix. Candidate angles are either continuous within the joint limits or restricted to the midpoint and offsets of ±15°, ±35°, and ±60° from the start. A denser control uses 5° increments and the midpoint. The full planner initializes propagation with a feasible-path search and local refinement.

All planners use the same swept-motion checker. The time limit includes inverse kinematics and planning. We retain feasible incumbents found before timeout and independently replay merged commands at angular increments no larger than 0.009°. Each reported 200 ms comparison averages three timing repetitions per scene. We bootstrap paired differences over scenes within each robot, using 5,000 resamples. Path comparisons include only scenes verified for both methods in all repetitions.

## Results

**Timing and angle resolution.** In the blocked cohort, admitting arbitrary insertion times increased the verified fraction by 7.41 percentage points for continuous search and by 1.39 points for the coarse grid. At arbitrary insertion times, cold continuous search reduced mean travel by 14.45° on 45 consistently matched scenes relative to the coarse grid. Its verified fraction fell by 18.98 percentage points under the 200 ms cap. Compared with the denser grid, the corresponding conditional travel reduction was 4.32°. These results identify a computational cost of searching the continuous domain.

**Initial solution and refinement.** The initial feasible-path heuristic increased the verified fraction by 21.76 percentage points on blocked scenes. For 47 consistently matched scenes, the mean time to the first solution fell from 71.76 to 34.92 ms. In a separate exploratory run, the heuristic alone solved 61 of 72 blocked instances. Subsequent propagation solved two additional instances and reduced travel on 35 of the 61 incumbent paths. Both additional cases also admitted solutions on a 5° grid with arbitrary insertion times.

**Comparison with single-axis RRT-Connect.** At 200 ms, the full planner solved 63 of 72 blocked scenes and RRT-Connect solved 60. The paired difference was 4.17 percentage points (95% bootstrap interval −1.39 to 9.72). On 59 consistently matched scenes, mean command count decreased from 14.27 to 7.76, and mean joint travel decreased from 377.25° to 245.69°. The mean travel reduction was 131.57° (95% interval 105.64° to 160.27°). Mean planning time over the entire blocked cohort increased from 46.6 to 113.9 ms. In the position cohort, the full planner solved 168 of 192 cases per run, compared with 171–172 for RRT-Connect.

## Interpretation and limitations

The main empirical benefit is reduced execution cost on jointly solved instances. At 50 ms the full planner solved 46 blocked cases compared with 57 for RRT-Connect. At 500 ms both solved 63. These endpoint budgets were run once. The RRT baseline stops at its first feasible path, whereas interval propagation can continue to improve an incumbent. A time-matched optimization baseline and independent evaluation are needed before drawing broader conclusions. The collision model, finite-precision computations, restricted UR5e travel and idealized position controller also limit transfer to physical hardware.

[Figure and detailed development results](findings.md) · [Reproducibility record](EXPERIMENT_LOG.md)
