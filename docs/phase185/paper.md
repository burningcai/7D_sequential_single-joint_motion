# Independent evaluation against an optimized single-axis RRT baseline

*Draft replacement for the primary comparison in the [Phase 18 development draft](../phase18/paper.md). The mechanism ablations in that draft remain development analyses.*

## Protocol

We evaluated three simulated manipulators with their native MuJoCo Menagerie collision geometries. After development, we recorded the data generation and evaluation settings and hashes of the relevant code and models before generating 576 new scenes. Each robot contributed 128 position-reaching tasks and 64 fixed-endpoint tasks screened for infeasibility of direct joint ordering. The second cohort tests a restricted planning problem and is reported separately. The new scenes share the development distribution, with no overlap in scene seeds or layouts.

We gave each method 200 ms per task, including inverse kinematics where applicable. Our stronger baseline first runs single-axis RRT-Connect. It then attempts to replace subpaths by direct joint permutations, reduces intermediate joint excursions while rechecking the affected edges, and restarts the tree search within the remaining budget. It retains the best feasible path in lexicographic order of command count and total angular travel. We recorded the first connection and the final incumbent during the same timed run. Our interval planner permits one additional command relative to the number of active joints. Both planners share a swept-motion checker, task endpoint, and validation protocol. Final paths were checked on every edge and replayed on a separate model at angular increments no larger than 0.009°.

We ran three timing repetitions with shuffled method order. We averaged repeated results within each scene and computed paired percentile intervals using 5,000 bootstrap draws stratified by robot. We used all scenes for success and planning time. Path quality was compared on scenes solved by both methods in all repetitions. Intervals are unadjusted for multiple comparisons.

## Results

The optimized RRT baseline had higher success in both cohorts. On the 384 position-reaching tasks, mean success was 91.58% for optimized RRT and 88.28% for interval planning, a difference of −3.30 percentage points for interval planning (95% interval −5.56 to −1.13). On the 192 screened tasks, the corresponding rates were 93.75% and 85.07% (difference −8.68 points, 95% interval −13.54 to −4.17). The ranking in the screened cohort reversed relative to development.

Optimization substantially reduced the apparent advantage over a first-solution baseline. On 160 consistently matched screened tasks, RRT used 14.71 commands on average at first connection and 8.69 after optimization. Interval planning used 7.70, a paired reduction of 0.99 commands (95% interval 0.54 to 1.54). Command count was unchanged on 127 of these tasks and lower on the remaining 33. Mean travel fell from 270.24° for optimized RRT to 236.98° for interval planning. The mean reduction was 33.27° (95% interval 21.06° to 47.86°), while the median paired reduction was 5.23°. On 335 consistently matched position tasks, the mean reduction was 0.28 commands and 11.02°.

Mean planning time across all screened tasks was 188.93 ms for optimized RRT and 120.61 ms for interval planning. RRT continued improving its incumbent until termination, whereas the restricted interval search could terminate on its cost bound or exhaustion of the permitted path family. The timing difference therefore reflects distinct stopping rules as well as computational cost.

## Scope

The results support lower average execution cost conditional on common success, with reduced task coverage under the same deadline. They do not establish dominance over optimized sampling-based planning. The position controller is idealized, the tested robots and task distributions were also used during development, and the experiment did not measure physical execution time or tracking error.

[Paired figure](../../examples/phase185/results/paired.svg) · [Protocol](protocol.md) · [Analysis](findings.md) · [Reproduction](reproduction.md)
