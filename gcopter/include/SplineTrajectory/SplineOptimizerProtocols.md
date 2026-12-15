# SplineOptimizer 接入协议

以下接口对应 SplineTrajectory `92b3a56`。源文件、许可和哈希见[来源记录](../../../third_party/SplineTrajectory/SOURCE.md)。每个并发求解任务独占优化器和可变工作区。

## 物理输入与接受点

`SplineInput<3>` 持有 N 个正有限秒数、N+1 行三维航点、边界导数和时间原点 `start_time`。航点包括首尾。端点速度、加速度和加加速度分别为 `boundary.start.v/a/j` 和 `boundary.end.v/a/j`，默认全零。三、五、七次样条分别使用至速度、加速度、加加速度的边界约束。

```cpp
#include <SplineTrajectory/SplineOptimizer.hpp>

using Spline = SplineTrajectory::QuinticSplineND<3>;
SplineTrajectory::SplineInput<3> input;
input.durations = {1.2, 1.4};
input.waypoints.resize(3, 3);
input.waypoints << 0,0,1, 1,0.3,1, 2,0,1;
input.boundary.start.v = {0.5, 0, 0};
SplineTrajectory::OptimizerOptions options;
options.energy_weight = 1.0;
options.duration_weight = 20.0;
options.integration_steps = 16;
SplineTrajectory::NoObjective objective;
SplineTrajectory::SplineOptimizer<Spline> optimizer;
if (!optimizer.prepare(input, options, objective)) {
    return 1;
}
auto x = optimizer.initialGuess();
Eigen::VectorXd gradient(optimizer.decisionDimension());
const auto evaluation = optimizer.evaluate(x, gradient, objective);
if (!evaluation) {
    return 2;
}
// 求解器更新 x，最终用接受向量恢复工作区。
if (!optimizer.update(x)) {
    return 3;
}
auto output = optimizer.copyPolynomial();
```

- `prepare(input, objective)` 使用默认选项。准备阶段复制物理输入，按目标类型分配缓冲，不保存目标引用。求值时传同一目标，`x` 和梯度不得别名。`NoObjective` 只使用内置代价。非负的 `energy_weight` 和 `duration_weight` 默认都为 0，分别乘最小导数能量和总时长。
- `options.mask` 空数组默认选择全部段时长和内部航点。可用 `OptimizationMask::none(N)` 或 `interiorWaypoints(N)` 再显式选择坐标。端点导数用 `mask.start.v` 等布尔位，默认固定。使用样条实际支持的阶次。
- `evaluate` 返回带 `cost` 和 `status` 的 `EvaluationResult`。失败时返回正无穷并清零梯度，让 L-BFGS 回溯。`update(x)` 返回 `Status`，只构造候选。`polynomial()`、`parameters()` 和采样记录均借用工作区，后续修改会使视图失效。主节点仅在优化和同步均成功后发布独立快照。
- 直接使用样条时，默认构造后检查 `spline.update(input)` 返回的 `Status`。`spline.energy()` 返回标量，`energyDurationGradient(g)` 写入能量对各段时长的总导数。优化器的 `energy()` 返回 `StatusOr<double>`，检查成功后取 `.value()`，得到未加权能量。
- `PPolyND::create` 要求合法断点和每段按局部秒升幂排列的系数。时间在绝对时间轴上，内结点取右段，区间外会外推。可用 `output.evaluateDerivatives<3>(t)` 一次读取位置至加加速度。重复查询可用 `auto sampler = output.makeSampler<3>();`，独占采样器且保持源对象不变。

## 数值范围与发布前复核

新版求解后省去了逐系数有限性扫描。`update()` 成功和 `isValid()` 只说明对象已按接口约定构造。调用方应提供有限的物理输入，保证各段时长及其正逆幂、局部幂基系数、Horner 中间量以及能量和梯度在计算范围内。极短段、相邻时长悬殊或坐标过大会放大舍入误差。

建议用 `start_time = 0.0` 的相对秒轴求解，把 ROS 或墙钟时间戳保存在轨迹外部。查询时先换算成相对时间。将很短的段时长直接累加到绝对时间戳上，可能使实际段长偏移或相邻断点重合。

关键轨迹在同步接受点后、发布前做以下复核。

1. 逐段计算 `breakpoints()[i+1] - breakpoints()[i]`，检查实际断点差为正且有限，并按业务容差与该段物理时长比较。
2. 检查 `polynomial().coefficients().allFinite()`，并在实际断点差上验证所需的求值和导数范围。
3. 用每段的 `evaluateLocal(0)` 与 `evaluateLocal(实际段长)` 对照相邻航点，检查两端位置残差和首末受约束的速度、加速度、加加速度残差。内部结点应分别检查左右两段，避免全局求值只看到右段。任一检查失败均应撤销输出并重新选择时标或分段。

## 代价与梯度视图

目标按需提供下列可调用成员，返回 `double` 或 `EvaluationResult`。所有偏导写入预分配视图，按加法累积。这里的 `Optimizer` 表示具体优化器类型。

| 成员 | 借用输入 | 梯度输出 |
|---|---|---|
| `integral` | `const IntegralPointInfo&`, `const IntegralState<3>&` | `IntegralGradient<3>&` |
| `sample` | `const Optimizer::SampleBuffer&` | `SampleGradientView<Spline>&` |
| `coefficient` | `const ParameterView<Spline>&` | `CoefficientGradientView<Spline>&` |
| `parameter` | `const ParameterView<Spline>&` | `ParameterGradientView<Spline>&` |
| `decision` | `const DecisionView&` | `Eigen::Ref<Eigen::VectorXd>` |

1. `integral` 返回未加权密度。积分点含段号、步号、局部比例和轨迹时间。`p/v/a/j/s` 对应 0 至 4 阶导数，`kDerivativeOrder` 默认为 4，平坦性惩罚取 3。只写状态偏导和显式 `trajectory_time` 偏导。优化器处理梯形权重、积分测度和状态随时间变化的链式法则。并行执行时回调必须线程安全。
2. `sample` 整批返回代价，自行处理权重。每段有 `integration_steps + 1` 条记录，共享结点出现两次。按原行号写 `positions` 和 `trajectory_times`。声明此阶段会启用采样。仅作诊断可设 `record_samples = true`，成功求值后调用 `recordedSamples()`。
3. `ParameterView` 提供 `polynomial`、`durations`、`waypoints`、`boundary` 和 `start_time`。`coefficient` 在样条伴随之前写入 `coefficients`、固定幂基系数时的独立 `durations` 偏导和 `start_time` 偏导。伴随后 `parameter` 累加航点、时长、边界和时间原点偏导，可用 `addWaypoint(index, partial)`。
4. 参数化包含 `time / space / auxiliary`。空间映射提供 `dimension(index)`、`forward(xi, index)`、`inverse(p, index)` 和覆盖输出的 `backward(xi, grad_p, index, output)`。索引包含首尾。最后 `decision` 按 `state.layout.waypoints` 的 `point_index / offset / dof` 定位 `state.variables` 的切片，直接累加决策空间惩罚。

## Bézier 工作区

`ConvexHullWorkspace<3>` 使用实际系数数目和 `{Deriv::Pos, depth}` 等选项。深度为 0 至 16，导数阶数不能超过源次数。可先调用 `validateTopology`。调用 `prepare(segments, coefficients, options)` 或 `prepare(poly, options)` 后检查 `isPrepared()`，每次对相同拓扑调用 `update(poly)` 才能使用控制点。也可调用 `update(poly, options)` 自动准备并检查 `isValid()`。

- `controls()` 按子段连续排布，每个原段有 2^depth 个子段。`pieceInfo(i)` 给出源段、归一化区间、起始时刻和时长。`powerToControlMatrix(degree)` 将归一化升幂系数转换为 Bézier 控制点，形状不可表示时返回空矩阵。
- 在系数回调中，`backwardAdd(partials, gradient)` 累加控制点对源系数和独立时长的偏导。`backwardActiveAdd(partials, indices, gradient)` 要求严格递增且有效的子段号，偏导矩阵仍保留完整形状，未选行不会被读取。GCOPTER 为位置、速度分别复用工作区，顺序复用同一激活列表。每个源段的激活片各自连续时可用稀疏反传。任一源段内激活片不连续时，清空未激活行并执行全量反传，保留大数相消时的逐段求和顺序。全激活时直接使用全量反传，零梯度时跳过反传。代价密度乘时长产生的显式时间偏导仍须单独累加。
- 同时需要位置、速度、加速度时，可用 `BezierKinematicsWorkspace<3>`。源次数至少为 2，先 `prepare(poly, depth)` 并检查 `isPrepared()`，再 `update(poly)`。工作区按原段积分加速度控制点，`positions()`、`velocities()`、`accelerations()` 每片分别有 d+1、d、d−1 行。联合 `backwardAdd(gp, gv, ga, g.coefficients, g.durations)` 包含两次积分的时长依赖，各输入输出不得别名。

`BezierPenaltyCost::prepare` 的末参数为可选字节预算，默认 64 MiB。估算覆盖启用通道的数值缓冲、控制点、偏导、子段记录、变换核和共用激活列表，不含分配器元数据或外部回调。准备失败会撤销原工作区。适配器只可移动，移动后目标保留预分配容量。求值返回 `EvaluationResult`，拓扑或梯度行数不符时直接失败并保持传入偏导不变。

## 梯度检查

`SplineTrajectory::checkGradients(optimizer, x, objective, step, tolerance)` 用中心差分并恢复基点。默认步长 1e−6，状态按绝对误差二范数与默认容差 1e−4 比较。`relative_error` 用解析梯度二范数和 1e−9 的较大值作分母。大权重惩罚的梯度可能很大，比较时应同时记录误差尺度并区分候选失败和 `GradientMismatch`。

本仓库启用 `GCOPTER_GRAD_CHECK=1` 时，原生 SFC 优化器按基点梯度换算绝对容差 `max(1e-4, 1e-6 * ||g||₂)`，检查失败即撤销输出。离线走廊对照实验的 `--check-gradients` 仍要求相对误差小于 1e−4。
