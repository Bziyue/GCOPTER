# SweepCorridor：H3 三次 Hermite 走廊

`SweepCorridor` 是仅依赖 Eigen 3.3+ 的 C++17 头文件库。`Generator` 根据无碰撞的种子折线、障碍索引和世界边界生成分段三次的椭圆扫掠走廊，不需要先生成多面体。输出是几何域，不是带时间和动力学约束的轨迹。

## 构建与安装

从仓库根目录执行：

```sh
cmake -S SweepCorridor -B build/sweep -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_TESTING=ON -DCMAKE_INSTALL_PREFIX="$PWD/install/sweep"
cmake --build build/sweep -j3
ctest --test-dir build/sweep --output-on-failure
cmake --install build/sweep
```

测试包括 H3 求解、体积与自适应膨胀、跨翻译单元链接、查询导数、示例和独立安装包消费。外部项目配置时将安装前缀加入 `CMAKE_PREFIX_PATH`，再链接导出的目标：

```cmake
find_package(SweepCorridor REQUIRED)
target_link_libraries(my_target PRIVATE SweepCorridor::SweepCorridor)
```

## 生成与查询

完整可运行示例见 [examples/basic.cpp](examples/basic.cpp)。长度单位为米，时间预算单位为毫秒。障碍索引可复用，障碍和种子必须位于同一坐标系。

```cpp
#include <SweepCorridor/InverseQuery.hpp>

namespace sc = SweepCorridor;
const auto map = sc::ObstacleIndex::fromOccupiedVoxels({{0, 2, 0}}, 0.25);
const sc::Bounds bounds{{-10, -10, -10}, {10, 10, 10}};
const std::vector<sc::Vec3> seed{{-3, 0, 0}, {0, 0.5, 0}, {3, 1, 0}};
sc::Options options;
options.profile = true;
const auto result = sc::Generator(options).generate(seed, map, bounds);
if (result && sc::certify(result.corridor, result.support_planes).safe()) {
    sc::Query query(result.corridor);
    const auto point = query.section(0.5).point({0.2, 0.3});
    const auto constraint = query.evaluate(0.5, point);
    sc::InverseQuery inverse(result.corridor);
    const auto location = inverse(point, 0.5);
}
```

- `ObstacleIndex::fromOccupiedVoxels(centers, resolution)` 表示轴对齐的实心立方体。`obstacles()` 暴露的是用于粗筛的外接球；精确距离和支撑范围分别用 `pointDistance` 和 `supportExtent` 查询。
- `ObstacleIndex::fromPoints(points)` 表示零半径采样点，不自动填充体素。`ObstacleIndex(std::vector<Sphere>)` 支持逐球给定中心和半径。不要预先重复加入 `robot_radius` 和 `safety_margin`。
- `Options` 控制节点间距、半径、中心偏移、局部范围、证书裕量与时间预算。失败时先检查 `statusName(result.status)` 和 `result.message`，不要查询空走廊。
- `result.metrics` 提供总耗时、控制节点与约束数、迭代与细化次数，以及 `jet_updates`、`joint_steps`、`end_steps`、`refreshed_spans`、`shared_obstacle_spans`、`area_selected_spans`、`coarse_start_used`、`intermediate_radius_used` 和 `core_smoothed`。`profile` 开启求解器分阶段计时。

`Corridor` 保存归一化节点及每段四个 Bézier 控制圆盘。截面为 `center(u) + shape(u) * v`，其中 `0 ≤ u ≤ 1`、`‖v‖ ≤ 1`。相邻段共享节点值和一阶导数，保证 C¹；二阶导数可跳变，内部节点取右段，末端取左段。起终点是包含约束，不要求与端面中心重合。

`Corridor::section` 和 `evaluate` 可直接查询。重复查询可用 `Query` 的预计算系数或 `first`、`evaluateFirst`。`evaluate` 的梯度和 Hessian 按 `[u, x, y, z]` 排列。判断点是否属于指定截面，须同时检查径向值 `value ≤ 0` 和平面残差 `plane_residual` 接近零。`InverseQuery(point, hint)` 按进度提示选取局部根，要检查 `valid` 和端面残差；它不求全局最近点。每个线程应单独持有查询缓存。

`certify` 对导出几何和给定支撑平面复核连续支撑约束与全截面 Jacobian。它不重建原始障碍覆盖，也不证明全局无自交。生成器内部还会按种子长度检查行进裕量。

## 基准与冻结回归

离线目标另需 OpenSSL Crypto、Boost Sobol 头文件和仓库内的 `gcopter/tools/corridor_volume.hpp`。这些依赖不进入安装包。启用基准后，从仓库根目录运行：

```sh
cmake -S SweepCorridor -B build/sweep -DSWEEP_BUILD_BENCHMARKS=ON
cmake --build build/sweep -j3 --target h3_benchmark h3_measure
python3 SweepCorridor/benchmarks/run_regression.py --benchmark build/sweep/h3_benchmark
```

脚本只读 `docs/validation/h3_volume/inputs.json` 和同名 `.tar.gz`，核验输入摘要后解包到 `.scratch/h3_regression/inputs/`。逐例结果写入 `results.jsonl` 和 `case_NN/`。每例核对 `docs/validation/h3_core/paired.csv` 的 `after_status`，并对成功样本重算 `corridor.csv` 的 SHA256，与 `after_sha256` 逐字节对照。预期 71 例中仅 65 为 `INITIALIZATION_FAILED`，其余 70 例均须通过独立原始体素八角点审计及摘要核验，否则脚本返回非零。

单例格式（种子和地图均为每行三个空格分隔的 XYZ 坐标）：

```text
h3_benchmark seed.xyz map.xyz output xmin ymin zmin xmax ymax zmax [--mode voxels|points|spheres] [--resolution 0.25]
h3_measure baseline.csv candidate.csv seed.xyz samples
```

`voxels` 为默认实体体素模式；`points` 使用采样点；`spheres` 使用同一体素边长对应的外接球。单例标准输出为一行 JSON，含状态和生成耗时。成功时还给出 C¹ 误差、Jacobian 相对下界、核心与总扫掠体积、独立审计结果和完整几何摘要。`corridor.csv` 为完整走廊，`core.csv` 为两锚点间的几何。扫掠积分可能重复计算重叠区域；`h3_measure` 用配对采样估计几何并集体积差，并单列未决数。

## ROS 2 演示

在已构建并加载 `gcopter`、`mockamap` 和 SweepCorridor 的工作区运行 `gcopter/tools/run_direct_demo.sh scene:=perlin` 或 `scene:=maze`。在 RViz2 中用 **2D Goal Pose** 依次选起点、终点，面板可分别开关 H3 和 FIRI 图层。H3 固定使用 `solid_voxels`；FIRI 使用同一地图中心与种子，按体素外接球侵蚀。`python3 gcopter/tests/h3_demo_smoke.py` 可无界面检查两种场景和重置。

在 `gcopter` 配置时指定 `-DGCOPTER_BUILD_CORRIDOR_BENCHMARK=ON` 还可构建 `h3_firi_overlap`，对导出的走廊做同输入 FIRI 重叠测量。
