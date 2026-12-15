# SweepCorridor：H3 三次 Hermite 走廊与平滑并集场

`SweepCorridor` 是仅依赖 Eigen 3.3+ 的 C++17 头文件库。`Generator` 根据无碰撞的种子折线、障碍索引和世界边界生成分段三次的椭圆扫掠走廊，不需要先生成多面体。输出是几何域，不是带时间和动力学约束的轨迹。

需要直接在世界坐标查询内外与梯度时，可独立包含 `SweepCorridor/SmoothUnion.hpp` 使用方案 W。两种接口共用地图、边界和状态类型，彼此不调用对方的生成器。

## 构建与安装

从仓库根目录执行：

```sh
cmake -S SweepCorridor -B build/sweep -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_TESTING=ON -DCMAKE_INSTALL_PREFIX="$PWD/install/sweep"
cmake --build build/sweep -j1
prlimit --as=4294967296 ctest --test-dir build/sweep --output-on-failure
cmake --install build/sweep
```

测试包括 H3 求解、体积与自适应膨胀、跨翻译单元链接、查询导数、示例和独立安装包消费。外部项目配置时将安装前缀加入 `CMAKE_PREFIX_PATH`，再链接导出的目标：

```cmake
find_package(SweepCorridor REQUIRED)
target_link_libraries(my_target PRIVATE SweepCorridor::SweepCorridor)
```

## H3 生成与查询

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
- `Options::isValid()` 检查几何和资源配置，不依赖种子或地图。默认节点间距 0.4 米、最小半径 0.03 米、附加安全距离 0.05 米、局部范围 3 米、切向平滑窗半宽 1.5 米。`max_controls` 限制最终网格节点数（含两端）。失败时先检查 `statusName(result.status)` 和 `result.message`，不要查询空走廊。
- `result.metrics` 提供总耗时、控制节点与约束数、迭代与细化次数，以及 `jet_updates`、`joint_steps`、`end_steps`、`refreshed_spans`、`shared_obstacle_spans`、`area_selected_spans`、`coarse_start_used`、`intermediate_radius_used` 和 `core_smoothed`。`profile` 开启求解器分阶段计时。

`Corridor` 保存归一化节点及每段四个 Bézier 控制圆盘。截面为 `center(u) + shape(u) * v`，其中 `0 ≤ u ≤ 1`、`‖v‖ ≤ 1`。相邻段共享节点值和一阶导数，保证 C¹；二阶导数可跳变，内部节点取右段，末端取左段。起终点是包含约束，不要求与端面中心重合。

`Corridor::section` 和 `evaluate` 可直接查询。重复查询可用 `Query` 的预计算系数或 `first`、`evaluateFirst`。`evaluate` 的梯度和 Hessian 按 `[u, x, y, z]` 排列。判断点是否属于指定截面，须同时检查径向值 `value ≤ 0` 和平面残差 `plane_residual` 接近零。`InverseQuery(point, hint)` 按进度提示选取局部根，要检查 `valid` 和端面残差；它不求全局最近点。每个线程应单独持有查询缓存。

生成器按弧长采样 Hermite 节点，用平滑切向平行移动截面标架，根据实体净空设置初始半径并求自然三次共享导数。反平行折返处先在有限弧长窗内构造非零速绕行初猜，不改原种子、查询域或推进尺度。完整支撑、正则性和严格内点检查通过后才开始膨胀。中间半径回退时，全局、联合与端部的弯曲权重同比放大。

全局膨胀保留六维节点；局部联合步另释放两个截面法向分量和九维共享导数。节点截面为 `M = F S + n τᵀ`，对称矩阵 `S` 保持正定，实际半轴界按 `MᵀM` 复核。自由端面的法向随实际截面转动。压力与面积余量共同选择换面段，更新仍需满足相邻段完整支撑、锚点及连续证书。半轴界针对节点，不是对段内所有截面的独立区间证明。

`certify(corridor, planes)` 对导出几何和给定支撑平面复核连续支撑与全截面逐点 Jacobian 相对裕量。与生成器一致的复核方式是 `certify(corridor, planes, seed_length)`：种子折线弧长为正时，额外要求中心沿截面单位法向的推进速度（每单位归一化参数）大于该弧长的 2%。两种调用均不重建原始障碍覆盖，也不证明全局无自交。

## 平滑并集场（W）

```cpp
#include <SweepCorridor/SmoothUnion.hpp>

namespace sc = SweepCorridor;
const auto map = sc::ObstacleIndex::fromOccupiedVoxels({{0, 2, 0}}, 0.25);
const sc::Bounds world{{-10, -10, -10}, {10, 10, 10}};
const std::vector<sc::Vec3> seed{{-3, 0, 0}, {0, 0.5, 0}, {3, 1, 0}};
const sc::SmoothUnionOptions options;
const auto result = sc::SmoothUnionGenerator(options).generate(seed, map, world);
if (result && sc::auditSmoothUnion(result.corridor, map, world, options)) {
    const auto& corridor = result.corridor;
    const sc::FieldJet jet = corridor.query(seed.front());
    const bool inside = corridor.contains(seed.front());  // 等价于 jet.value <= 0
    const auto& curves = corridor.spine();
}
```

`generate` 接受任意合法分辨率的实心体素、`fromPoints` 点云或 `ObstacleIndex(std::vector<Sphere>)` 球集。默认机体半径、安全距离、证书裕量分别为 0.2、0.05、0.002 米。主段推进上限 `local_progress` 默认 7 米。方向相近的短边可合段，但须逐个验证原顶点都在同一凸内核内，否则缩短重试；长边按原端点等分。`local_range` 是名义视野 `L`，各侧实际扩展 `L + 0.7 clamp(L − 1, 0, 2)` 米以补偿圆角损失，默认由 3 米扩到 4.4 米，再按世界净空裁剪。`L ≤ 1` 时不扩展额外视野。

`explore_rays` 默认 4，设为 0 禁用全部辅助探索。主辅单元共享原始候选，缓存超过 8 MiB 的后续组重新查询。按包计算的距离仅用于推迟选面。等尺寸体素可用中心包围盒沿法向的最小投影角点加体素支撑半宽认证整包。球和点仍逐个检查。`max_cells` 和 `max_faces_per_cell` 默认均为 512，可调大。超时（默认 1000 毫秒）、碰撞或超出容量时检查 `status` 和 `message`，失败走廊为空。`metrics` 记录生成耗时、主辅数量、面数和融合带宽。

悬垂障碍的分离面可能斜切掉同框内的自由空间。常规射线探索后，每组最多补两条保护弦。在原段首、中、尾的横截面交错采样，半径不超过 `min(local_range, 3 m)`，按已有凸体的覆盖缺口和实体净空选取直视可达的目标。将保护弦近端沿视线移到主单元严格内核的边缘附近，再按整条弦重新裁面。近端同时属于两个严格内核，凸性保证整条弦连通。采样只影响选点，障碍证书仍来自同框全部候选。跳过空候选、过薄的局部视野和容量不足的可选探索，原始种子与引导线均保留在主内核内。

`cells()` 先列出沿种子的主单元，再列出从同框视点重新裁面的辅助单元。`bounds()` 返回这些局部框的世界包围盒。`auditSmoothUnion` 独立查询原始地图，逐单元检查世界净空及每个候选实体是否能由**同一个面**完整隔开。`spine()` 每个主单元给出四个三次 Bézier 控制点，按每段局部参数 `[0, 1]` 拼接为 C¹ 引导线；它不参与场求值，也不保证折返处速度非零。

`query(x)` 返回紧支撑 C² 场值（米）与世界梯度，无须进度提示。非正区域严格内接认证凸体的并集，场值不是欧氏有符号距离。外部梯度可能相消：此时用 `witnessCell(x)` 选定并**固定**单元 `i`，沿 `repairField(i, x)` 的负梯度恢复。该凸场为 `H_i = f_i + 2 * blendWidth() / 3 + inset()`，`H_i <= 0` 保证 `contains(x)`。空走廊或非有限点的见证为 `-1`，非法编号传给 `repairField` 会抛出 `std::out_of_range`。

### 圆角封顶与内接证明

记 `d` 为各单位外法向面的有向距离。带宽 `w > 0` 时，在概率单纯形 `p ≥ 0, Σp = 1` 上定义

```text
U_w(d) = max_p [Σ pᵢ dᵢ + (2w/3)(1 − Σ pᵢ^(3/2))]
D_w(d) = −U_w(−d) + 2w/3
fᵢ(x)  = U_face_width(U_cap_width(六个框面距离), 其余障碍面距离)
r      = blendWidth()
Φ(x)   = [D_r(f) + 0.33 (D_r(f) − D_4r(f)) + inset()] / 1.66    (n > 1)
Φ(x)   = f₁(x) + 2r/3 + inset()                                  (n = 1)
```

`U` 是非负加权凸函数的上确界，对各项单调，故嵌套后的 `fᵢ` 仍凸。令 `aᵢ = (max d − dᵢ)/w`，归一化方程 `Σ max(0, u − aᵢ)² = 1` 给出最优权重 `pᵢ = max(0, u − aᵢ)²`。梯度为 `Σ pᵢ ∇dᵢ`，`D` 用取负后的输入求权重。将阈值写回未平移坐标后，方程对阈值的导数严格非零。正部平方在切换处的值和一阶导数都为零，故权重为 C¹，场为 C²。`u ≤ 1`，距极值至少一个带宽的项严格不活跃。

固定单元场值后，`D_t` 是一族斜率非负的仿射函数的下确界，随带宽单调且凹。因此 `0 ≤ D_4r − D_r ≤ 3(D_r − min f)`。回收 0.33 倍的两层差值后仍严格保留至少 1% 的原正则化损失，且校正值不超过 `D_r`。每个 `D` 的梯度都是单元梯度的凸组合。双带宽差分的系数绝对值之和为 1.66，除以该值后 `Φ` 仍为 C² 且 1-Lipschitz，零面不变。多单元场值和梯度的尺度随之改变，完整支撑半径为 `4r`。梯度在部分位置仍可能为零。

取单纯形顶点可知 `U_w ≥ max d`，且 `min f ≤ D_r(f) ≤ min f + 2r/3`。因 `inset() > 0`，`Φ ≤ 0` 必严格落入至少一个通过原始实体审计的凸体。六框面满足 `Σ pᵢ^(3/2) ≥ 1/√6`，最坏封顶损失小于 `0.4 cap_width`。仅两框面等距活动时，实际内移为 `(2/3)(1 − 1/√2) cap_width`。原种子与引导线控制点的框面额外预留上述最坏损失，凸性保证整段及 Bézier 曲线在内。单元间窄带宽按横截面弦长从 0.09–0.11 米起选，密面场景上限为 0.055 米，窄通道按保护段余量进一步收紧。

查询使用只读的主段包围盒树，同框共享封顶微分。每组只在下界仍可能进入宽带时扫描。常见单元按四面一组计算并复用距离，超过 64 个障碍面时走通用扫描。两个带宽共享一次排序。面和单元的活动集各有 48 项调用栈缓冲，超出时回退到调用内的动态存储，没有跨线程共享的可变缓存。

## 基准与冻结回归

离线目标另需 OpenSSL Crypto、Boost Sobol 头文件和仓库内的 `gcopter/tools/corridor_volume.hpp`。这些依赖不进入安装包。启用基准后，从仓库根目录运行：

```sh
cmake -S SweepCorridor -B build/sweep -DCMAKE_BUILD_TYPE=Release -DSWEEP_BUILD_BENCHMARKS=ON
cmake --build build/sweep -j1 --target h3_benchmark h3_measure
prlimit --as=4294967296 taskset -c 2 python3 SweepCorridor/benchmarks/run_regression.py \
    --benchmark build/sweep/h3_benchmark --baseline docs/validation/h3_opt2/paired.csv --repeat 7
```

脚本只读 `docs/validation/h3_volume/inputs.json` 和同名 `.tar.gz`，核验输入摘要后解包到 `.scratch/h3_regression/inputs/`。逐例结果写入 `results.jsonl` 和 `case_NN/`。默认严格比对 `docs/validation/h3_core/paired.csv` 的状态和几何 SHA256。原生初始化会改变控制圆盘，使用 `--allow-sha-change` 允许新几何和原失败例转为成功，但不允许丢失原有 70 条成功路径。成功例仍须核对导出文件摘要、独立原始体素八角点审计、支撑与推进证书、逐点 Jacobian 相对下界 ≥ 0.15 和归一化 C¹ 误差 < 1e-12。

`--repeat` 大于一时每例先预热一次，再取多次在线生成耗时的中位数，不计建图、审计和导出。`change_pct` 是共同成功例相对 `after_ms`、`core_swept_volume` 和 `swept_volume` 的逐例百分比变化；汇总取这些百分比的中位数，不是两个总体中位数之比。

单例格式（种子和地图均为每行三个空格分隔的 XYZ 坐标）：

```text
h3_benchmark seed.xyz map.xyz output xmin ymin zmin xmax ymax zmax [--mode voxels|points|spheres] [--resolution 0.25] [--repeat 1]
h3_measure baseline.csv candidate.csv seed.xyz samples
```

`voxels` 为默认实体体素模式；`points` 使用采样点；`spheres` 使用同一体素边长对应的外接球。单例标准输出为一行 JSON，含状态和生成耗时。成功时还给出锚点参数 `anchor_begin`、`anchor_end`、C¹ 误差、Jacobian 相对下界、核心与总扫掠体积、独立审计结果和完整几何摘要。`corridor.csv` 为完整走廊，`core.csv` 为两锚点间的几何。扫掠积分可能重复计算重叠区域；`h3_measure` 用配对采样估计几何并集体积差，并单列未决数。

## ROS 2 演示

在已构建并加载 `gcopter`、`mockamap` 和 SweepCorridor 的工作区运行 `gcopter/tools/run_direct_demo.sh scene:=perlin` 或 `gcopter/tools/run_direct_demo.sh scene:=maze`。用 RViz2 顶部的 **2D Goal Pose** 依次选起点、终点。节点只搜索一次，随后用同一地图、种子折线、世界边界和净空参数依次生成三条走廊，无需切换算法：

- **H3（红色）**：实体体素上的 C¹ 扫掠走廊，可单独查看截面与中心线。
- **W 光滑并集（翠绿）**：在同一实体体素索引上生成，按局部框采样 `Φ(x) = 0`。名义步长随总面数在 0.175–0.25 米间调整，薄框按最小边长的四分之一进一步细化。稠密格点表放不下时改用稀疏索引，交点沿变号边共享；超出格点、交点或面数预算时降采样，累计超时则停止。三角面仅用于显示，碰撞判定用解析场。深绿线来自 `spine()` 的独立三次 Bézier 引导线，并非网格的扫掠轴。
- **FIRI（蓝色）**：使用同一地图的体素中心，按体素外接球侵蚀凸多面体。

左侧面板可独立开关各图层。三列显示生成耗时（毫秒），不包括路径搜索或 W 网格提取；失败项显示 `—`，不影响其他结果。点击**重新选点**或开始下一条路径会清空旧图层和计时。

`/direct_demo/smooth_union_corridor` 发布三角面，`/direct_demo/smooth_union_guide` 发布引导线。`/direct_demo/status` 为 JSON，完成时与 `/direct_demo/metrics` 和请求目录下的 `metrics.json` 一致：`status` 保留 H3 结果，`w_ready` 与 `firi_ready` 独立表示另外两路是否就绪，`w_mesh_ms` 和 `w_triangles` 单列提取耗时和面数。W 引导线同步保存为 `w_guide.xyz`。运行 `prlimit --as=8589934592 python3 gcopter/tests/h3_demo_smoke.py` 可无界面核验两种场景的发布、导出和重置。

在 `gcopter` 配置时指定 `-DGCOPTER_BUILD_CORRIDOR_BENCHMARK=ON` 还可构建 `h3_firi_overlap`，对导出的走廊做同输入 FIRI 重叠测量。
