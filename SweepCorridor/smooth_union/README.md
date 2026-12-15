# SmoothUnion 光滑并集场

依赖 Eigen 3.3+ 与 SplineTrajectory 的 C++20 头文件库。给定种子折线、原始障碍和世界边界，生成带连续安全证书的凸体集合、全局 C² 标量场与解析梯度。可从主单元直接构造经连续认证的三、五或七阶初始样条。坐标、半径和净空均以米为单位。

## 独立构建与安装

构建时默认使用本仓库 `gcopter/include/SplineTrajectory/` 里的 `SplineTrajectory.hpp` 和 `SplineConvexHull.hpp`。单独取出模块时，可通过 `-DSMOOTH_UNION_SPLINE_INCLUDE_DIR=/path/to/include` 指向包含上述 `SplineTrajectory/` 子目录的根目录。安装时自动将两个头文件放入安装前缀的 `include/SmoothUnion/vendor/SplineTrajectory/` 以避免与其他安装冲突，下游只需另备 Eigen。

自动查找会跳过缺失、空白或同名目录形式的头文件。两个头文件应分别提供 `SplineInput` 和 `BezierKinematicsWorkspace`，且均不含旧版基函数数据标记。显式指定不符合条件的目录时配置失败。当前依赖为 SplineTrajectory `92b3a56`，两个头文件均自带完整 MIT 许可。

在本目录运行以下命令。测试包含跨翻译单元链接、数值与实体回归、示例和仅使用安装包的外部项目。

```sh
cmake -S . -B /tmp/smooth-build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build /tmp/smooth-build -j3
prlimit --as=8589934592 -- ctest --test-dir /tmp/smooth-build --output-on-failure
cmake --install /tmp/smooth-build --prefix /tmp/smooth-install
```

将安装前缀加入 `CMAKE_PREFIX_PATH`，使用已导出的接口目标。也可以在源码树内用 `add_subdirectory` 引入本目录并链接同名目标。

```cmake
find_package(SmoothUnion CONFIG REQUIRED)
target_link_libraries(my_target PRIVATE SmoothUnion::SmoothUnion)
```

## 使用方式

完整可运行程序见 [examples/basic.cpp](examples/basic.cpp)。地图构造后可以跨请求只读复用。返回的走廊拥有全部系数，输入地图、种子与生成器可以先行析构。

```cpp
#include <SmoothUnion/SmoothUnion.hpp>

namespace su = SmoothUnion;
const auto map = su::ObstacleMap::fromOccupiedVoxels({{0, 2, 0}}, 0.25);
const su::Bounds world{{-10, -10, -10}, {10, 10, 10}};
const std::vector<su::Vec3> seed{{-3, 0, 0}, {0, 0.5, 0}, {3, 1, 0}};
const su::Options options;
const auto result = su::Generator(options).generate(seed, map, world);
if (result && su::audit(result.corridor, map, world, options)) {
    const auto& corridor = result.corridor;
    const su::FieldJet jet = corridor.query(seed.front());
    const bool inside = corridor.contains(seed.front());  // 等价于 jet.value <= 0
    const auto& start = corridor.cells().front().first;
    const auto& goal = corridor.cells()[corridor.primaryCellCount() - 1].last;
}
```

## 居中骨架与样条初值

只需包含 `<SmoothUnion/SmoothUnion.hpp>`。用 `initializeSpline<3>(corridor)`、`initializeSpline<5>(corridor)` 或 `initializeSpline<7>(corridor)` 直接取得静止边界初值。也可传入物理边界导数和参数，示例中的 `corridor` 为已生成的非空走廊。

```cpp
SplineTrajectory::BoundaryConditions<3> boundary;
boundary.start.v = {0.5, 0, 0};
SmoothUnion::SplineInitOptions init;
init.nominal_speed = 3.0;
init.safety_margin = 0.02;
const auto initial = SmoothUnion::initializeSpline<5>(corridor, boundary, init);
if (!initial) {
    std::cerr << initial.message << '\n';
    return 1;
}
std::cout << initial.spline.duration() << " s, max phi = " << initial.max_phi << " m\n";
if (!initial.feasible) {
    std::cerr << initial.message << '\n';
    return 2;
}
```

`SplineOfOrder<Order>` 映射到 `SplineTrajectory` 的三维插值样条，首末位置精确取自主单元首尾保护点。边界类型统一为 `SplineTrajectory::BoundaryConditions<3>`，各阶只约束对应的导数。时间原点为零，时长以秒计。

| Order | 样条 | 端点约束 | 平滑能量 |
|---|---|---|---|
| 3 | `CubicSplineND<3>` | 速度 | 加速度平方积分 |
| 5 | `QuinticSplineND<3>` | 速度、加速度 | 加加速度平方积分 |
| 7 | `SepticSplineND<3>` | 速度、加速度、加加速度 | 四阶导数平方积分 |

### 从主单元到连续可行初值

1. **自然分段**。`buildCenteredPath(corridor, init.centering, init.segmentOptions())` 与初始化共用同一套几何规则，第三个参数为 `SegmentOptions`，省略时使用默认规格。在合并前按原始主弦方向标记首尾和反向折返点。合并、等分、松弛、拉回与插点都沿用这些固定标记。短于目标下限的近共线邻弦仅在同一凸恢复场严格包含合并弦两端时才合并。按局部场深度与接缝转角直接等分保护弦，再从两侧调整段数。默认目标段长 0.8–4.5 m，目标转角 0.55 rad，相邻段长比目标 2。强制接缝、等分取整和修复插点优先于最短段和相邻比目标。可用 `centering.sample_spacing` 进一步限制松弛前的弦长，默认不额外限制。
2. **稀疏居中**。只移动规整后的内点，首尾和反向折返点固定。默认 12 轮，场深度不足 1 m 时沿切向法平面内的负梯度推动。弹性平滑按邻弦长度乘积与 `smoothing_length²` 的比值衰减，末轮平滑相邻法向噪声。回溯保证 Φ新 ≤ max(Φ旧, −0.02 m)。首轮复用分段阶段的接缝与中点微分，随后缓存已接受的场微分和见证编号。仅当场值、位移和舍入误差给出的 1-Lipschitz 上界仍在饱和区时延后查询，位移接近场值的舍入尺度时强制实查。`clearances` 为最终实测值。每步同时检查两侧整弦，左侧连接本轮已接受的邻点，右侧连接尚未移动的邻点。优先复用弦上可承受的端点扰动余量，再依次检查两端的 1-Lipschitz 内球、同一单元的凸恢复场上界和跨缝局部二分。达到 8 层仍无法证明严格内接时缩步。此项保护针对居中折线，插值样条仍需独立认证。
3. **求解与赋时**。名义速度默认 3 m/s，按转角及起末速度、加速度调整时长。极短静止的五、七阶单段至少使用 5 cm 等效巡航时间。检查时间正逆幂、实际断点插值及受约束导数残差。用解析时间梯度在固定总时长下做至多四轮下降，每次归一化后重查正时长及总秒数，仅接受能量下降且残差合格的解，并复用其能量。试探步发生局部数值失败时折半回溯，耗尽后保留此前验证的解。容量与超时错误仍向调用方返回。
4. **连续认证与恢复**。首次通过双认证时跳过反传。否则仅对未获证原段的 Bézier 位置控制点计算正部损失 `½ max(0, Φ(c) + γ)²`。常规方向采用全局损失的解析梯度。遇到外部鞍点或违反正深度要求的内部驻点时，保留全局损失和权重，用并列取首的单元恢复场梯度作启发式脱困方向。`backwardActiveAdd()` 只反传激活片，再由 `spline.backward()` 得到内部航点与段时长偏导。投影固定首尾和折返点，相邻时长梯度双向平滑。拉回允许改变总时间，各段时长须为正。同一拓扑下，每次拉回试探重新求解和认证，依次优先保留整轨硬覆盖、减少未获证原段数、降低控制点损失。没有改善时保留已接受解。仍未获证才在失败段插入安全中点并平分时长。当前中点与备用的原保护弦中点都必须与实际两端形成安全子弦。

| 独立参数 | 默认值 | 作用 |
|---|---:|---|
| `max_pullback_steps` | 6 | 整次初始化接受的梯度步数上限，设 0 仅允许插点 |
| `pullback_depth` | 2 | 每原段按二分生成 4 片用于位置反传，不改变认证深度 |
| `pullback_step` | 0.4 | 回溯起始相对步长，须在 (0, 1) 内 |
| `max_refinement_rounds` | 4 | 插点重求解的轮数上限，设 0 可只做拉回 |
| `max_segments` | 160 | 含插点的样条段数上限 |

- `CenteredPathOptions` 保留原七项聚合顺序，`smoothing_length` 追加在末尾。`SplineInitOptions` 保留平铺字段，支持 C++20 指定初始化，例如 `SplineInitOptions{.max_segment_length = 1.0}`。
- 拉回工作区按 64 MiB 数据预算预检。每个拓扑只计一份转换核，含固定阶转置伴随、导数因子及叶起点。各源段另计时长、缩放、归一化系数与两级反传输出，各叶片计控制点、偏导、区间记录和激活编号。超限返回 `Capacity`。上游构造、更新和反传前后均检查协作式软时限。子认证失败时保留其原始错误消息。
- `pullback_steps` 统计实际接受的步数，`refinement_rounds` 统计改变拓扑的轮数。`certified_pieces` 与 `max_subdivision_depth` 只描述最终认证树。高速度边界下拉回可能使局部速度和高阶导数增大，使用前仍需检查动态约束。
- `bool(initial)` 表示成功构造有效样条。**执行前检查 `initial.feasible`**，要求硬凸体和场界都通过连续认证。达到轨迹细分轮数或可用段数限制时保留最后一条样条，未通过则返回 `feasible=false`。非法输入、初始分段超限、认证资源超限、时限和数值错误通过 `status` 返回，不发布残缺样条。
- `max_phi_bound` 是全时段的保守上界，未能给出有限界时为正无穷。**`max_phi` 和 `min_clearance = -max_phi` 只作采样诊断**。峰值合并证书实测点、等时网格和驻点估计，仅对未通过连续认证的段再用速度凸包和 1-Lipschitz 界局部加密。采样能发现反例，无法替代连续认证。`median_clearance` 只统计各段等时网格的 −Φ，共用节点计一次，默认每段 10 等分。骨架和校验采样上限分别为 65,536 和 262,144。

### 连续时间凸包认证

优化器改变控制点或时长后需要重新认证。独立入口既接受三维样条，也接受任意编译期容量的 `SplineTrajectory::PPolyND<3, MaxCoefficients>`。每个原段按自己的局部秒幂基处理，左右两段各自包括公共时刻。认证只检查空间走廊，不验证动态约束、段间导数连续性或地图是否已更新。

```cpp
SmoothUnion::SplineHullCertOptions proof;
proof.safety_margin = 0.02;
const auto cert = SmoothUnion::certifySplineHull(corridor, initial.spline.polynomial(), proof);
if (cert) {
    for (const auto& leaf : cert.pieces) {
        std::cout << leaf.source_segment << " [" << leaf.begin << ", " << leaf.end
                  << "] cell " << leaf.witness_cell << " upper " << leaf.max_phi_bound << '\n';
    }
}
```

给 `init.hull` 赋值即可在初始化时使用相同选项。外层和认证的场深度要求取较大者，单位为场值米，与建图时的障碍膨胀量分开。认证仅使用 Bézier 基，支持高次多项式。

- `max_leaves` 是每次认证的累计叶预算，默认 16,384。开始时每个原段预占一叶，每次二分净增一叶。即使随后回滚至父区间，也不退还已消耗的预算。因此最终 `pieces.size()` 可以小于计数值。每原段最大二分深度 D 默认 12，可设 0–40。
- 每段有 n 个系数。控制点工作栈复用 n(D+3) 个三维向量，受 64 MiB 限制。返回的 `pieces` 占 O(`max_leaves`) 空间。面、单元的区间复核和活动集临时缓冲分别为 O(最大单元面数)、O(单元数)。这些缓冲和转换矩阵独立于控制点栈预算。
- `budget_ms` 是协作式软时限。居中默认 50 ms，初始化总计 100 ms，单次认证默认 50 ms，并受外层剩余时间限制。算法在循环和阶段边界读取单调时钟，大查询还会在树遍历、面扫描和活动集处理期间轮询。单次分配、库调用及轮询间隔可使实际返回略晚于预算。

1. 先用原始秒幂基的逐坐标绝对值 Horner 递推检查每个中间值，再按实际断点差归一化。时间正幂或中间量不安全时返回 `NumericalFailure`。用原段起点作浮动原点。n ≤ 64 时使用 `ConvexHullWorkspace<3>::powerToControlMatrix` 的 O(n²) Bézier 矩阵，n > 64 时逐行递推局部二项式比值 C(i,j)/C(n−1,j)，避免平方规模的额外存储。每个叶区间在 AABB 树中筛选完整包住控制点框的候选，先试相邻叶见证。只有**同一单元**的每个半空间都覆盖全部控制点及数值误差球，才授予该叶硬凸体证书。普通面采用四宽分列投影，大坐标用长双精度投影并向正无穷保守舍入。
2. 记单元恢复场为 Hᵢ，单单元时 s = 1，多单元时 s = 1/1.57。由下文的包络界，Φ ≤ s Hᵢ。Hᵢ 凸，单活动面处可为仿射，证明无需严格凸性。所有控制点的 s Hᵢ 上界加误差半径均不大于 −γ 时，整段满足目标深度。先合并控制点的框面与硬面最大值，按 m 项单纯形上的 Σpᵢ^(3/2) ≥ 1/√m 限制面平滑损失。硬面、封顶、偏置与场值各按自身量级向上扩张，余量不足时用对偶目标与一阶支撑线逐点夹住平滑包络。
3. 在硬凸体内但单元场上界偏松的重叠区域，改用控制点框中心 x₀ 和最远控制点半径 R。由凸包和全局 1-Lipschitz 性质，整段 Φ ≤ Φ(x₀) + R + 数值余量。快速查询只作筛选，证明时对窄带取上界、对带负系数的宽带取下界。`used_ball` 标记此路径。
4. 仍无法证明时检查端点和中点，发现违反即停止当前区间的场认证。其余不确定区间在局部 Bézier 控制点上做 de Casteljau 二分。硬覆盖和场深度各自汇总。即使场深度不足，若两子区间合起来有完整硬覆盖，`polytope_certified` 仍可为真。每个原段的叶区间按 `begin/end` 覆盖 [0,1]。
5. 已测到违反或深度耗尽仍无法证明时返回 `VerificationFailed`。`observed_violation` 和 `max_sampled_phi` 分别记录是否测得违反和实测最大值，未采样时后者为负无穷。后续超限、超时或数值失败会保留已观测结果，同时清空叶列表、撤销两类证书并将连续上界重置为正无穷。叶数超限和分配失败返回 `Capacity`，超时返回 `Timeout`。

**数值余量**。Bernstein 权重在 [0,1] 上非负且和为 1。浮点实现仍计入幂归一化、二项式比值、控制点累加、二分和世界坐标投影的误差。固定容量不超过 8 且用满时复用只读转换矩阵，低次多项式按实际次数转换。请使用标准浮点语义。构造 `PPolyND::create()` 时由调用方保证断点有限且严格递增、升幂系数有限且形状匹配。`isValid()` 表示已初始化，认证入口还会复核段数、容量、系数行数、时长及 Horner 中间量。

### 传给 SplineOptimizer

需要优化器时，调用方另行提供仓库的 `gcopter/include` 并包含 `<SplineTrajectory/SplineOptimizer.hpp>`。独立安装包附带样条求解和凸包转换头文件。以下代码接续上面的五阶示例，直接使用样条持有的航点矩阵。

```cpp
using Spline = SmoothUnion::SplineOfOrder<5>;
SplineTrajectory::SplineInput<3> problem;
problem.durations = initial.durations;
problem.waypoints = initial.spline.waypoints();
problem.boundary = initial.spline.boundary();
SplineTrajectory::SplineOptimizer<Spline> optimizer;
SplineTrajectory::OptimizerOptions options;
options.energy_weight = 1.0;
options.duration_weight = 20.0;
SplineTrajectory::NoObjective objective;
if (!optimizer.prepare(problem, options, objective)) {
    return 2;
}
```

`NoObjective` 只启用内置代价。若有走廊或动力学惩罚，请在 `prepare` 时传入实际目标对象。`evaluate` 会改写工作区，优化结束时检查 `optimizer.update(x)` 的状态，再对接受点调用 `certifySplineHull(corridor, optimizer.polynomial(), proof)`。发布前另行检查动力学约束。详见[优化器协议](../../gcopter/include/SplineTrajectory/SplineOptimizerProtocols.md)。

## 地图与生成

`ObstacleMap` 按 Morton 码稳定排序，保留每个实体的原始双精度坐标。先序包围盒树以最多 16 个连续实体为一包。若等尺寸实心体素的中心可以由格号精确重建且每列不超过 64 层，则短距离探测使用逐列位图。非规则中心、稀疏大图、点和球通过树直接查询。`nearestDistance(x, limit)` 返回点到最近闭实体的截断欧氏距离，`segmentFree(a, b, padding)` 检查整条闭段，接触按碰撞处理。体素距离和分离面始终按实心立方体计算。输入非法时建图抛出 `std::invalid_argument`。

`generate` 接受任意合法分辨率的实心体素、`fromPoints` 点云或 `fromSpheres` 球集。默认机体半径、安全距离、证书裕量分别为 0.2、0.05、0.002 米。主段推进上限 `local_progress` 默认 7 米。方向相近的短边可合段，但须逐个验证原顶点都在同一凸内核内，否则缩短重试；长边按原端点等分。`local_range` 是名义视野 `L`，各侧实际扩展 `L + 0.7 clamp(L − 1, 0, 2)` 米以补偿圆角损失，默认由 3 米扩到 4.4 米，再按世界净空裁剪。`L ≤ 1` 时不扩展额外视野。

`explore_rays` 默认 4，设为 0 禁用全部辅助探索。主辅单元共享原始候选，缓存超过 8 MiB 的后续组重新查询。按包计算的距离仅用于推迟选面。等尺寸体素可用中心包围盒沿法向的最小投影角点加体素支撑半宽认证整包。球和点仍逐个检查。`max_cells` 和 `max_faces_per_cell` 默认均为 512，可调大。超时（默认 1000 毫秒）、碰撞或超出容量时检查 `status` 和 `message`，失败走廊为空。`metrics` 记录生成耗时、主辅数量、面数和融合带宽。

悬垂障碍的分离面可能斜切掉同框内的自由空间。常规射线探索后，每组最多补两条保护弦。在原段首、中、尾的横截面交错采样，半径不超过 `min(local_range, 3 m)`，按已有凸体的覆盖缺口和实体净空选取直视可达的目标。将保护弦近端沿视线移到主单元严格内核的边缘附近，再按整条弦重新裁面。近端同时属于两个严格内核，凸性保证整条弦连通。采样只影响选点，障碍证书仍来自同框全部候选。跳过空候选、过薄的局部视野和容量不足的可选探索，原始种子和保护弦仍在主内核内。

## 认证和查询

`cells()` 先列出沿种子的主单元，再列出从同框视点重新裁面的辅助单元。`cell.faceCount()` 包括六个框面，`cell.face(i)` 从共享的只读四面分列系数表或框边界解码。单独复制单元仍可读取其面。`bounds()` 返回这些局部框的世界包围盒。`audit` 独立查询原始地图，逐单元检查世界净空及每个候选实体是否能由**同一个面**完整隔开。前 `primaryCellCount()` 个单元满足 `cells()[i].last == cells()[i + 1].first`（最后一个单元除外）。每条保护弦的两个端点同属该单元的严格凸内核，故整条弦都受保护。走廊无需存储任何样条。

`query(x, hint)` 接受调用方独占的 `int` 见证编号，初始可设为 −1。先算提示单元以收紧树的剪枝阈值，再按原顺序融合并更新见证。见证与 `repairField` 的实际最小值一致，舍入后并列取首个编号。越界提示安全忽略，走廊本身保持只读。

`query(x)` 返回紧支撑 C² 场值（米）与世界梯度，无须进度提示。非正区域严格内接认证凸体的并集，场值不是欧氏有符号距离。外部梯度可能相消：此时用 `witnessCell(x)` 选定并**固定**单元 `i`，沿 `repairField(i, x)` 的负梯度恢复。该凸场为 `H_i = f_i + 2 * blendWidth() / 3 + inset()`，`H_i <= 0` 保证 `contains(x)`。空走廊或非有限点的见证为 `-1`，非法编号传给 `repairField` 会抛出 `std::out_of_range`。

## 圆角封顶与内接证明

记 `d` 为各单位外法向面的有向距离。带宽 `w > 0` 时，在概率单纯形 `p ≥ 0, Σp = 1` 上定义

```text
U_w(d) = max_p [Σ pᵢ dᵢ + (2w/3)(1 − Σ pᵢ^(3/2))]
D_w(d) = −U_w(−d) + 2w/3
fᵢ(x)  = U_face_width(U_cap_width(六个框面距离), 其余障碍面距离)
r      = blendWidth()
Φ(x)   = [D_r(f) + 0.285 (D_r(f) − D_4.5r(f)) + inset()] / 1.57    (n > 1)
Φ(x)   = f₁(x) + 2r/3 + inset()                                  (n = 1)
```

`U` 是非负加权凸函数的上确界，对各项单调，故嵌套后的 `fᵢ` 仍凸。令 `aᵢ = (max d − dᵢ)/w`，归一化方程 `Σ max(0, u − aᵢ)² = 1` 给出最优权重 `pᵢ = max(0, u − aᵢ)²`。梯度为 `Σ pᵢ ∇dᵢ`，`D` 用取负后的输入求权重。将阈值写回未平移坐标后，方程对阈值的导数严格非零。正部平方在切换处的值和一阶导数都为零，故权重为 C¹，场为 C²。`u ≤ 1`，距极值至少一个带宽的项严格不活跃。

固定单元场值后，`D_t` 是一族斜率非负的仿射函数的下确界，随带宽单调且凹。因此 `0 ≤ D_4.5r − D_r ≤ 3.5(D_r − min f)`。回收 0.285 倍的两层差值后仍严格保留至少 0.25% 的原正则化损失，且校正值不超过 `D_r`。每个 `D` 的梯度都是单元梯度的凸组合。双带宽差分的系数绝对值之和为 1.57，除以该值后 `Φ` 仍为 C² 且 1-Lipschitz，零面不变。多单元场值和梯度的尺度随之改变，完整支撑半径为 `4.5r`。梯度在部分位置仍可能为零。

取单纯形顶点可知 `U_w ≥ max d`，且 `min f ≤ D_r(f) ≤ min f + 2r/3`。因 `inset() > 0`，`Φ ≤ 0` 必严格落入至少一个通过原始实体审计的凸体。六框面满足 `Σ pᵢ^(3/2) ≥ 1/√6`，最坏封顶损失小于 `0.4 cap_width`。仅两框面等距活动时，实际内移为 `(2/3)(1 − 1/√2) cap_width`。原种子与保护弦端点的框面额外预留上述最坏损失，凸性保证整段在内。单元间窄带宽按横截面弦长从 0.09–0.11 米起选，密面场景上限为 0.06 米，窄通道按保护段余量进一步收紧。

查询使用只读的主段包围盒树，同框共享封顶微分。每组只在下界仍可能进入宽带时扫描。常见单元按四面一组计算并复用距离，超过 64 个障碍面时走通用扫描。双项活动集直接闭式求解。较多项按间隙升序测试归一化方程，只对最终活动集开方，两层共享一次排序。面和单元的活动集各有 48 项调用栈缓冲，超出时回退到调用内的动态存储，没有跨线程共享的可变缓存。

在精确算术中，正则化损失下界为 `2r/(3√n)`。代码用回收后剩余的 0.25% 下界和固定内缩量决定双精度快路径的坐标阈值。大坐标或窄带宽下改用长双精度保守投影。生成时对分离面截距向安全侧舍入，独立审计会拒绝落在抵消误差带内的证书。请保留标准浮点运算语义，避免开启 `-ffast-math`。

## 样条初始化实测（基线 `0260c16`）

三版均使用 SplineTrajectory `92b3a56`、GCC 15.2 Release、Ryzen 7 9700X 的同一逻辑核和 8 GiB 进程地址空间上限。10 张 PCD（空场、洞穴、森林、两类柱林、办公室、横梁迷宫、楼梯、中庭、山地）逐一核对哈希与体素数。复用短中长路线的种子、体素尺寸、世界框和净空，主辅单元数与归档一致，30 条走廊均通过地图审计。每条路线分别取 3/5/7 阶，静止边界或首末速度沿对应种子弦为 1.5 m/s，要求场深度为零，共 180 组。

### 同核交替三轮

以 A 表示 `0260c16`，B 表示本轮审计修复前的自然分段工作区快照，C 表示修复后版本。三轮按 A/B/C、C/B/A、A/B/C 的顺序在同一逻辑核交替。每轮每条路线生成一次并审计，再生成 9 次取中位。每组初始化预热 5 次，随后初始化和独立认证各测 25 次取中位。对每条路线或每组取三轮中位，再跨路线或跨组统计。生成不含加载、建图、审计及样条求解。初始化含内部认证和诊断，不含独立认证及外部采样。

| 指标 | A · `0260c16` | C · 审计修复后 |
|---|---:|---:|
| 生成中位 / 均值 / P95（ms，30 条） | 1.8540 / 2.6167 / 7.8630 | 1.8348 / 2.6015 / 7.8216 |
| 初始化中位 / 均值 / P95（ms） | 0.317301 / 0.537442 / 1.607044 | 0.129096 / 0.210534 / 0.643496 |
| 独立认证中位 / 均值 / P95（µs） | 4.900 / 8.284 / 28.869 | 4.650 / 7.690 / 25.492 |
| 连续硬覆盖与场深度同时通过 | 180/180 | 180/180 |
| 松弛节点中位 / 平均数 | 77.5 / 93.13 | 17.5 / 23.10 |
| 样条平均 / 最大段数 | 22.41 / 73 | 22.10 / 65 |
| 原段总数 / 认证叶总数 / 最大认证深度 | 4034 / 4036 / 1 | 3978 / 4002 / 2 |
| 每段 200 等分的样本数 / 违反数 | 810834 / 0 | 799578 / 0 |
| 最大采样 Φ / 最大连续上界（m） | −0.119239 / −0.00003675 | −0.090467 / −0.00010548 |
| 场深度中位 / P10（m） | 0.64038 / 0.46767 | 0.67628 / 0.48869 |
| 相对均分参照的能量比中位数 | 0.14829 | 0.13685 |
| 能量低于各自均分参照 | 166/180 | 173/180 |

- 相对 `0260c16`，初始化的中位、均值和 P95 分别降低 59.31%、60.83% 和 59.96%。三版均无插点，两版自然分段在首次求解后全部获证，未启用拉回工作区。
- 审计修复前 B 的初始化中位 / 均值 / P95 为 0.128390 / 0.208283 / 0.618707 ms。修复后 C 的三项变化分别为 +0.55%、+1.08% 和 +4.01%。逐例计算 C/B 耗时比再取中位得到 0.9879。两次自然分段的 180 组非计时指标逐例一致。
- 每段含首尾独立检查 201 个位置，三版均无超过零面或证书上界的样本。深度沿各条样条近似等弧长取 1001 点，先取每组中位与 P10，再分别跨组取中位。总体提升不代表逐点提升。最浅样本都出现在 `random_map_150/long`，新版的场深度减少约 0.029 m。场深度与到原始障碍的物理净空不同。
- 三版均使用基线导出的原三次曲线作等弧长参考，在各自相同阶数、段数、总秒数及边界条件下重新均分时间求解。直接将 C 与 A 的实际能量逐例相除，中位为 0.7082，130 组下降、50 组上升。总时长的 C/A 配对比中位为 1.0149。各阶能量量纲不同，未跨阶对绝对值求平均。

### 侧向初速压力与关闭拉回的对照

无障碍的 4 m × 4 m 直角路径，世界范围各轴 ±20 m，关闭辅助探索。七阶样条初速沿第二条弦方向从 0.09 增至 9 m/s，步长 0.09 m/s，其余端点导数为零。三档 `local_range` 分别配合每段 2 和 10 等分的内部诊断，共 600 组。两档诊断共用同一组几何与速度。每个返回解均另按每段 500 等分检查，获证解还须通过独立连续认证。

| 配置 | 0.2 m | 0.5 m | 1.0 m | 合计可行 | 平均 / 最大段数 | 发生插点 | 误放行 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0260c16` | 154/200 | 200/200 | 200/200 | 554/600 | 12.23 / 20 | 500 | 0 |
| 新版仅关闭拉回 | 132/200 | 154/200 | 188/200 | 474/600 | 10.85 / 19 | 526 | 0 |
| 新版默认参数 | 200/200 | 200/200 | 200/200 | 600/600 | 7.15 / 16 | 122 | 0 |

本次修复前后，压力测试的可行状态、段数、修复次数和峰值记录逐例一致。新版共独立检查 2,150,292 个位置，零误放行。74 组初解直接获证，404 组接受梯度拉回后无需插点，另 122 组结合局部插点恢复。与基线相比平均段数减少 41.51%。关闭拉回会降低这批高侧速输入的可行率。压力测试只检验空间可行性，未限制飞行器速度、加速度或推力。

压力测试另按同核单次逐例计时，修复前后的初始化中位为 0.05166 和 0.05564 ms，均值为 0.08341 和 0.09368 ms。新增的整弦检查在很窄的直角处更常触发复核。0.2 m 档平均增加 29.50 µs，0.5 m 和 1.0 m 档平均各增加不到 1 µs。此组计时未做三轮重复。
