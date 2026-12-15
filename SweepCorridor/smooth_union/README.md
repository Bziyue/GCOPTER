# SmoothUnion 光滑并集场

依赖 Eigen 3.3+ 与 SplineTrajectory 的 C++20 头文件库。给定种子折线、原始障碍和世界边界，生成带连续安全证书的凸体集合、全局 C² 标量场与解析梯度，以及分段三次引导线。坐标、半径和净空均以米为单位。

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
    const auto& curves = corridor.spine();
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

`SplineOfOrder<Order>` 映射到 `SplineTrajectory` 的三维插值样条，首末位置精确取自引导线。边界类型统一为 `SplineTrajectory::BoundaryConditions<3>`，各阶只约束对应的导数。时间原点为零，时长以秒计。

| Order | 样条 | 端点约束 | 平滑能量 |
|---|---|---|---|
| 3 | `CubicSplineND<3>` | 速度 | 加速度平方积分 |
| 5 | `QuinticSplineND<3>` | 速度、加速度 | 加加速度平方积分 |
| 7 | `SepticSplineND<3>` | 速度、加速度、加加速度 | 四阶导数平方积分 |

- `buildCenteredPath(corridor, init.centering)` 默认以 0.45 m 的间距按弧长重采样，保留主段接缝和折返点。首尾固定，最多 16 轮法向居中和弦长加权平滑。节点缓存上次接受的场微分和见证编号，试探步失败不会污染缓存。每次接受满足 Φ新 ≤ max(Φ旧, −0.02 m)。若 Φ旧 加上移动长度与舍入保护量仍小于 −0.75 m，则由 1-Lipschitz 性质可知推力仍为零，可延后查询。累计上界随场值和位移量级向上扩张，位移接近场值舍入误差时强制实查。最终 `clearances` 均用实际位置的场值。
- 按场深度、累计转角和阶数估算局部段数，在相邻折返点之间独立平衡弧长，必要时二分近零弦长的回环。默认目标弧长 0.8–4.5 m，相邻弧长比上限 2，目标转角 0.55 rad。强制折返点、极短段及局部细分优先保留几何。该分配是启发式初值。
- 名义速度默认 3 m/s，转弯降速，按端点速度与加速度调整时长。静止起止的极短五、七阶单段至少使用 5 cm 等效巡航时间。固定总时长做至多三轮能量下降，复用候选求解器，通过端点插值及约束导数残差复核后才接受。连续认证失败时只二分相关段的骨架弧长和时长，最多 4 轮。认证内部的控制点二分不改变样条。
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

悬垂障碍的分离面可能斜切掉同框内的自由空间。常规射线探索后，每组最多补两条保护弦。在原段首、中、尾的横截面交错采样，半径不超过 `min(local_range, 3 m)`，按已有凸体的覆盖缺口和实体净空选取直视可达的目标。将保护弦近端沿视线移到主单元严格内核的边缘附近，再按整条弦重新裁面。近端同时属于两个严格内核，凸性保证整条弦连通。采样只影响选点，障碍证书仍来自同框全部候选。跳过空候选、过薄的局部视野和容量不足的可选探索，原始种子与引导线均保留在主内核内。

## 认证和查询

`cells()` 先列出沿种子的主单元，再列出从同框视点重新裁面的辅助单元。`cell.faceCount()` 包括六个框面，`cell.face(i)` 从共享的只读四面分列系数表或框边界解码。单独复制单元仍可读取其面。`bounds()` 返回这些局部框的世界包围盒。`audit` 独立查询原始地图，逐单元检查世界净空及每个候选实体是否能由**同一个面**完整隔开。`spine()` 每个主单元给出四个三次 Bézier 控制点，按每段局部参数 `[0, 1]` 拼接为 C¹ 引导线；它不参与场求值，也不保证折返处速度非零。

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

取单纯形顶点可知 `U_w ≥ max d`，且 `min f ≤ D_r(f) ≤ min f + 2r/3`。因 `inset() > 0`，`Φ ≤ 0` 必严格落入至少一个通过原始实体审计的凸体。六框面满足 `Σ pᵢ^(3/2) ≥ 1/√6`，最坏封顶损失小于 `0.4 cap_width`。仅两框面等距活动时，实际内移为 `(2/3)(1 − 1/√2) cap_width`。原种子与引导线控制点的框面额外预留上述最坏损失，凸性保证整段及 Bézier 曲线在内。单元间窄带宽按横截面弦长从 0.09–0.11 米起选，密面场景上限为 0.06 米，窄通道按保护段余量进一步收紧。

查询使用只读的主段包围盒树，同框共享封顶微分。每组只在下界仍可能进入宽带时扫描。常见单元按四面一组计算并复用距离，超过 64 个障碍面时走通用扫描。双项活动集直接闭式求解。较多项按间隙升序测试归一化方程，只对最终活动集开方，两层共享一次排序。面和单元的活动集各有 48 项调用栈缓冲，超出时回退到调用内的动态存储，没有跨线程共享的可变缓存。

在精确算术中，正则化损失下界为 `2r/(3√n)`。代码用回收后剩余的 0.25% 下界和固定内缩量决定双精度快路径的坐标阈值。大坐标或窄带宽下改用长双精度保守投影。生成时对分离面截距向安全侧舍入，独立审计会拒绝落在抵消误差带内的证书。请保留标准浮点运算语义，避免开启 `-ffast-math`。

## 样条初始化实测（基线 `266f855`）

在 Ryzen 7 9700X、GCC 15.2、Release、8 GiB 进程地址空间上限下，使用 10 张 PCD 地图（空场、洞穴、森林、两类柱林、办公室、横梁迷宫、楼梯、中庭、山地）各 3 条真实三维路线。核对地图哈希及体素数，复用归档种子、体素尺寸、世界边界与净空。3/5/7 阶分别测试静止边界以及首末速度沿相邻种子弦、大小 1.5 m/s 的边界，共 180 组，要求场深度为 0。

固定同一逻辑核，新旧版本交替测量。每例预热 5 次，初始化和独立认证各测 25 次取中位，重复 3 轮取中位，再跨 180 组统计。计时从已有走廊开始，排除加载、建图、生成和独立采样复核。初始化时间包含内部认证。独立认证计时使用已生成的同一条样条。

| 指标 | `266f855` | SplineTrajectory `92b3a56` 接入后 |
|---|---:|---:|
| 初始化中位 / 均值 / P95（ms） | 0.317796 / 0.537106 / 1.595956 | 0.312676 / 0.533362 / 1.592963 |
| 独立认证中位 / 均值 / P95（µs） | 5.025 / 8.372 / 28.987 | 4.900 / 8.187 / 28.755 |
| 连续硬覆盖与场深度同时通过 | 180/180 | 180/180 |
| 原段数 / 认证叶数 / 最大深度 | 4034 / 4036 / 1 | 4034 / 4036 / 1 |
| 最大采样 Φ / 最大连续上界（m） | −0.119239 / −0.00003675 | −0.119239 / −0.00003675 |
| 深度中位 / P10（m） | 0.64038 / 0.46767 | 0.64038 / 0.46767 |
| 相对均分基线的能量比中位数 | 0.14829 | 0.14829 |

- 初始化中位耗时下降 1.61%，独立认证中位耗时下降 2.49%。分别有 127 和 174 组用时更短。P95 变化较小，受运行环境影响。
- 每段独立做 200 等分，含两端共 810,834 个样本。两个版本均未观测到越界或超过连续上界的样本。两版每例段数和总时长相同，均未触发轨迹重求解。另有窄折角单测覆盖重求解分支。
- 每条曲线按弧长取 1001 点，分别统计深度中位和 P10，再跨用例取中位。原引导线为 0.48735 / 0.20749 m。保持阶数、段数、边界和总时长相同，以原引导线等弧长取点、均分时间为能量参照。两个版本均有 166/180 组能量低于参照，逐例能量相对变化最大为 5.94×10⁻¹²。
