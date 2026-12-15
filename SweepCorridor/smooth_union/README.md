# SmoothUnion 光滑并集场

仅依赖 Eigen 3.3+ 的 C++20 头文件库。给定种子折线、原始障碍和世界边界，生成带连续安全证书的凸体集合、全局 C² 标量场与解析梯度，以及分段三次引导线。坐标、半径和净空均以米为单位。

## 独立构建与安装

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

## 地图与生成

`ObstacleMap` 按 Morton 码稳定排序，保留每个实体的原始双精度坐标。先序包围盒树以最多 16 个连续实体为一包。若等尺寸实心体素的中心可以由格号精确重建且每列不超过 64 层，则短距离探测使用逐列位图。非规则中心、稀疏大图、点和球通过树直接查询。`nearestDistance(x, limit)` 返回点到最近闭实体的截断欧氏距离，`segmentFree(a, b, padding)` 检查整条闭段，接触按碰撞处理。体素距离和分离面始终按实心立方体计算。输入非法时建图抛出 `std::invalid_argument`。

`generate` 接受任意合法分辨率的实心体素、`fromPoints` 点云或 `fromSpheres` 球集。默认机体半径、安全距离、证书裕量分别为 0.2、0.05、0.002 米。主段推进上限 `local_progress` 默认 7 米。方向相近的短边可合段，但须逐个验证原顶点都在同一凸内核内，否则缩短重试；长边按原端点等分。`local_range` 是名义视野 `L`，各侧实际扩展 `L + 0.7 clamp(L − 1, 0, 2)` 米以补偿圆角损失，默认由 3 米扩到 4.4 米，再按世界净空裁剪。`L ≤ 1` 时不扩展额外视野。

`explore_rays` 默认 4，设为 0 禁用全部辅助探索。主辅单元共享原始候选，缓存超过 8 MiB 的后续组重新查询。按包计算的距离仅用于推迟选面。等尺寸体素可用中心包围盒沿法向的最小投影角点加体素支撑半宽认证整包。球和点仍逐个检查。`max_cells` 和 `max_faces_per_cell` 默认均为 512，可调大。超时（默认 1000 毫秒）、碰撞或超出容量时检查 `status` 和 `message`，失败走廊为空。`metrics` 记录生成耗时、主辅数量、面数和融合带宽。

悬垂障碍的分离面可能斜切掉同框内的自由空间。常规射线探索后，每组最多补两条保护弦。在原段首、中、尾的横截面交错采样，半径不超过 `min(local_range, 3 m)`，按已有凸体的覆盖缺口和实体净空选取直视可达的目标。将保护弦近端沿视线移到主单元严格内核的边缘附近，再按整条弦重新裁面。近端同时属于两个严格内核，凸性保证整条弦连通。采样只影响选点，障碍证书仍来自同框全部候选。跳过空候选、过薄的局部视野和容量不足的可选探索，原始种子与引导线均保留在主内核内。

## 认证和查询

`cells()` 先列出沿种子的主单元，再列出从同框视点重新裁面的辅助单元。`cell.faceCount()` 包括六个框面，`cell.face(i)` 从共享的只读四面分列系数表或框边界解码。单独复制单元仍可读取其面。`bounds()` 返回这些局部框的世界包围盒。`audit` 独立查询原始地图，逐单元检查世界净空及每个候选实体是否能由**同一个面**完整隔开。`spine()` 每个主单元给出四个三次 Bézier 控制点，按每段局部参数 `[0, 1]` 拼接为 C¹ 引导线；它不参与场求值，也不保证折返处速度非零。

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
