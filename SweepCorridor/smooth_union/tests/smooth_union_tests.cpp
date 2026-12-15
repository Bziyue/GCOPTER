#include <SmoothUnion/SmoothUnion.hpp>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

/**
 * @brief 链接另一翻译单元中的相同公开接口。
 * @return 独立生成及审计成功时为真。
 */
bool smoothUnionOdr();

namespace {

namespace sc = SmoothUnion;
using sc::FieldJet;
using sc::Corridor;
using sc::Generator;
using sc::Options;
using sc::Vec3;
using Path = std::vector<Vec3>;

/**
 * @brief 不排序、不剪枝，长双精度二分单纯形归一化方程并代回原目标。
 * @param jets 完整的非空面或单元微分列表，场值以米计。
 * @param width 正的正则化带宽（米）。
 * @param minimum 为真表示并集层，否则为面层。
 * @return 参考值（米）及对所有世界梯度加权的参考梯度。
 */
FieldJet referenceEnvelope(const std::vector<FieldJet>& jets, long double width, bool minimum) {
    const long double sign = minimum ? -1 : 1;
    long double peak = sign * jets.front().value;
    for (const auto& jet : jets) {
        peak = std::max(peak, sign * jet.value);
    }
    const auto root = [&](const FieldJet& jet, long double threshold) {
        return std::max(0.0L, threshold + (sign * jet.value - peak) / width);
    };

    // 不使用正式库的二次方程根和活动集，独立求所有权重。

    long double lower = 0;
    long double upper = 1;
    for (int step = 0; step < std::numeric_limits<long double>::digits; ++step) {
        const long double middle = (lower + upper) / 2;
        long double total = 0;
        for (const auto& jet : jets) {
            const long double factor = root(jet, middle);
            total += factor * factor;
        }
        if (total > 1) {
            upper = middle;
        } else {
            lower = middle;
        }
    }

    // 直接计算带 3/2 次幂的加权目标，不复用闭式场值表达式。

    long double value = 0;
    long double moment = 0;
    using Precise = Eigen::Matrix<long double, 3, 1>;
    Precise gradient = Precise::Zero();
    for (const auto& jet : jets) {
        const long double factor = root(jet, (lower + upper) / 2);
        const long double weight = factor * factor;
        value += weight * jet.value;
        gradient += weight * jet.gradient.cast<long double>();
        moment += weight * factor;
    }
    value += 2 * width / 3 * (minimum ? moment : 1 - moment);
    return {static_cast<double>(value), gradient.cast<double>()};
}

/**
 * @brief 穷举每个单元的全部面，独立复核封顶、障碍与并集三层正则化和零权重剪枝。
 * @param corridor 非空的正式走廊。
 * @param point 有限世界点（米）。
 * @return 参考场值（米）和世界梯度。
 */
FieldJet bruteForce(const Corridor& corridor, const Vec3& point) {
    std::vector<FieldJet> cells;
    for (const auto& cell : corridor.cells()) {
        std::vector<FieldJet> faces;
        for (std::size_t index = 0; index < cell.faceCount(); ++index) {
            if (index == 6) {
                faces = {referenceEnvelope(faces, cell.cap_width, false)};
            }
            const auto& face = cell.face(index);
            faces.push_back({face.normal.dot(point) - face.bound, face.normal});
        }
        const double width = cell.faceCount() == 6 ? cell.cap_width : cell.face_width;
        cells.push_back(referenceEnvelope(faces, width, false));
    }
    auto reference = referenceEnvelope(cells, corridor.blendWidth(), true);
    reference.value += corridor.inset();
    if (cells.size() > 1) {
        const auto wide = referenceEnvelope(cells, 4.5 * corridor.blendWidth(), true);
        reference.value = (1.285 * reference.value - 0.285 * (wide.value + corridor.inset())) / 1.57;
        reference.gradient = ((1.285 * reference.gradient - 0.285 * wide.gradient) / 1.57).eval();
    }
    return reference;
}

/**
 * @brief 同时核验解析场值、梯度、内外判定与中心差分。
 * @param corridor 非空的正式走廊。
 * @param point 有限世界点（米），所测点的解析梯度非零。
 * @return 中心差分相对误差；全量值或梯度误差达到 1e-14 则断言失败。
 */
double checkJet(const Corridor& corridor, const Vec3& point) {
    const auto actual = corridor.query(point);
    const auto expected = bruteForce(corridor, point);
    constexpr double tolerance = 1e-14;
    assert(std::abs(actual.value - expected.value) < tolerance);
    assert((actual.gradient - expected.gradient).norm() < tolerance);
    assert(actual.gradient.norm() <= 1 + tolerance);
    assert(corridor.contains(point) == (actual.value <= 0));

    // 对公开场本身做世界坐标中心差分。

    constexpr double step = 1e-6;
    Vec3 numeric;
    for (int axis = 0; axis < point.size(); ++axis) {
        const Vec3 shift = step * Vec3::Unit(axis);
        numeric[axis] = (corridor.query(point + shift).value - corridor.query(point - shift).value) / (2 * step);
    }
    const double scale = std::max(actual.gradient.norm(), numeric.norm());
    assert(scale > 0 && numeric.allFinite());
    return (numeric - actual.gradient).norm() / scale;
}

/**
 * @brief 检查原始地图的生成、证书、统计、导出框和整段引导线内核。
 * @param map 具有非空候选的世界实体索引。
 * @param world 有限世界框（米）。
 * @return 非空走廊，任一证书或几何约束不符时断言失败。
 */
Corridor checkMap(const sc::ObstacleMap& map, const sc::Bounds& world) {
    const Path path{{-2, 0, 0}, {2, 0, 0}, {2, 2, 0}};
    const auto result = Generator().generate(path, map, world);
    assert(result && sc::audit(result.corridor, map, world, {}));
    const auto& corridor = result.corridor;
    const auto& metrics = result.metrics;
    assert(metrics.main_cells == path.size() - 1 && metrics.auxiliary_cells > 0);
    assert(metrics.main_cells == corridor.primaryCellCount());
    assert(metrics.main_cells + metrics.auxiliary_cells == corridor.cellCount());
    assert(metrics.total_faces == corridor.totalFaces() && metrics.max_cell_faces > 6);
    assert(metrics.blend_width == corridor.blendWidth() && metrics.total_ms > 0);
    const auto box = corridor.bounds();

    // 两端和四个控制点均须位于同一凸恢复场内核，节点两侧导数相同。

    for (std::size_t index = 0; index < corridor.cellCount(); ++index) {
        const auto& cell = corridor.cells()[index];
        assert((box.lower.array() <= cell.lower.array()).all());
        assert((box.upper.array() >= cell.upper.array()).all());
        assert(cell.is_primary == (index < metrics.main_cells));
        const int witness = static_cast<int>(index);
        assert(corridor.repairField(witness, cell.first).value < 0);
        assert(corridor.repairField(witness, cell.last).value < 0);
        if (!cell.is_primary) {
            assert(cell.first == cell.last);
            continue;
        }
        const auto& curve = corridor.spine()[index];
        for (const auto& point : curve) {
            assert(corridor.repairField(witness, point).value < 0);
        }
        if (index > 0) {
            const auto& previous = corridor.spine()[index - 1];
            assert(previous.back() == curve.front());
            assert(((previous[3] - previous[2]) - (curve[1] - curve[0])).norm() < 1e-12);
        }
    }

    // 改变审计输入而不重新生成，防止复用旧见证或忽略世界界。

    const auto blocked = sc::ObstacleMap::fromPoints({path.front()});
    assert(!sc::audit(corridor, blocked, world, {}));
    assert(!sc::audit(corridor, map, box, {}));
    return corridor;
}

/**
 * @brief 验证不同体素半宽、零半径点和非等半径球，包含外接球误报场景。
 * @param world 有限世界框（米）。
 * @return 无返回值；相交实体审计通过或合法地图构造失败均触发断言。
 */
void maps(const sc::Bounds& world) {
    const Path centers{{0, 0.39, 0}, {0.4, -0.65, 0.55}, {2.6, 0.3, 0.4}};
    const auto small = sc::ObstacleMap::fromOccupiedVoxels(centers, 0.20);
    const auto large = sc::ObstacleMap::fromOccupiedVoxels(centers, 0.25);
    const auto small_corridor = checkMap(small, world);
    assert(!sc::audit(small_corridor, large, world, {}));
    const auto corridor = checkMap(large, world);
    checkMap(sc::ObstacleMap::fromPoints(centers), world);
    const sc::ObstacleMap spheres({{{0, 0.7, 0}, 0.05}, {{0, 0.8, 0}, 0.34}, {{1, -1, 0.8}, 0.6}});
    checkMap(spheres, world);
    const sc::ObstacleMap changed({{{0, 0.39, 0}, 0.16}});
    assert(!sc::audit(corridor, changed, world, {}));

    // 多单元障碍场内外均与不剪枝的长双精度参考比较。

    for (int index = -12; index <= 12; ++index) {
        const Vec3 point(0.43 * index, 0.31 * index, std::sin(index + 0.3));
        assert(checkJet(corridor, point) < 1e-7);
    }
}

/**
 * @brief 单个悬垂体素在折角外侧造成斜切，核对补全视点、同框重叠与原始种子。
 * @return 无返回值，未补回可见点、辅助单元断开或证书失败时断言失败。
 */
void overhangingCorner() {
    const sc::Bounds world{{-10, -10, -1}, {10, 10, 3}};
    const Path seed{{-2, 0, 0}, {2, 0, 0}, {2, 3, 0}};
    const auto map = sc::ObstacleMap::fromOccupiedVoxels({{-1.5, -2.5, 0.5}}, 0.25);
    const Vec3 target(-2, -3, 0);
    assert(map.segmentFree(seed.front(), target, 0.252));
    Options options;
    options.explore_rays = 0;
    const auto primary = Generator(options).generate(seed, map, world);
    assert(primary && primary.corridor.cellCount() == 2 && !primary.corridor.contains(target));
    options.explore_rays = 4;
    const auto result = Generator(options).generate(seed, map, world);
    const auto& corridor = result.corridor;
    assert(result && sc::audit(corridor, map, world, options));
    assert(corridor.primaryCellCount() == 2 && corridor.contains(target));
    assert(!corridor.contains({-1.5, -2.5, 0.5}));
    const int witness = corridor.witnessCell(target);
    assert(witness >= 2 && corridor.repairField(witness, target).value < 0);
    const auto& bridge = corridor.cells()[witness];
    const auto& parent = corridor.cells().front();
    assert(bridge.lower == parent.lower && bridge.upper == parent.upper);
    assert((bridge.first - target).norm() < 1e-12 && bridge.last == bridge.first);
    bool overlap = false;
    for (int step = 0; step <= 100; ++step) {
        const Vec3 point = seed.front() + (step / 100.0) * (target - seed.front());
        overlap |= corridor.repairField(0, point).value < 0 && corridor.repairField(witness, point).value < 0;
    }
    assert(overlap && checkJet(corridor, target) < 1e-7);
    for (int index = 0; index < 2; ++index) {
        assert(corridor.repairField(index, seed[index]).value < 0);
        assert(corridor.repairField(index, seed[index + 1]).value < 0);
        for (const auto& control : corridor.spine()[index]) {
            assert(corridor.repairField(index, control).value < 0);
        }
    }

    // 总容量紧张时优先保留常规视点，不得把可选探索当成必需容量。

    options.max_cells = 5;
    const auto limited = Generator(options).generate(seed, map, world);
    assert(limited && limited.corridor.cellCount() <= options.max_cells);
    assert(!limited.corridor.contains(target));
    assert(sc::audit(limited.corridor, map, world, options));
}

/**
 * @brief 构造可定位的面切换、单元切换和两相向面外部驻点。
 * @param world 不截断测试局部框的世界边界（米）。
 * @return 最大中心差分相对误差；驻点无法以固定见证恢复时断言失败。
 */
double derivativesAndRepair(const sc::Bounds& world) {
    Options options;
    options.local_range = 1;
    options.explore_rays = 0;
    const Generator generator(options);
    const sc::ObstacleMap empty({});
    const auto straight = generator.generate({{-1, 0, 0}, {1, 0, 0}}, empty, world);
    assert(straight && straight.corridor.cellCount() == 1);
    const auto& box = straight.corridor;
    const double width = box.cells().front().cap_width;
    const double boundary = options.local_range - 2 * box.blendWidth() / 3 - box.inset();
    assert(std::abs(box.query({0, boundary, 0}).value) < 1e-14);
    assert(box.contains({0, 0.8, 0}) && !box.contains({0, 1.4, 0}));
    double worst = 0;
    for (const auto& point : Path{{0, 0.8, 0}, {0, boundary, 0}, {0, 1.4, 0},
                                  {0, 0.8, 0.8}, {0, 0.8, 0.8 - width}, {2.2, 1.2, 1.2}}) {
        worst = std::max(worst, checkJet(box, point));
    }

    // U 形路径在下方留下两面相向的缝；连接段在此权重严格为零。

    const Path seed{{-2, -2, 0}, {-2, 2, 0}, {2, 2, 0}, {2, -2, 0}};
    const auto result = generator.generate(seed, empty, world);
    assert(result && result.corridor.cellCount() == 3);
    const auto& corridor = result.corridor;
    const double transition = corridor.blendWidth() / 2;
    for (double offset : {-4.5 * transition, -transition, transition / 2, transition, transition * 2, 4.5 * transition}) {
        worst = std::max(worst, checkJet(corridor, {offset, -1.5, 0}));
    }
    const Vec3 overlap(2 * transition, -1.5, 0);
    const auto tail = corridor.query(overlap);
    assert(tail.value > 0 && tail.gradient.x() < -1 / 1.57);
    Vec3 point(0, -1.5, 0);
    const auto stationary = corridor.query(point);
    assert(stationary.value > 0 && stationary.gradient.norm() < 1e-14);
    const int witness = corridor.witnessCell(point);
    assert(witness == 0);
    const auto repair_jet = corridor.repairField(witness, point);
    assert(std::abs(repair_jet.value - (1 + 2 * corridor.blendWidth() / 3 + corridor.inset())) < 1e-14);
    assert(repair_jet.gradient == Vec3::UnitX());

    // 固定一个凸见证，沿其解析梯度恢复，不再使用相互抵消的并集梯度。

    constexpr double overshoot = 1e-7;
    for (int step = 0; step < 32 && !corridor.contains(point); ++step) {
        const auto repair = corridor.repairField(witness, point);
        assert(repair.value > 0 && repair.gradient.squaredNorm() > 0);
        point -= (repair.value + overshoot) * repair.gradient / repair.gradient.squaredNorm();
    }
    assert(corridor.contains(point));
    assert(corridor.repairField(witness, point).value <= 0);
    return worst;
}

/**
 * @brief 验证参数边界、非法种子、碰撞、资源失败及失败走廊的对外语义。
 * @param world 有效世界框（米）。
 * @return 无返回值；状态错误或部分发布时断言失败。
 */
void failures(const sc::Bounds& world) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double infinity = std::numeric_limits<double>::infinity();
    const sc::ObstacleMap empty({});
    const Path seed{{-1, 0, 0}, {1, 0, 0}};
    using Options = Options;
    assert(Options{}.isValid());
    for (auto field : {&Options::budget_ms, &Options::local_progress, &Options::local_range,
                       &Options::robot_radius, &Options::safety_margin, &Options::certificate_margin}) {
        Options options;
        for (double value : {-1.0, nan, infinity}) {
            options.*field = value;
            assert(!options.isValid());
        }
        options.*field = 0;
        const bool margin = field == &Options::robot_radius || field == &Options::safety_margin ||
                            field == &Options::certificate_margin;
        assert(options.isValid() == margin);
    }
    Options options;
    options.explore_rays = -1;
    assert(!options.isValid());
    options.explore_rays = std::numeric_limits<int>::max();
    assert(!options.isValid());
    options = {};
    options.robot_radius = std::numeric_limits<double>::max();
    options.safety_margin = options.robot_radius;
    assert(!options.isValid());
    options = {};
    options.max_faces_per_cell = 5;
    assert(!options.isValid());
    options = {};
    options.max_cells = 0;
    assert(!options.isValid());
    const auto invalid = Generator(options).generate(seed, empty, world);
    assert(!invalid && invalid.status == sc::Status::InvalidInput && !invalid.message.empty());
    assert(invalid.corridor.empty() && invalid.corridor.witnessCell(Vec3::Zero()) == -1);
    assert(!invalid.corridor.contains(Vec3::Zero()));
    assert(!sc::audit(invalid.corridor, empty, world, {}));
    try {
        invalid.corridor.repairField(-1, Vec3::Zero());
        assert(false);
    } catch (const std::out_of_range&) {
    }

    // 输入错误与实体碰撞分开报告，闭线段中间碰撞不能只靠端点查出。

    const Generator generator;
    for (const Path& path : {Path{}, Path{{0, 0, 0}}, Path{{0, 0, 0}, {0, 0, 0}}, Path{{nan, 0, 0}, {1, 0, 0}}}) {
        assert(generator.generate(path, empty, world).status == sc::Status::InvalidInput);
    }
    assert(generator.generate(seed, empty, {world.upper, world.lower}).status == sc::Status::InvalidInput);
    const sc::Bounds tight{{-1.2, -5, -5}, {5, 5, 5}};
    assert(generator.generate(seed, empty, tight).status == sc::Status::InsufficientClearance);
    const auto points = sc::ObstacleMap::fromPoints({{0, 0.2, 0}});
    const auto voxels = sc::ObstacleMap::fromOccupiedVoxels({{0, 0.36, 0}}, 0.25);
    const sc::ObstacleMap spheres({{{0, 0.6, 0}, 0.4}});
    for (const auto* map : {&points, &voxels, &spheres}) {
        assert(generator.generate(seed, *map, world).status == sc::Status::SeedCollision);
    }
    const auto close = sc::ObstacleMap::fromPoints({{0, 0.251, 0}});
    assert(generator.generate(seed, close, world).status == sc::Status::InsufficientClearance);

    // 资源失败不应发布已完成的前缀。

    options = {};
    options.budget_ms = 1e-12;
    assert(Generator(options).generate(seed, empty, world).status == sc::Status::Timeout);
    options = {};
    options.max_cells = 1;
    const auto limited = Generator(options).generate(seed, empty, world);
    assert(limited.status == sc::Status::Capacity && limited.corridor.empty());
    options.local_progress = 1;
    assert(Generator(options).generate(seed, empty, world).status == sc::Status::Capacity);
    options = {};
    options.max_faces_per_cell = 6;
    const auto wall = sc::ObstacleMap::fromPoints({{0, 1, 0}});
    assert(Generator(options).generate(seed, wall, world).status == sc::Status::Capacity);
}

/**
 * @brief 验证大球剪枝和几乎完全抵消的斜面投影，独立审计不应接受旧的分离面。
 * @param world 原点附近的世界框（米）。
 * @return 无返回值；漏掉碰撞球或错误认证时断言失败。
 */
void largeSpheres(const sc::Bounds& world) {
    Options options;
    options.explore_rays = 0;
    constexpr double radius = 0x1p54;
    const sc::ObstacleMap sphere({{{0, radius + 4, 0}, radius}});
    const Path seed{{-1, 1.5, 0}, {1, 1.5, 0}};
    const auto result = Generator(options).generate(seed, sphere, world);
    assert(result && result.corridor.totalFaces() == 7);
    assert(!result.corridor.contains({0, 4.25, 0}));
    assert(sc::audit(result.corridor, sphere, world, options));

    constexpr double scale = 0x1p63;
    const sc::Sphere point{{20.0 / 32, 21.0 / 32, 0}, 0};
    const sc::ObstacleMap near({point});
    const sc::ObstacleMap both({point, {{20 * scale, 21 * scale, 0}, 29 * scale}});
    const sc::Bounds large{Vec3::Constant(-100000), Vec3::Constant(100000)};
    const Path vertical{{-20480, -21504, -1}, {-20480, -21504, 1}};
    options.local_range = 30000;
    const Generator generator(options);
    const auto partial = generator.generate(vertical, near, large);
    const Vec3 collision{0.125, 0.125, 0};
    assert(partial && partial.corridor.contains(collision));
    assert(sc::audit(partial.corridor, near, large, options));
    assert(!sc::audit(partial.corridor, both, large, options));
    const auto complete = generator.generate(vertical, both, large);
    assert(complete && !complete.corridor.contains(collision));
    assert(sc::audit(complete.corridor, both, large, options));
}

/**
 * @brief 验证平移后的点、体素分离面和大坐标上下界均保留要求的净空。
 * @return 无返回值；构造或独立审计失败时断言失败。
 */
void translatedGeometry() {
    Options options;
    options.explore_rays = 0;
    const Generator generator(options);
    const sc::Bounds world{{-10, 99990, -10}, {10, 100010, 10}};
    const Path seed{{-1, 99999, 0}, {1, 99999, 0}};
    const Path centers{{0, 100000, 0}};
    const auto points = sc::ObstacleMap::fromPoints(centers);
    const auto voxels = sc::ObstacleMap::fromOccupiedVoxels(centers, 0.25);
    for (const auto* map : {&points, &voxels}) {
        const auto result = generator.generate(seed, *map, world);
        assert(result && sc::audit(result.corridor, *map, world, options));
    }

    constexpr double boundary = 0x1p32 + 8;
    const sc::Bounds large{{-10, -boundary, -10}, {10, boundary, 10}};
    const sc::ObstacleMap empty({});
    for (double height : {boundary - 1, 1 - boundary}) {
        const auto result = generator.generate({{-1, height, 0}, {1, height, 0}}, empty, large);
        assert(result && sc::audit(result.corridor, empty, large, options));
    }

    options.robot_radius = 0x1p54;
    options.safety_margin = 1;
    const Vec3 limit = Vec3::Constant(options.robot_radius + 4);
    const sc::Bounds tight{-limit, limit};
    const auto result = Generator(options).generate({{-1, 0, 0}, {1, 0, 0}}, empty, tight);
    assert(result && sc::audit(result.corridor, empty, tight, options));
}

/**
 * @brief 验证圆角的解析内移、原始短边合并和弦段碰撞时的回退。
 * @param world 不截断局部框的世界边界（米）。
 * @return 无返回值；封顶、原种子或引导线偏离内核时断言失败。
 */
void roundedSpans(const sc::Bounds& world) {
    Options options;
    options.explore_rays = 0;
    const Generator generator(options);
    const Path seed{{-3, 0, 0}, {0, 0.7, 0}, {3, 0, 0}};
    const sc::ObstacleMap empty({});
    const auto merged = generator.generate(seed, empty, world);
    assert(merged && merged.corridor.primaryCellCount() == 1);
    const auto corridor = merged.corridor;
    const auto& cell = corridor.cells().front();
    assert(cell.cap_width > 2 && corridor.blendWidth() > 0.088);
    assert(sc::audit(corridor, empty, world, options));
    for (const auto& point : seed) {
        assert(corridor.repairField(0, point).value < 0);
    }
    const double offset = 2 * cell.cap_width / 3 * (1 - 1 / std::sqrt(2.0));
    const double inset = 2 * corridor.blendWidth() / 3 + corridor.inset();
    const Vec3 corner(0, cell.upper.y() - inset, cell.upper.z() - inset);
    const Vec3 normal(0, 0.5, 0.5);
    const Vec3 rounded = corner - 2 * offset * normal;
    assert(!corridor.contains(corner));
    const auto jet = corridor.query(rounded);
    assert(std::abs(jet.value) < 1e-14 && (jet.gradient - normal).norm() < 1e-14);
    assert(checkJet(corridor, rounded) < 1e-8);
    assert(checkJet(corridor, cell.upper) < 1e-8);

    const auto blocked = sc::ObstacleMap::fromPoints({Vec3::Zero()});
    const auto split = generator.generate(seed, blocked, world);
    assert(split && split.corridor.primaryCellCount() == 2);
    assert(sc::audit(split.corridor, blocked, world, options));
    assert(!split.corridor.contains(Vec3::Zero()));
    for (int index = 0; index < 2; ++index) {
        const auto& part = split.corridor.cells()[index];
        assert(part.first == seed[index] && part.last == seed[index + 1]);
        for (const auto& point : split.corridor.spine()[index]) {
            assert(split.corridor.repairField(index, point).value < 0);
        }
    }
}

/**
 * @brief 验证多层索引复制后仍按完整三层场求值，覆盖部分包、相邻组与远场。
 * @return 无返回值；索引剪枝误差大于长双精度参考容差时断言失败。
 */
void indexedField() {
    const sc::Bounds world{Vec3::Constant(-100), Vec3::Constant(100)};
    const Path seed{{-60, 0, 0}, {60, 0, 0}};
    Path centers;
    for (int index = -60; index <= 60; ++index) {
        centers.emplace_back(index, 1.6 + 0.4 * std::cos(index), std::sin(index));
    }
    const auto map = sc::ObstacleMap::fromOccupiedVoxels(centers, 0.25);
    const auto result = Generator().generate(seed, map, world);
    assert(result && sc::audit(result.corridor, map, world, {}));
    const auto copy = result.corridor;
    assert(copy.primaryCellCount() > 16 && copy.cellCount() > copy.primaryCellCount());
    for (int index = -10; index <= 10; ++index) {
        const Vec3 point(6.8 * index, 1.3 * std::cos(index), 2.8 * std::sin(index));
        assert(checkJet(copy, point) < 1e-7);
    }
}

/**
 * @brief 覆盖直段拆分、竖直反平行折返和超过原型固定数组的活动集。
 * @param world 有效世界框（米）。
 * @return 无返回值；退化切向、容量或非有限求值问题触发断言。
 */
void edgeCases(const sc::Bounds& world) {
    const sc::ObstacleMap empty({});
    Options exact;
    exact.explore_rays = 0;
    exact.local_progress = 0.1;
    exact.max_cells = 10;
    const auto split = Generator(exact).generate({Vec3::Zero(), Vec3::UnitX()}, empty, world);
    assert(split && split.corridor.primaryCellCount() == 10);
    Vec3 previous = Vec3::Zero();
    for (const auto& cell : split.corridor.cells()) {
        assert(cell.first == previous);
        assert(std::abs((cell.last - cell.first).norm() - exact.local_progress) < 1e-15);
        previous = cell.last;
    }
    assert(previous == Vec3::UnitX());
    assert(sc::audit(split.corridor, empty, world, exact));
    const auto straight = Generator().generate({{-8, 0, 0}, {8, 0, 0}}, empty, world);
    assert(straight && straight.corridor.primaryCellCount() == 3);
    const Vec3 invalid = Vec3::Constant(std::numeric_limits<double>::quiet_NaN());
    assert(!straight.corridor.contains(invalid) && straight.corridor.witnessCell(invalid) == -1);
    const Path reversal{{0, 0, -1}, {0, 0, 1}, {0, 0, 1}, {0, 0, -1}};
    const auto result = Generator().generate(reversal, empty, world);
    assert(result && result.corridor.primaryCellCount() == 2);
    assert(sc::audit(result.corridor, empty, world, {}));
    assert(result.corridor.contains(reversal[1]));

    // 反复走同一直段使所有单元同时激活；圆周点使单体内所有障碍面同时激活。

    constexpr std::size_t count = 520;
    Options options;
    options.explore_rays = 0;
    options.max_cells = count;
    options.max_faces_per_cell = count + 6;
    const Generator generator(options);
    Path path{{-1, 0, 0}};
    Path ring;
    for (std::size_t index = 0; index < count; ++index) {
        path.emplace_back(-path.back().x(), 0, 0);
        const double angle = 2 * std::acos(-1.0) * index / count;
        ring.emplace_back(0, std::cos(angle), std::sin(angle));
    }
    const auto repeated = generator.generate(path, empty, world);
    assert(repeated && repeated.corridor.cellCount() == count);
    assert(repeated.corridor.contains(Vec3::Zero()));
    assert(checkJet(repeated.corridor, {0, 4, 0}) < 1e-7);
    const auto cloud = sc::ObstacleMap::fromPoints(ring);
    const auto cylinder = generator.generate({path[0], path[1]}, cloud, world);
    assert(cylinder && cylinder.corridor.totalFaces() == count + 6);
    assert(cylinder.corridor.contains(Vec3::Zero()));
    assert(checkJet(cylinder.corridor, {0, 0.001, 0.001}) < 1e-7);
    assert(sc::audit(cylinder.corridor, cloud, world, options));

    // 大坐标点积近抵消时，查询不得把已审计隔离的障碍点误判为走廊内部。
    {
        const Vec3 obstacle(-4503599627370506.0, 2251799813685238.0, 2251799813685268.0);
        const sc::Bounds huge_world{obstacle - Vec3::Constant(16), obstacle + Vec3::Constant(16)};
        const auto single = sc::ObstacleMap::fromPoints({obstacle});
        Options huge_options;
        huge_options.local_range = 2.125;
        huge_options.explore_rays = 0;
        const auto huge = Generator(huge_options).generate(
            {obstacle - Vec3::Constant(4), obstacle - Vec3::Constant(2)}, single, huge_world);
        assert(huge);
        assert(sc::audit(huge.corridor, single, huge_world, huge_options));
        assert(!huge.corridor.contains(obstacle));
        assert(huge.corridor.query(obstacle).value > 0);
        assert(huge.corridor.repairField(0, obstacle).value > 0);
    }

    // 窄全局带宽与中等大坐标叠加时，双带宽损失回收不得因双精度舍入突破严格内接。
    {
        const sc::Bounds tight_world{{799990.0, -600010.0, -0.252000101}, {800010.0, -599990.0, 20.0}};
        const auto single = sc::ObstacleMap::fromPoints({{800000.0, -600000.0, 11.0}});
        Options tight_options;
        tight_options.explore_rays = 0;
        const auto tight = Generator(tight_options).generate(
            {{799999.25, -600001.0, 0.0}, {799999.25, -600001.0, 12.0}}, single, tight_world);
        assert(tight);
        assert(sc::audit(tight.corridor, single, tight_world, tight_options));
        const Vec3 outside(799999.8487999394, -600000.2016000795, 11.0);
        assert(!tight.corridor.contains(outside));
        assert(tight.corridor.query(outside).value > 0);
    }
}

/** @brief 大坐标下不得发布丢失原始顶点或引导线的走廊，安全的合段仍可用。 */
void cancellationInCore() {
    constexpr double x = 0x1p50;
    constexpr double y = -x + 0.25;
    const Vec3 center{x, y, 0};
    const sc::Bounds world{center - Vec3::Constant(16), center + Vec3::Constant(16)};
    const auto map = sc::ObstacleMap::fromPoints({{x + 0.25, y + 0.25, 0}});
    const Path seed{{x, y, -1}, {x, y, 1}};
    Options options;
    options.robot_radius = 0.3;
    options.explore_rays = 0;
    const auto tight = Generator(options).generate(seed, map, world);
    assert(!tight && tight.corridor.empty());

    options.robot_radius = 0.05;
    const Path merged{seed.front(), center, seed.back()};
    const auto safe = Generator(options).generate(merged, map, world);
    assert(safe && safe.corridor.primaryCellCount() == 1);
    assert(sc::audit(safe.corridor, map, world, options));
    for (const auto& point : merged) {
        assert(safe.corridor.repairField(0, point).value < 0);
    }
    for (const auto& control : safe.corridor.spine().front()) {
        assert(safe.corridor.contains(control));
    }
}

/** @brief 分别隔离净空求和向下舍入和世界界相减向上舍入的失证情形。 */
void directedClearance() {
    constexpr double radius = 0x1p70;
    const sc::Bounds world{Vec3::Constant(-2 * radius), {radius, 2 * radius, 2 * radius}};
    const sc::ObstacleMap empty({});
    const Path seed{{-0.5, -1, 0}, {-0.5, 1, 0}};
    Options options;
    options.explore_rays = 0;
    options.robot_radius = radius;
    options.safety_margin = 1;
    options.certificate_margin = 0;
    const auto result = Generator(options).generate(seed, empty, world);
    assert(!result && result.status == sc::Status::InsufficientClearance);

    Options small;
    small.explore_rays = 0;
    small.local_range = 0.125;
    const auto left = Generator(small).generate(seed, empty, world);
    assert(left && !sc::audit(left.corridor, empty, world, options));
    options.safety_margin = 0;
    options.certificate_margin = 1;
    assert(!sc::audit(left.corridor, empty, world, options));
    options.certificate_margin = 0;
    assert(sc::audit(left.corridor, empty, world, options));
    const auto right = Generator(small).generate({{0, -1, 0}, {0, 1, 0}}, empty, world);
    assert(right && !sc::audit(right.corridor, empty, world, options));
}

/** @brief 校验框面和障碍面同时激活时零点两侧的逐位一致性。 */
void singleCellSign() {
    Options options;
    options.explore_rays = 0;
    options.local_range = 2;
    const auto map = sc::ObstacleMap::fromPoints({{0, 0.75, 0}});
    const sc::Bounds world{Vec3::Constant(-10), Vec3::Constant(10)};
    const auto result = Generator(options).generate({{-1, 0, 0}, {1, 0, 0}}, map, world);
    assert(result && result.corridor.cellCount() == 1);
    const Vec3 boundary{0, 0.41206855233528811, 2.4724100000000004};
    assert(std::abs(result.corridor.query(boundary).value) < 1e-14);
    for (const auto& point : Path{{0, 0.16471586040008562, 2.6224000000000003}, boundary,
                                  {0, std::nextafter(boundary.y(), 0.0), boundary.z()},
                                  {0, std::nextafter(boundary.y(), 1.0), boundary.z()}}) {
        const auto repair = result.corridor.repairField(0, point);
        const auto jet = result.corridor.query(point);
        assert(jet.value == repair.value && jet.gradient == repair.gradient);
        assert(result.corridor.contains(point) == (repair.value <= 0));
    }
}

/** @brief 超过一次轮询间隔的面表必须在内层响应已过期的时限。 */
void faceDeadlines() {
    namespace impl = sc::detail;
    impl::Draft cell;
    cell.first = Vec3::Zero();
    cell.last = Vec3::UnitX();
    cell.faces.resize(2048, {Vec3::UnitX(), 3});
    const auto expectTimeout = [](auto work) {
        impl::Deadline expired(1, impl::Clock::now() - std::chrono::seconds(1));
        try {
            work(expired);
            assert(false);
        } catch (const impl::DeadlineExceeded&) {
        }
    };
    expectTimeout([&](auto& deadline) { impl::clearance(cell, deadline); });
    expectTimeout([&](auto& deadline) { impl::reach(cell, cell.first, cell.last, 0, deadline); });
    expectTimeout([&](auto& deadline) { impl::guide({cell}, 0.1, deadline); });
    expectTimeout([&](auto& deadline) {
        impl::Jets scratch;
        impl::cellField(cell, cell.first, {}, scratch, true, &deadline);
    });
    cell.lower = Vec3::Constant(-3);
    cell.upper = Vec3::Constant(3);
    impl::Draft probe;
    for (int axis = 0; axis < 3; ++axis) {
        probe.faces.push_back({Vec3::Unit(axis), 1});
        probe.faces.push_back({-Vec3::Unit(axis), 1});
    }
    expectTimeout([&](auto& deadline) { impl::extends(probe, {cell}, deadline); });
}

} // namespace

/**
 * @brief 运行平滑并集的几何、数值及安装前跨单元回归。
 * @return 全部断言通过时返回零。
 */
int main() {
    assert(smoothUnionOdr());
    const sc::Bounds world{Vec3::Constant(-10), Vec3::Constant(10)};
    failures(world);
    maps(world);
    overhangingCorner();
    largeSpheres(world);
    translatedGeometry();
    cancellationInCore();
    directedClearance();
    singleCellSign();
    faceDeadlines();
    roundedSpans(world);
    indexedField();
    edgeCases(world);
    const double error = derivativesAndRepair(world);
    assert(error < 1e-7);
    std::cout << "Maximum switch/repair fixture relative gradient error: " << error << '\n';
    return 0;
}
