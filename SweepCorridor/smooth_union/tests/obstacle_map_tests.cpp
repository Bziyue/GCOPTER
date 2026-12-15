#include <SmoothUnion/SmoothUnion.hpp>
#include <algorithm>
#include <cassert>
#include <random>

namespace {

using namespace SmoothUnion;

/**
 * @brief 用原始输入穷举点到实心障碍的欧氏距离。
 * @param point 查询点。
 * @param raw 原始球；体素只读取中心。
 * @param half 体素半边长，为零时使用球半径。
 * @return 原始实体最近距离（米）。
 */
double distance(const Vec3& point, const std::vector<Sphere>& raw, double half) {
    double best = std::numeric_limits<double>::infinity();
    for (const auto& obstacle : raw) {
        const Vec3 delta = point - obstacle.center;
        const double gap = half > 0 ? (delta.cwiseAbs().array() - half).max(0).matrix().norm() :
                                      std::max(0.0, delta.norm() - obstacle.radius);
        best = std::min(best, gap);
    }
    return best;
}

/**
 * @brief 逐实体三分闭段上的凸距离函数，独立于索引和钳位断点算法。
 * @param map 待核对地图。
 * @param raw 原始坐标及半径。
 * @param half 体素半边长，点和球传零。
 */
void verify(const ObstacleMap& map, const std::vector<Sphere>& raw, double half) {
    assert(map.obstacles().size() == raw.size());
    assert(map.voxelHalfWidth() == half);
    std::mt19937 engine(3903);
    std::uniform_real_distribution<double> sample(-2, 2);
    for (int trial = 0; trial < 80; ++trial) {
        const Vec3 a{sample(engine), sample(engine), sample(engine)};
        const Vec3 b = trial % 4 == 0 ? a : Vec3{sample(engine), sample(engine), sample(engine)};
        const double expected = distance(a, raw, half);
        for (double limit : {0.0, 0.25, 1.5, 16.0}) {
            assert(std::abs(map.nearestDistance(a, limit) - std::min(limit, expected)) < 1e-13);
        }
        double best = expected;
        for (const auto& obstacle : raw) {
            const std::vector<Sphere> single{obstacle};
            const auto gap = [&](double t) { return distance(a + t * (b - a), single, half); };
            double lo = 0;
            double hi = 1;
            for (int step = 0; step < 80; ++step) {
                const double left = (2 * lo + hi) / 3;
                const double right = (lo + 2 * hi) / 3;
                if (gap(left) < gap(right)) {
                    hi = right;
                } else {
                    lo = left;
                }
            }
            best = std::min(best, gap((lo + hi) / 2));
        }
        assert(map.segmentFree(a, b, 0.13) == (best > 0.13));
    }
}

/** @brief 验证规则高度列、重复项、乱序、非规则中心降级与混合半径。 */
void entities() {
    std::vector<Vec3> centers;
    std::vector<Sphere> raw;
    for (int x = -3; x <= 3; ++x) {
        for (int y = -3; y <= 3; ++y) {
            centers.emplace_back(0.25 * x, 0.25 * y, 0.25 * ((x * x + y) % 4));
        }
    }
    centers.push_back(centers.front());
    centers.emplace_back(0, 0, 15);
    for (const auto& point : centers) {
        raw.push_back({point, 0});
    }
    const auto grid = ObstacleMap::fromOccupiedVoxels(centers, 0.25);
    verify(grid, raw, 0.125);
    assert(grid.nearestDistance({0, 0, 15.25}, 1) == 0.125);
    assert(!grid.segmentFree({-2, 0, 15.25}, {2, 0, 15.25}, 0.125));
    std::reverse(centers.begin(), centers.end());
    verify(ObstacleMap::fromPoints(centers), raw, 0);
    centers.back().x() += 0.03;
    raw.front().center = centers.back();
    verify(ObstacleMap::fromOccupiedVoxels(centers, 0.25), raw, 0.125);
    for (std::size_t i = 0; i < raw.size(); ++i) {
        raw[i].radius = 0.07 * (i % 5);
    }
    verify(ObstacleMap::fromSpheres(raw), raw, 0);
}

/** @brief 大尺度闭段、相切球与近表面抵消须按原始实体复核。 */
void extremeDistances() {
    const auto huge = ObstacleMap::fromSpheres({{{1e160, 0, 0}, 1e160}});
    assert(!huge.segmentFree(Vec3::Zero(), Vec3::Zero(), 0));
    assert(!huge.segmentFree({0, -1e160, 0}, {0, 1e160, 0}, 0));
    assert(huge.segmentFree({0, 1e160, 0}, {0, 3e160, 0}, 0));
    const double radius = 0x1p54;
    const Vec3 center{0, radius + 4, 0};
    const auto ball = ObstacleMap::fromSpheres({{center, radius}});
    const auto block = ObstacleMap::fromOccupiedVoxels({center}, 2 * radius);
    const auto grid = ObstacleMap::fromOccupiedVoxels({center, {0, center.y(), 2 * radius}}, 2 * radius);
    for (const auto* map : {&ball, &block, &grid}) {
        assert(map->nearestDistance({0, 1.5, 0}, 10) == 2.5);
        assert(map->nearestDistance({0, 4, 0}, 10) == 0);
    }
    const Vec3 a{-1e8, 0, 0};
    const Vec3 b{1e8, 0, 0};
    const auto near = ObstacleMap::fromOccupiedVoxels({{0, 0.750001, 0}}, 1);
    assert(near.segmentFree(a, b, 0.25));
    assert(!near.segmentFree(a, b, 0.250002));
    const auto touching = ObstacleMap::fromOccupiedVoxels({{0, 0.75, 0}}, 1);
    assert(!touching.segmentFree(a, b, 0.25));
}

/** @brief 半层处同时检查上下占据位，第六十三层不能触发满字长移位。 */
void columnEdges() {
    constexpr double scale = 0x1p52;
    const auto map = ObstacleMap::fromOccupiedVoxels(
        {{0, 0, -2.3 * scale}, {0, 0, 7.499999999999999 * scale}, {0, 0, 8.2 * scale}}, 0.7 * scale);
    assert(map.nearestDistance({0, 0, 7.85 * scale}, 10) == 0);
    const auto tall = ObstacleMap::fromOccupiedVoxels({{0, 0, 0}, {0, 0, 63}}, 1);
    assert(tall.nearestDistance({0, 0, 63}, 3) == 0);
    assert(tall.nearestDistance({0, 0, 64.5}, 3) == 1);
    assert(tall.nearestDistance({0, 0, -1.5}, 3) == 1);
}

/** @brief 拒绝无效输入，短查询同样响应过期时限，单元独立复制后仍能恢复面。 */
void limits() {
    const auto invalid = [](auto make) {
        try {
            make();
            assert(false);
        } catch (const std::invalid_argument&) {
        }
    };
    invalid([] { ObstacleMap::fromOccupiedVoxels({}, 0); });
    invalid([] { ObstacleMap::fromPoints({{0, 0, std::numeric_limits<double>::infinity()}}); });
    invalid([] { ObstacleMap::fromSpheres({{{0, 0, 0}, -1}}); });
    const auto map = ObstacleMap::fromPoints({{0, 2, 0}});
    invalid([&] { map.nearestDistance(Vec3::Zero(), -1); });
    detail::Deadline expired(1, detail::Clock::now() - std::chrono::seconds(1));
    try {
        map.nearestDistance(Vec3::Zero(), 1, &expired);
        assert(false);
    } catch (const detail::DeadlineExceeded&) {
    }
    const Bounds world{Vec3::Constant(-10), Vec3::Constant(10)};
    const auto copy = [&] {
        const auto result = Generator().generate({{-1, 0, 0}, {1, 0, 0}}, map, world);
        assert(result);
        return result.corridor.cells().front();
    }();
    assert(copy.faceCount() == 7);
    assert(copy.face(6).normal == Vec3::UnitY());
    try {
        copy.face(copy.faceCount());
        assert(false);
    } catch (const std::out_of_range&) {
    }
}

} // namespace

/** @brief 运行三种实体的独立索引回归。 @return 全部断言通过时为零。 */
int main() {
    entities();
    extremeDistances();
    columnEdges();
    limits();
    return 0;
}
