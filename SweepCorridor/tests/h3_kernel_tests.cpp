#include <SweepCorridor/detail/h3/problem.hpp>
#include <cassert>

namespace sc = SweepCorridor::internal;
namespace cubic = sc::cubic;
namespace h3 = sc::h3;

namespace {
/** @brief 随机非正交标架下用稠密乘积核对两个对角块及非对称交叉块。 */
void sparseProjection() {
    for (int trial = 0; trial < 64; ++trial) {
        const sc::Mat32 left = sc::Mat32::Random();
        const sc::Mat32 right = sc::Mat32::Random();
        const double weight = trial / 63.;
        const h3::M9 curvature = h3::M9::Random();
        const auto first = h3::worldMap(left, weight);
        const auto second = h3::worldMap(right, 1 - weight);
        const auto product = h3::projectColumns(curvature, left, weight);
        const auto other = h3::projectColumns(curvature, right, 1 - weight);
        assert((product - curvature * first).norm() < 1e-13);
        const h3::Block diagonal = first.transpose() * curvature * first;
        const h3::Block cross = second.transpose() * curvature * first;
        const h3::Block adjacent = second.transpose() * curvature * second;
        assert((h3::projectRows(left, weight, product) - diagonal).norm() < 1e-13);
        assert((h3::projectRows(right, 1 - weight, product) - cross).norm() < 1e-13);
        assert((h3::projectRows<true>(right, 1 - weight, other) - adjacent).norm() < 1e-13);
    }
}

/** @brief 同段点约束、相邻子区间和跨段公共端点均合并，掩码不得串段。 */
void sharedEndpoints() {
    const auto model = h3::Model::fromSeed({{0, 0, 0}, {3, 0, 0}}, 1, .4, 0);
    const sc::Vec3 normal = sc::Vec3::UnitY();
    const std::vector<h3::SupportPlane> cover{
        {0, .5, .5, normal, 4}, {0, 0, .5, normal, 3}, {0, .5, 1, normal, 2, true},
        {0, 0, .5, normal, 5}, {1, 0, 0, normal, 1}, {1, 0, 1, -normal, 6}, {2, 0, 1, normal, 7}};
    h3::GroupBuildMetrics metrics;
    const auto groups = h3::buildSupportGroups(model, cover, metrics);
    assert(metrics.hits == 1 && metrics.misses == 6 && metrics.reuses == 4);
    assert(groups->groups.size() == 13);
    const auto& midpoint = groups->groups.front().supports;
    assert(midpoint.size() == 1 && midpoint.front().bound == 2 && midpoint.front().obstacle);
    const auto& shared = groups->groups[6].supports;
    assert(shared.size() == 2 && shared.back().bound == 1 && !shared.back().obstacle);
    const std::vector<unsigned char> selected{1, 0, 1};
    h3::GroupBuildMetrics subset;
    const auto masked = h3::buildSupportGroups(model, cover, subset, &selected);
    assert(masked->groups.size() == 11 && masked->groups[6].supports.front().bound == 2);
}

/** @brief 检查整棵子树命中、局部相交及有上限的最近实体距离。 */
void indexQueries() {
    std::vector<sc::Vec3> centers;
    std::vector<sc::Sphere> spheres;
    for (int index = 0; index < 257; ++index) {
        centers.push_back(5 * sc::Vec3::Random());
        spheres.push_back({centers.back(), .03 * (index % 11)});
    }
    const auto voxels = sc::ObstacleIndex::fromOccupiedVoxels(centers, .25);
    const sc::ObstacleIndex balls(std::move(spheres));
    const sc::ObstacleIndex empty({});
    for (const auto* map : {&voxels, &balls, &empty}) {
        std::vector<int> actual, expected;
        for (int trial = 0; trial < 64; ++trial) {
            const sc::Vec3 point = 6 * sc::Vec3::Random();
            const double radius = trial == 0 ? 20. : .1 * (trial % 25);
            const sc::Vec3 lower = point.array() - radius;
            const sc::Vec3 upper = point.array() + radius;
            map->query(lower, upper, actual);
            std::sort(actual.begin(), actual.end());
            expected.clear();
            double distance = radius;
            for (int index = 0; index < int(map->obstacles().size()); ++index) {
                const auto& sphere = map->obstacles()[index];
                if ((sphere.center.array() - sphere.radius <= upper.array()).all() &&
                    (sphere.center.array() + sphere.radius >= lower.array()).all()) {
                    expected.push_back(index);
                }
                distance = std::min(distance, map->pointDistance(index, point));
            }
            assert(actual == expected);
            assert(map->nearestDistance(point, radius) == distance);
        }
    }
}

/** @brief 将八次锥系数求值与原三次曲线直接微分的三重积对照。 */
void polynomialProducts() {
    for (int trial = 0; trial < 32; ++trial) {
        cubic::Curve<3, cubic::V9> curve;
        for (auto& control : curve) {
            control.setRandom();
        }
        cubic::Curve<6, sc::Vec3> normals;
        const auto cone = cubic::jacobianCoefficients<3>(curve, &normals);
        for (double position : {0., .13, .5, .89, 1.}) {
            const auto section = cubic::evaluate<3>(curve, position, 1.);
            const sc::Vec3 normal = section.shape.col(0).cross(section.shape.col(1));
            sc::Vec3 expected;
            expected << normal.dot(section.first), section.shape_first.transpose() * normal;
            assert((cubic::value<6>(normals, position) - normal).norm() < 1e-13);
            assert((cubic::value<8>(cone, position) - expected).norm() < 1e-13);
        }
    }
}
/** @brief 阈值等号不能通过；内部系数越界而曲线可证时仍须递归。 */
void certificateLimits() {
    cubic::Curve<8, sc::Vec3> cone;
    cubic::Curve<6, sc::Vec3> normals;
    cone.fill(sc::Vec3::UnitX());
    normals.fill(sc::Vec3::UnitX());
    constexpr double margin = .15;
    constexpr double epsilon = 1e-9;
    cubic::Certificate failed;
    cone.front()[1] = 1 - margin;
    assert(!cubic::diskConeCertificate<8>(cone, epsilon, margin, failed));
    cone.front()[1] = 0;
    cone[4][1] = 1;
    cubic::Certificate refined;
    assert(cubic::diskConeCertificate<8>(cone, epsilon, margin, refined));
    assert(refined.jacobian_depth > 0 && refined.cone_relative_margin > margin);
    assert(!cubic::centerProgressCertificate<3>(cone, normals, 1.));
    assert(cubic::centerProgressCertificate<3>(cone, normals, std::nextafter(1., 0.)));
}
} // namespace

int main() {
    sparseProjection();
    sharedEndpoints();
    indexQueries();
    polynomialProducts();
    certificateLimits();
}
