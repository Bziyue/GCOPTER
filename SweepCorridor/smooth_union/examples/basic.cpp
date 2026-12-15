#include <SmoothUnion/SmoothUnion.hpp>
#include <iostream>

/** @brief 构造带悬垂体素的折角走廊，查询同框外侧的自由点。 @return 生成及审计成功时返回零。 */
int main() {
    using namespace SmoothUnion;
    const auto map = ObstacleMap::fromOccupiedVoxels({{-1.5, -2.5, 0.5}}, 0.25);
    const Bounds world{{-10, -10, -1}, {10, 10, 3}};
    const std::vector<Vec3> seed{{-2, 0, 0}, {2, 0, 0}, {2, 3, 0}};
    const Options options;
    const auto result = Generator(options).generate(seed, map, world);
    if (!result) {
        std::cerr << statusName(result.status) << " " << result.message << '\n';
        return 1;
    }
    if (!audit(result.corridor, map, world, options)) {
        return 2;
    }
    const auto jet = result.corridor.query({-2, -3, 0});
    std::cout << "field = " << jet.value << ", gradient = " << jet.gradient.transpose() << '\n';
    SplineTrajectory::BoundaryConditions<3> boundary;
    boundary.start_velocity = {0.5, 0, 0};
    SplineInitOptions init;
    init.nominal_speed = 3.0;
    init.safety_margin = 0.02;
    const auto initial = initializeSpline<5>(result.corridor, boundary, init);
    if (!initial) {
        std::cerr << statusName(initial.status) << " " << initial.message << '\n';
        return 3;
    }
    std::cout << "segments = " << initial.spline.numSegments() << ", duration = "
              << initial.spline.duration() << " s, sampled max phi = " << initial.max_phi
              << " m, certified upper bound = " << initial.max_phi_bound << " m\n";
    if (!initial.feasible) {
        std::cerr << initial.message << '\n';
        return 4;
    }
    // 优化器修改样条后可以独立重新认证。这里用另一种基函数交叉验证。
    SplineHullCertOptions proof;
    proof.safety_margin = init.safety_margin;
    proof.basis = SplineTrajectory::ConvexHullBasis::MINVO;
    const auto cert = certifySplineHull(result.corridor, initial.spline, proof);
    if (!cert) {
        std::cerr << cert.message << '\n';
        return 5;
    }
    std::cout << "MINVO leaves = " << cert.pieces.size() << ", depth = " << cert.max_subdivision_depth << '\n';
    return 0;
}
