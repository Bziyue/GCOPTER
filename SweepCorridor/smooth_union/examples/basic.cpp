#include <SmoothUnion/SmoothUnion.hpp>
#include <iostream>

/** @brief 由折角主单元生成五阶初值并独立认证。 @return 审计与连续认证均成功返回零，否则返回失败阶段编号。 */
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

    // 首尾位置来自主单元保护弦，只需指定边界导数与修复预算。

    SplineTrajectory::BoundaryConditions<3> boundary;
    boundary.start.v = {0.5, 0, 0};
    SplineInitOptions init;
    init.nominal_speed = 3.0;
    init.max_pullback_steps = 6;
    init.pullback_depth = 2;
    init.pullback_step = 0.4;
    init.safety_margin = 0.02;
    const auto initial = initializeSpline<5>(result.corridor, boundary, init);
    if (!initial) {
        std::cerr << statusName(initial.status) << " " << initial.message << '\n';
        return 3;
    }
    std::cout << "primary cells = " << result.corridor.primaryCellCount()
              << ", pullback steps = " << initial.pullback_steps
              << ", refinement rounds = " << initial.refinement_rounds << '\n';
    std::cout << "segments = " << initial.spline.numSegments() << ", duration = "
              << initial.spline.duration() << " s, sampled max phi = " << initial.max_phi
              << " m, certified upper bound = " << initial.max_phi_bound << " m\n";
    if (!initial.feasible) {
        std::cerr << initial.message << '\n';
        return 4;
    }

    // 优化器修改样条后可以独立重新认证。这里复核分段多项式的连续上界。

    SplineHullCertOptions proof;
    proof.safety_margin = init.safety_margin;
    const auto cert = certifySplineHull(result.corridor, initial.spline, proof);
    if (!cert) {
        std::cerr << cert.message << '\n';
        return 5;
    }
    std::cout << "Bezier leaves = " << cert.pieces.size() << ", depth = " << cert.max_subdivision_depth << '\n';
    return 0;
}
