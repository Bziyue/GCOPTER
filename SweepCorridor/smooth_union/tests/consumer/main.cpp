#include <SmoothUnion/SmoothUnion.hpp>
#include <SplineTrajectory/SplineConvexHull.hpp>

/** @brief 只通过安装目标创建原始球地图并查询走廊。 @return 安装头和接口可用时返回零。 */
int main() {
    using namespace SmoothUnion;
    const auto map = ObstacleMap::fromSpheres({{{0, 2, 0}, 0.5}});
    const Bounds bounds{Vec3::Constant(-5), Vec3::Constant(5)};
    const auto result = Generator().generate({{-2, 0, 0}, {2, 0, 0}}, map, bounds);
    if (!result || !audit(result.corridor, map, bounds, {}) || !result.corridor.contains(Vec3::Zero())) {
        return 1;
    }
    const auto initial = initializeSpline<5>(result.corridor);
    if (!initial || !initial.feasible || !initial.spline.isValid()) {
        return 2;
    }
    SplineHullCertOptions options;
    options.basis = SplineTrajectory::ConvexHullBasis::MINVO;
    const auto cert = certifySplineHull(result.corridor, initial.spline.polynomial(), options);
    return cert && cert.polytope_certified && cert.field_certified ? 0 : 3;
}
