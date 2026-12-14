#include <SweepCorridor/InverseQuery.hpp>
#include <iostream>

/** 生成 H3 走廊，复核证书并查询同一截面上的点。 */
int main() {
    namespace sc = SweepCorridor;
    const auto map = sc::ObstacleIndex::fromOccupiedVoxels({{0, 2, 0}}, .25);
    const sc::Bounds bounds{sc::Vec3::Constant(-10), sc::Vec3::Constant(10)};
    const std::vector<sc::Vec3> seed{{-3, 0, 0}, {0, .5, 0}, {3, 1, 0}};
    const auto result = sc::Generator().generate(seed, map, bounds);
    if (!result) {
        std::cerr << sc::statusName(result.status) << ": " << result.message << '\n';
        return 1;
    }
    if (!sc::certify(result.corridor, result.support_planes).safe())
        return 2;

    sc::Query query(result.corridor);
    sc::InverseQuery inverse(result.corridor);
    const auto point = query.section(.5).point({.2, .3});
    const auto constraint = query.evaluate(.5, point);
    const auto location = inverse(point, .5);
    std::cout << "H3 spans=" << result.corridor.pieces()
              << ", joint steps=" << result.metrics.joint_steps
              << ", q=" << constraint.value << ", plane=" << constraint.plane_residual
              << ", u=" << location.u << '\n';
    return location.valid ? 0 : 3;
}
