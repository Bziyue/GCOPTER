#include <iostream>
#include <stdexcept>

#include "gcopter/direct_search_map.hpp"
#include "gcopter/sfc_gen.hpp"
using namespace SweepCorridor;
using namespace gcopter::direct;
void require(bool x, const char* why) {
  if (!x) throw std::runtime_error(why);
}
/** @brief 自动上限无效或局部推进停滞时应拒绝请求并保留原配置。 */
void checkLocalLimits() {
    const Bounds bounds{Vec3::Constant(-2), Vec3::Constant(2)};
    const std::vector<Vec3> seed{{0, 0, 0}, {.01, 0, 0}};
    Options options;
    options.local_range = .001;
    require(options.isValid(), "initial limits valid");
    require(!configureLocalLimits(seed, bounds, options), "automatic radius below minimum");
    require(options.max_radius == 1.5 && options.max_offset == 1.5, "rejected limits not committed");
    options.local_range = 1;
    require(configureLocalLimits(seed, bounds, options) && options.isValid(), "valid automatic limits");
    options.local_progress = 1e-6;
    require(!configureLocalLimits({{0, 0, 0}, {1, 0, 0}}, bounds, options), "too many local boxes");
    require(!configureLocalLimits({{1e16, 0, 0}, {1e16 + 2, 0, 0}}, bounds, options), "stalled split");
}

/** @brief 验证演示配置、搜索边碰撞和精确路径。 */
int main() {
  try {
    checkLocalLimits();
    ompl::RNG::setSeed(23);
    Bounds bounds{Vec3(-2, -2, -2), Vec3(2, 2, 2)};
    ObstacleIndex obstacles({{Vec3::Zero(), .3}});
    SearchMap map(obstacles, bounds, .1);
    require(!map.query({-1, 0, 0}) && !map.query({1, 0, 0}), "endpoints free");
    require(!map.segmentFree({-1, 0, 0}, {1, 0, 0}),
            "continuous edge catches between-endpoint obstacle");
    const auto voxels=ObstacleIndex::fromOccupiedVoxels({Vec3::Zero()},.25);
    const ObstacleIndex enclosing(voxels.obstacles());
    const Vec3 left(-1,.42,0),right(1,.42,0);
    require(SearchMap(voxels,bounds,.25).segmentFree(left,right),"clear solid-voxel edge");
    require(!SearchMap(enclosing,bounds,.25).segmentFree(left,right),"enclosing sphere obstructs edge");
    require(!SearchMap(voxels,bounds,.25).segmentFree({-1,.375,0},{1,.375,0}),"closed voxel contact");
    std::vector<Vec3> path;
    int checks = 0;
    double cost = sfc_gen::planPath(
        Vec3(-1, 0, 0), Vec3(1, 0, 0), bounds.lower, bounds.upper, &map, .2,
        path,
        [&](const Vec3& a, const Vec3& b) {
          ++checks;
          return map.segmentFree(a, b);
        },
        .6);
    require(std::isfinite(cost) && path.size() > 2 && checks > 0,
            "original RRTstar exact detour");
    require((path.front() - Vec3(-1, 0, 0)).norm() < 1e-9 &&
                (path.back() - Vec3(1, 0, 0)).norm() < 1e-9,
            "exact endpoints");
    for (std::size_t k = 1; k < path.size(); ++k)
      require(map.segmentFree(path[k - 1], path[k]),
              "all search edges solid-free");
    Bounds narrow{Vec3(-2, -.4, -.4), Vec3(2, .4, .4)};
    ObstacleIndex wall({{Vec3::Zero(), .7}});
    SearchMap blocked(wall, narrow, .05);
    cost = sfc_gen::planPath(
        Vec3(-1.5, 0, 0), Vec3(1.5, 0, 0), narrow.lower, narrow.upper, &blocked,
        .03, path,
        [&](const Vec3& a, const Vec3& b) { return blocked.segmentFree(a, b); },
        .4);
    require(!std::isfinite(cost) && path.empty(),
            "approximate solution rejected and previous path cleared");
    std::cout << "PASS: original RRTstar, solid edges, exact endpoints, "
                 "approximate rejection\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
