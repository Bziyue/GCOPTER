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
    return 0;
}
