#include <SmoothUnion/SmoothUnion.hpp>

namespace sc = SmoothUnion;

/**
 * @brief 在独立翻译单元中使用公开头文件生成并审计直段。
 * @return 生成、查询和空地图审计都成功时为真。
 */
bool smoothUnionOdr() {
    const sc::ObstacleMap map({});
    const sc::Bounds world{sc::Vec3::Constant(-5), sc::Vec3::Constant(5)};
    const auto result = sc::Generator().generate({{-1, 0, 0}, {1, 0, 0}}, map, world);
    return result && result.corridor.contains(sc::Vec3::Zero()) &&
           sc::audit(result.corridor, map, world, {});
}
