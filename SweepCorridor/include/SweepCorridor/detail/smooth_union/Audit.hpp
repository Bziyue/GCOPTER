#pragma once

#include "Field.hpp"

namespace SweepCorridor::internal::smooth_union {

/**
 * @brief 独立复核世界框面和所有法向，不依赖生成器的局部框计算。
 * @param cell 已导出的世界单元（米）。
 * @param world 有效世界边界（米）。
 * @param padding 需要认证的总净空（米），非负。
 * @return 框面完整、局部框有序且满足界内净空、所有面有效时为真。
 */
inline bool auditBox(const SmoothUnionCell& cell, const Bounds& world, long double padding) {
    constexpr double unit_tolerance = 1e-12;
    if (cell.faces.size() < box_faces || !cell.lower.allFinite() || !cell.upper.allFinite() ||
        (cell.lower.array() >= cell.upper.array()).any()) {
        return false;
    }
    for (int axis = 0; axis < cell.lower.size(); ++axis) {
        const auto& positive = cell.faces[2 * axis];
        const auto& negative = cell.faces[2 * axis + 1];
        if (positive.normal != Vec3::Unit(axis) || positive.bound != cell.upper[axis] ||
            negative.normal != -Vec3::Unit(axis) || negative.bound != -cell.lower[axis] ||
            static_cast<long double>(cell.lower[axis]) - world.lower[axis] < padding ||
            static_cast<long double>(world.upper[axis]) - cell.upper[axis] < padding) {
            return false;
        }
    }
    for (const auto& face : cell.faces) {
        if (!face.normal.allFinite() || !std::isfinite(face.bound) ||
            std::abs(face.normal.norm() - 1) > unit_tolerance) {
            return false;
        }
    }
    return true;
}

/**
 * @brief 用原始实体最小投影寻找能单独隔开整个障碍的面。
 * @param cell 已通过框面复核的单元。
 * @param obstacle 原始球或体素外接球，坐标和半径以米计。
 * @param half 体素半边长（米），零表示球或点。
 * @param padding 要求的实体净空（米）。
 * @return 存在同一面满足完整实体净空时为真，不拼接不同面的角点见证。
 */
inline bool separated(const SmoothUnionCell& cell, const Sphere& obstacle, long double half,
                      long double padding) {
    const auto center = obstacle.center.cast<long double>().eval();
    for (const auto& face : cell.faces) {
        const auto normal = face.normal.cast<long double>().eval();
        const long double length = normal.norm();
        long double projection = 0;
        if (half > 0) {
            // 每轴取投影较小的端点，组合即八角中最不利的同一个角点。

            for (int axis = 0; axis < normal.size(); ++axis) {
                const long double corner = center[axis] - std::copysign(half, normal[axis]);
                projection += normal[axis] * corner;
            }
        } else {
            projection = normal.dot(center) - obstacle.radius * length;
        }
        if (projection - face.bound >= padding * length) {
            return true;
        }
    }
    return false;
}

} // namespace SweepCorridor::internal::smooth_union

namespace SweepCorridor {

/**
 * @brief 从导出几何和原始地图独立审计连续并集的障碍及世界界净空。
 * @param corridor 非空只读走廊；不使用构造时的候选、见证或平滑场采样。
 * @param map 与走廊同世界坐标系的原始体素、点或球索引。
 * @param bounds 有限世界边界（米）。
 * @param options 有效配置，按机体、安全及证书三项之和（米）审计，不计生成时限。
 * @return 所有单元均通过时为真；非法输入、框面缺失或任一实体无同面见证时为假。
 */
inline bool auditSmoothUnion(const SmoothUnionCorridor& corridor, const ObstacleIndex& map,
                             const Bounds& bounds, const SmoothUnionOptions& options) {
    if (corridor.empty() || !options.isValid() || !bounds.lower.allFinite() || !bounds.upper.allFinite() ||
        (bounds.lower.array() >= bounds.upper.array()).any()) {
        return false;
    }
    const long double padding = static_cast<long double>(options.robot_radius) + options.safety_margin +
                                options.certificate_margin;
    const Vec3 pad = Vec3::Constant(std::nextafter(static_cast<double>(padding),
                                                   internal::smooth_union::infinity));

    // 重新从导出框发起宽相；未命中者至少被一个轴向框面完整隔开。

    std::vector<int> ids;
    for (const auto& cell : corridor.cells()) {
        if (!internal::smooth_union::auditBox(cell, bounds, padding)) {
            return false;
        }
        map.query(cell.lower - pad, cell.upper + pad, ids);
        for (int id : ids) {
            if (!internal::smooth_union::separated(cell, map.obstacles()[id], map.voxelHalfWidth(), padding)) {
                return false;
            }
        }
    }
    return true;
}

} // namespace SweepCorridor
