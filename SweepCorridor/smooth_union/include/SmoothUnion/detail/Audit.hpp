#pragma once

#include "Field.hpp"
#include "ObstacleMap.hpp"

namespace SmoothUnion::detail {

/**
 * @brief 按绝对值降序用 FastTwoSum 取加法残差，仅在向下舍入时向上补一格。
 * @param a 第一个有限加数（米）。
 * @param b 第二个有限加数（米）。
 * @return 和的保守上界（米），精确可表示的和保持不变。
 */
inline long double upperSum(long double a, long double b) {
    if (std::abs(a) < std::abs(b)) {
        std::swap(a, b);
    }
    const long double sum = a + b;
    return b > sum - a ? std::nextafter(sum, std::numeric_limits<long double>::infinity()) : sum;
}

/** @brief 累加三项净空。 @param options 有效生成参数。 @return 所需净空上界（米）。 */
inline long double requiredPadding(const Options& options) {
    return upperSum(upperSum(options.robot_radius, options.safety_margin), options.certificate_margin);
}

/** @brief 扣除实体支撑半宽和净空后的截距上限，以及投影计算的绝对误差界（米）。 */
struct Projection {
    static constexpr long double roundoff = 16 * std::numeric_limits<long double>::epsilon();
    long double limit;
    long double error;

    /**
     * @brief 计入截距相减的误差，拒绝落入抵消误差带的证书。
     * @param bound 导出的世界面截距（米）。
     * @return 净空余量的保守下界严格为正时为真。
     */
    bool separates(double bound) const {
        return limit - bound > error + roundoff * std::abs(bound);
    }
};

/**
 * @brief 按各乘积绝对值之和估计点积、法向长度、支撑投影和相减的舍入误差。
 * @param normal 世界面外法向。
 * @param obstacle 原始球或体素外接球（米）。
 * @param half 体素半边长（米），球和点为零。
 * @param padding 实体要求的净空（米）。
 * @return 最小投影扣除净空后的截距上限及其误差界。
 */
inline Projection projectionLimit(const Vec3& normal, const Sphere& obstacle, long double half,
                                  long double padding) {
    const auto precise = normal.cast<long double>().eval();
    const auto products = precise.cwiseProduct(obstacle.center.cast<long double>()).eval();
    const long double length = precise.norm();
    const long double extent = half > 0 ? half * precise.cwiseAbs().sum() : obstacle.radius * length;
    const long double clearance = padding * length;
    const long double scale = products.cwiseAbs().sum() + extent + clearance;
    return {products.sum() - extent - clearance, Projection::roundoff * scale};
}

/**
 * @brief 独立复核世界框面和所有法向，不依赖生成器的局部框计算。
 * @param cell 已导出的世界单元（米）。
 * @param world 有效世界边界（米）。
 * @param padding 需要认证的总净空（米），非负。
 * @return 框面完整、局部框有序且满足界内净空、所有面有效时为真。
 */
inline bool auditBox(const Cell& cell, const Bounds& world, long double padding) {
    constexpr double unit_tolerance = 1e-12;
    if (cell.faceCount() < box_faces || !cell.lower.allFinite() || !cell.upper.allFinite() ||
        (cell.lower.array() >= cell.upper.array()).any()) {
        return false;
    }
    for (int axis = 0; axis < cell.lower.size(); ++axis) {
        const auto& positive = cell.face(2 * axis);
        const auto& negative = cell.face(2 * axis + 1);
        if (positive.normal != Vec3::Unit(axis) || positive.bound != cell.upper[axis] ||
            negative.normal != -Vec3::Unit(axis) || negative.bound != -cell.lower[axis] ||
            !(-upperSum(world.lower[axis], -cell.lower[axis]) >= padding) ||
            !(-upperSum(cell.upper[axis], -world.upper[axis]) >= padding)) {
            return false;
        }
    }
    for (std::size_t index = 0; index < cell.faceCount(); ++index) {
        const auto face = cell.face(index);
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
inline bool separated(const Cell& cell, const Sphere& obstacle, long double half,
                      long double padding) {
    for (std::size_t index = 0; index < cell.faceCount(); ++index) {
        const auto face = cell.face(index);
        if (projectionLimit(face.normal, obstacle, half, padding).separates(face.bound)) {
            return true;
        }
    }
    return false;
}

} // namespace SmoothUnion::detail

namespace SmoothUnion {

/**
 * @brief 从导出几何和原始地图独立审计连续并集的障碍及世界界净空。
 * @param corridor 非空只读走廊；不使用构造时的候选、见证或平滑场采样。
 * @param map 与走廊同世界坐标系的原始体素、点或球索引。
 * @param bounds 有限世界边界（米）。
 * @param options 有效配置，按机体、安全及证书三项之和（米）审计，不计生成时限。
 * @return 所有单元均通过时为真；非法输入、框面缺失或任一实体无同面见证时为假。
 */
inline bool audit(const Corridor& corridor, const ObstacleMap& map,
                  const Bounds& bounds, const Options& options) {
    if (corridor.empty() || !options.isValid() || !bounds.lower.allFinite() || !bounds.upper.allFinite() ||
        (bounds.lower.array() >= bounds.upper.array()).any()) {
        return false;
    }
    const long double padding = detail::requiredPadding(options);
    if (!std::isfinite(padding)) {
        return false;
    }

    // 重新从导出框发起宽相；未命中者至少被一个轴向框面完整隔开。

    for (const auto& cell : corridor.cells()) {
        if (!detail::auditBox(cell, bounds, padding)) {
            return false;
        }
        const auto check = [&](const ObstacleMap::Packet& packet, const Vec3&, const Vec3&) {
            for (int id = packet.begin; id < packet.end; ++id) {
                if (!detail::separated(cell, map.obstacles()[id], map.voxelHalfWidth(), padding)) {
                    return false;
                }
            }
            return true;
        };
        if (!map.visitPackets(cell.lower, cell.upper, static_cast<double>(padding), check)) {
            return false;
        }
    }
    return true;
}

} // namespace SmoothUnion
