#pragma once

#include "../ObstacleIndex.hpp"
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace SweepCorridor {

using Vec3 = internal::Vec3;
using Sphere = internal::Sphere;
using Bounds = internal::Bounds;
using ObstacleIndex = internal::ObstacleIndex;
using Status = internal::Status;
using internal::statusName;

namespace internal::smooth_union {
inline constexpr std::size_t box_faces = 2 * Vec3::RowsAtCompileTime;
}

/** @brief 世界坐标下的平滑并集生成参数；容量含辅助单元及每体六个框面。 */
struct SmoothUnionOptions {
    double robot_radius = 0.2;        ///< 机体球半径（米）。
    double safety_margin = 0.05;      ///< 额外安全距离（米）。
    double certificate_margin = 0.002; ///< 分离证书附加净空（米）。
    double local_range = 3.0;         ///< 保护段各侧名义视野（米），大于一米时另外补偿圆角损失。
    double local_progress = 7.0;      ///< 单个主单元保护段长度上限（米）。
    double budget_ms = 1000.0;        ///< 单次生成的时间预算（毫秒）。
    int explore_rays = 4;             ///< 每段横向射线数，零关闭全部辅助探索。
    std::size_t max_cells = 512;      ///< 主辅单元总数上限。
    std::size_t max_faces_per_cell = 512; ///< 每个单元的半空间数上限。

    /**
     * @brief 检查参数、总净空和计数范围，不依赖地图或种子。
     * @return 长度和预算为正、净空非负且有限、编号与附加两条轴向射线不溢出时为真。
     */
    bool isValid() const {
        for (double positive : {local_range, local_progress, budget_ms}) {
            if (!std::isfinite(positive) || positive <= 0) {
                return false;
            }
        }
        for (double margin : {robot_radius, safety_margin, certificate_margin}) {
            if (!std::isfinite(margin) || margin < 0) {
                return false;
            }
        }

        // 见证编号为 int，临时存储按实际数量增长，不按配置上限预分配。

        constexpr int index_limit = std::numeric_limits<int>::max();
        constexpr int axial_rays = 2;
        return std::isfinite(robot_radius + safety_margin + certificate_margin) &&
               explore_rays >= 0 && explore_rays <= index_limit - axial_rays &&
               max_cells > 0 && max_cells <= index_limit &&
               max_faces_per_cell >= internal::smooth_union::box_faces && max_faces_per_cell <= index_limit;
    }
};

/** @brief 世界坐标标量场的一阶微分；值以米计但不等于欧氏距离，梯度无量纲。 */
struct FieldJet {
    double value = 0;
    Vec3 gradient = Vec3::Zero();
};

/** @brief 世界半空间 normal·x ≤ bound；生成器输出单位外法向，截距以米计。 */
struct SmoothUnionFace {
    Vec3 normal = Vec3::Zero();
    double bound = 0;

    /**
     * @brief 计算有向平面距离，不执行法向归一化。
     * @param point 有限世界坐标（米）。
     * @return 单位法向下的距离（米），半空间内非正。
     */
    double signedDistance(const Vec3& point) const {
        return normal.x() * point.x() + (normal.y() * point.y() + normal.z() * point.z()) - bound;
    }
};

/** @brief 原始障碍认证凸体；前六面依次为世界各轴的正、负框面。 */
struct SmoothUnionCell {
    Vec3 lower = Vec3::Zero(); ///< 局部框下角（米）。
    Vec3 upper = Vec3::Zero(); ///< 局部框上角（米）。
    Vec3 first = Vec3::Zero(); ///< 保护段起点（米）。
    Vec3 last = Vec3::Zero();  ///< 保护段终点（米）；辅助单元两端均为视点。
    std::vector<SmoothUnionFace> faces;
    double face_width = 0;     ///< 面最大值的紧支撑带宽（米）。
    bool is_primary = false;
    double cap_width = 0;      ///< 同框共用的六面圆角封顶带宽（米）。
    double protected_slack = std::numeric_limits<double>::infinity(); ///< 中间种子顶点的封顶后余量（米）。

    /**
     * @brief 利用六个框面计算单元场的保守下界。
     * @param point 有限世界坐标（米）。
     * @return 框面最大有向距离（米）；对有完整框面的单元不大于平滑最大值。
     */
    double lowerBound(const Vec3& point) const {
        return (lower - point).cwiseMax(point - upper).maxCoeff();
    }
};

/** @brief 单次生成的计时和成功导出的几何规模；失败时仅保留耗时。 */
struct SmoothUnionMetrics {
    double total_ms = 0; ///< 含预检的生成时间（毫秒），不含独立审计。
    std::size_t main_cells = 0;
    std::size_t auxiliary_cells = 0;
    std::size_t total_faces = 0;
    double blend_width = 0; ///< 单元间融合带宽（米）。
    std::size_t max_cell_faces = 0;
};

} // namespace SweepCorridor
