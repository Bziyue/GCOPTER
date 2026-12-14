#pragma once

#include "Audit.hpp"
#include "../Runtime.hpp"
#include <Eigen/Geometry>

namespace SweepCorridor::internal::smooth_union {

using cubic::Deadline;

/** @brief 中断一次构造的状态和静态诊断，由公开生成入口统一转换为失败结果。 */
struct Failure {
    Status status;
    const char* message;
};

/** @brief 单次构造的只读场景与独占时限；所有距离和世界坐标均以米计。 */
struct Scene {
    const ObstacleIndex& map;
    const SmoothUnionOptions& options;
    Deadline& deadline;
    long double padding; ///< 含证书和浮点保护量的分离净空（米）。
};

/** @brief 尚无同面见证的原始实体；按中心到保护段距离平方（平方米）排序。 */
struct Candidate {
    Vec3 center;
    double cost;
    int id;
};

/**
 * @brief 查询可能侵入局部框的实体，框面已隔开的候选无须再切面。
 * @param scene 借用的有效地图与生成预算。
 * @param cell 具有有序世界框（米）的单元。
 * @return 可供同框多个视点复用的原始编号；无候选时为空，超时抛出异常。
 */
inline std::vector<int> candidates(const Scene& scene, const SmoothUnionCell& cell) {
    std::vector<int> ids;
    const Vec3 pad = Vec3::Constant(std::nextafter(static_cast<double>(scene.padding), infinity));
    scene.map.query(cell.lower - pad, cell.upper + pad, ids);
    scene.deadline.check();

    // 宽相的体素外接球仅用于查全；轴向半宽必须取实体半边长。

    constexpr double fast_roundoff = 16 * std::numeric_limits<double>::epsilon();
    const double half = scene.map.voxelHalfWidth();
    const double padding_upper = std::nextafter(static_cast<double>(scene.padding), infinity);
    const Vec3 box_scale = cell.lower.cwiseAbs().cwiseMax(cell.upper.cwiseAbs());
    ids.erase(std::remove_if(ids.begin(), ids.end(), [&](int id) {
        scene.deadline.obstacle();
        const auto& obstacle = scene.map.obstacles()[id];
        const double extent = half > 0 ? half : obstacle.radius;
        const double reach = extent + padding_upper;
        for (int axis = 0; axis < cell.lower.size(); ++axis) {
            const double center = obstacle.center[axis];
            const double scale = std::abs(center) + box_scale[axis] + reach;
            if (std::max(cell.lower[axis] - center, center - cell.upper[axis]) - reach >
                fast_roundoff * scale) {
                return true;
            }
        }
        return false;
    }), ids.end());
    return ids;
}

/**
 * @brief 求闭线段到轴对齐实心立方体的最近点差向量，方向由段指向体素。
 * @param offset 体素中心减保护段起点（世界米）。
 * @param edge 保护段终点减起点（世界米），允许为零。
 * @param half 正的体素半边长（米）。
 * @return 世界分离向量（米）；相交时为零，不对退化段做除法。
 */
inline Vec3 voxelSeparation(const Vec3& offset, const Vec3& edge, double half) {
    const auto residual = [half](const Vec3& delta) -> Vec3 {
        return delta - delta.cwiseMin(half).cwiseMax(-half);
    };
    const Vec3 first = residual(offset);
    if (first.dot(edge) <= 0) {
        return first;
    }
    const Vec3 last = residual(offset - edge);
    if (last.dot(edge) >= 0) {
        return last;
    }

    // 三轴各有两个钳位断点，加上首尾；每个区间距离平方都是二次式。

    constexpr std::size_t knot_count = 2 * Vec3::RowsAtCompileTime + 2;
    std::array<double, knot_count> knots;
    knots.fill(1);
    knots.front() = 0;
    std::size_t count = 1;
    for (int axis = 0; axis < edge.size(); ++axis) {
        if (edge[axis] == 0) {
            continue;
        }
        for (double side : {-half, half}) {
            const double time = (offset[axis] - side) / edge[axis];
            if (time > 0 && time < 1) {
                knots[count++] = time;
            }
        }
    }
    std::sort(knots.begin(), knots.end());

    // 导数单调，首个包含极小值的区间给出全局最近点。

    for (std::size_t index = 1; index <= count; ++index) {
        const double mid = (knots[index - 1] + knots[index]) / 2;
        const Vec3 delta = residual(offset - mid * edge);
        Vec3 slope = edge;
        for (int axis = 0; axis < edge.size(); ++axis) {
            if (delta[axis] == 0) {
                slope[axis] = 0;
            }
        }
        const double speed = slope.squaredNorm();
        if (speed == 0) {
            return delta;
        }
        const double time = mid + delta.dot(slope) / speed;
        if (time <= knots[index]) {
            return residual(offset - std::max(knots[index - 1], time) * edge);
        }
    }
    return last;
}

/**
 * @brief 由一个保护段或视点和原始实体生成分离半空间。
 * @param scene 当前世界地图及所需净空（米）。
 * @param cell 待保护的世界线段（米），可退化为点。
 * @param obstacle 当前选中的实体，编号须属于该地图。
 * @return 含整个保护段的单位法向面；净空不足或数值异常时中断构造。
 */
inline SmoothUnionFace separatingFace(const Scene& scene, const SmoothUnionCell& cell,
                                      const Candidate& obstacle) {
    const Vec3 offset = obstacle.center - cell.first;
    const Vec3 edge = cell.last - cell.first;
    const double half = scene.map.voxelHalfWidth();
    Vec3 separation = offset;
    if (half > 0) {
        separation = voxelSeparation(offset, edge, half);
    } else if (edge.squaredNorm() > 0) {
        const double fraction = std::clamp(offset.dot(edge) / edge.squaredNorm(), 0.0, 1.0);
        separation = offset - fraction * edge;
    }
    const double distance = separation.norm();
    if (!(distance > 0) || !std::isfinite(distance)) {
        throw Failure{Status::InsufficientClearance, "no separating direction"};
    }

    // 体素用半边长乘法向一范数，球用自身半径；不使用体素的外接球半径。

    const Vec3 normal = separation / distance;
    const auto projection = projectionLimit(normal, scene.map.obstacles()[obstacle.id], half, scene.padding);
    const long double bound = projection.limit - 4 * projection.error;
    const SmoothUnionFace face{normal, std::nextafter(static_cast<double>(bound), -infinity)};
    constexpr double minimum_slack = 1e-7;
    if (!std::isfinite(face.bound) || !projection.separates(face.bound) ||
        !(std::max(face.signedDistance(cell.first), face.signedDistance(cell.last)) < -minimum_slack)) {
        throw Failure{Status::InsufficientClearance, "separating face cuts protected segment"};
    }
    return face;
}

/**
 * @brief 在固定局部框中逐面裁剪，直至每个候选均有同面分离证书。
 * @param scene 本次生成的地图、参数及截止时间。
 * @param ids 与该框对应的完整候选编号，可为空。
 * @param[in,out] cell 已填入世界框和保护段（米）的新单元，面列表须为空。
 * @param[in,out] active 独占的临时候选缓冲，内容将被覆盖。
 * @return 无返回值；超时、容量、数值或分离失败时抛出异常，不发布部分单元。
 */
inline void inflate(const Scene& scene, const std::vector<int>& ids, SmoothUnionCell& cell,
                    std::vector<Candidate>& active) {
    scene.deadline.check();
    for (int axis = 0; axis < cell.lower.size(); ++axis) {
        cell.faces.push_back({Vec3::Unit(axis), cell.upper[axis]});
        cell.faces.push_back({-Vec3::Unit(axis), -cell.lower[axis]});
    }

    // 按中心到闭段的距离选面，零长度时直接使用到视点的距离。

    active.clear();
    active.reserve(ids.size());
    const Vec3 edge = cell.last - cell.first;
    const double length_squared = edge.squaredNorm();
    const double inverse = length_squared > 0 ? 1 / length_squared : 0;
    for (int id : ids) {
        scene.deadline.obstacle();
        const Vec3& center = scene.map.obstacles()[id].center;
        const Vec3 offset = center - cell.first;
        const double fraction = std::clamp(offset.dot(edge) * inverse, 0.0, 1.0);
        active.push_back({center, (offset - fraction * edge).squaredNorm(), id});
    }

    // 仅移除由本面完整隔开的实体；先走双精度误差带快判，近边界时回退长双精度复核。

    constexpr double fast_roundoff = 64 * std::numeric_limits<double>::epsilon();
    const double half_double = scene.map.voxelHalfWidth();
    const long double half = half_double;
    const bool voxels = half_double > 0;
    const double padding_double = static_cast<double>(scene.padding);
    while (!active.empty()) {
        scene.deadline.check();
        if (cell.faces.size() >= scene.options.max_faces_per_cell) {
            throw Failure{Status::Capacity, "face capacity exceeded"};
        }
        const auto nearest = std::min_element(active.begin(), active.end(),
            [&](const Candidate& left, const Candidate& right) {
                scene.deadline.obstacle();
                return left.cost < right.cost;
            });
        const auto face = separatingFace(scene, cell, *nearest);
        const Vec3 abs_normal = face.normal.cwiseAbs();
        const double abs_bound = std::abs(face.bound);
        const double voxel_extent = voxels ? half_double * abs_normal.sum() : 0.0;
        const auto remaining = std::remove_if(active.begin(), active.end(), [&](const Candidate& item) {
            scene.deadline.obstacle();
            const double support = voxels ? voxel_extent : scene.map.obstacles()[item.id].radius;
            const double margin = face.normal.dot(item.center) - face.bound - support - padding_double;
            const double band = fast_roundoff *
                                (abs_normal.dot(item.center.cwiseAbs()) + abs_bound + support + padding_double);
            if (margin > band) {
                return true;
            }
            if (margin < -band) {
                return false;
            }
            const auto& obstacle = scene.map.obstacles()[item.id];
            return projectionLimit(face.normal, obstacle, half, scene.padding).separates(face.bound);
        });
        if (remaining == active.end()) {
            throw Failure{Status::NumericalFailure, "separating plane made no progress"};
        }
        active.erase(remaining, active.end());
        cell.faces.push_back(face);
    }
}

} // namespace SweepCorridor::internal::smooth_union
