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

/** @brief 按地图空间顺序分包；每个包围盒只包中心，不含实体半宽。 */
struct Candidates {
    static constexpr std::size_t packet_size = 24;
    std::vector<int> ids;
    std::vector<Bounds> packets;
};

/** @brief 每个视点独占的活动包；距离下界只用于选面次序，不能据此丢弃障碍。 */
struct Packet {
    std::size_t index;
    double lower;
    std::size_t checked = box_faces;
    std::size_t count = 0;
};

/** @brief 同框多次裁剪复用存储，编号按包原地压缩，保持同距离时的地图顺序。 */
struct Workspace {
    std::vector<Packet> active;
    std::vector<int> remaining;
};

/**
 * @brief 查询可能侵入局部框的实体，框面已隔开的候选无须再切面。
 * @param scene 借用的有效地图与生成预算。
 * @param cell 具有有序世界框（米）的单元。
 * @return 可供同框多个视点复用的原始编号；无候选时为空，超时抛出异常。
 */
inline Candidates candidates(const Scene& scene, const SmoothUnionCell& cell) {
    Candidates result;
    auto& ids = result.ids;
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
    result.packets.reserve((ids.size() + Candidates::packet_size - 1) / Candidates::packet_size);
    for (std::size_t begin = 0; begin < ids.size(); begin += Candidates::packet_size) {
        const Vec3& first = scene.map.obstacles()[ids[begin]].center;
        Bounds box{first, first};
        const auto end = std::min(begin + Candidates::packet_size, ids.size());
        for (std::size_t index = begin + 1; index < end; ++index) {
            scene.deadline.obstacle();
            const auto& center = scene.map.obstacles()[ids[index]].center;
            box.lower = box.lower.cwiseMin(center);
            box.upper = box.upper.cwiseMax(center);
        }
        result.packets.push_back(box);
    }
    return result;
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
 * @param obstacle 当前选中的地图实体。
 * @return 含整个保护段的单位法向面；净空不足或数值异常时中断构造。
 */
inline SmoothUnionFace separatingFace(const Scene& scene, const SmoothUnionCell& cell,
                                      const Sphere& obstacle) {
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
    const auto projection = projectionLimit(normal, obstacle, half, scene.padding);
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
 * @param input 与该框对应的完整候选包，可为空。
 * @param[in,out] cell 已填入世界框和保护段（米）的新单元，面列表须为空。
 * @param[in,out] work 独占的临时候选缓冲，内容将被覆盖。
 * @return 无返回值；超时、容量、数值或分离失败时抛出异常，不发布部分单元。
 */
inline void inflate(const Scene& scene, const Candidates& input, SmoothUnionCell& cell, Workspace& work) {
    scene.deadline.check();
    cell.faces.reserve(input.ids.empty() ? box_faces : 16);
    for (int axis = 0; axis < cell.lower.size(); ++axis) {
        cell.faces.push_back({Vec3::Unit(axis), cell.upper[axis]});
        cell.faces.push_back({-Vec3::Unit(axis), -cell.lower[axis]});
    }

    // 按中心到闭段的距离选面，零长度时直接使用到视点的距离。

    auto& active = work.active;
    active.clear();
    active.reserve(input.packets.size());
    work.remaining.resize(input.ids.size());
    const Vec3 edge = cell.last - cell.first;
    const double length_squared = edge.squaredNorm();
    const double inverse = length_squared > 0 ? 1 / length_squared : 0;
    const Vec3 low = cell.first.cwiseMin(cell.last);
    const Vec3 high = cell.first.cwiseMax(cell.last);
    for (std::size_t index = 0; index < input.packets.size(); ++index) {
        scene.deadline.obstacle();
        const auto& box = input.packets[index];
        const double lower = (low - box.upper).cwiseMax(box.lower - high).cwiseMax(0).squaredNorm();
        active.push_back({index, lower});
    }

    // 仅移除由本面完整隔开的实体；先走双精度误差带快判，近边界时回退长双精度复核。

    constexpr double fast_roundoff = 64 * std::numeric_limits<double>::epsilon();
    const double half = scene.map.voxelHalfWidth();
    const double padding = static_cast<double>(scene.padding);
    const auto separates = [&](const SmoothUnionFace& face, const Sphere& obstacle) {
        const Vec3 magnitude = face.normal.cwiseAbs();
        const double support = half > 0 ? half * magnitude.sum() : obstacle.radius;
        const double margin = face.normal.dot(obstacle.center) - face.bound - support - padding;
        const double band = fast_roundoff * (magnitude.dot(obstacle.center.cwiseAbs()) +
                                              std::abs(face.bound) + support + padding);
        if (std::abs(margin) > band) {
            return margin > 0;
        }
        return projectionLimit(face.normal, obstacle, half, scene.padding).separates(face.bound);
    };
    const auto& obstacles = scene.map.obstacles();
    while (!active.empty()) {
        scene.deadline.check();
        double best = infinity;
        int nearest = -1;
        std::size_t kept = 0;
        for (auto packet : active) {
            scene.deadline.obstacle();
            if (half > 0 && cell.faces.size() > box_faces) {
                const auto& face = cell.faces.back();
                const auto& box = input.packets[packet.index];
                const Vec3 corner = (face.normal.array() < 0).select(box.upper, box.lower);
                if (separates(face, {corner, 0})) {
                    continue;
                }
            }
            if (nearest < 0 || packet.lower <= best) {
                const std::size_t begin = packet.index * Candidates::packet_size;
                const auto& ids = packet.count ? work.remaining : input.ids;
                const auto count = packet.count ? packet.count : std::min(Candidates::packet_size, ids.size() - begin);
                packet.count = 0;
                packet.lower = infinity;
                for (std::size_t index = begin; index < begin + count; ++index) {
                    scene.deadline.obstacle();
                    const int id = ids[index];
                    const auto& obstacle = obstacles[id];
                    std::size_t checked = packet.checked;
                    while (checked < cell.faces.size() && !separates(cell.faces[checked], obstacle)) {
                        scene.deadline.obstacle();
                        ++checked;
                    }
                    if (checked != cell.faces.size()) {
                        continue;
                    }
                    work.remaining[begin + packet.count++] = id;
                    const Vec3 offset = obstacle.center - cell.first;
                    const double fraction = std::clamp(offset.dot(edge) * inverse, 0.0, 1.0);
                    const double cost = length_squared > 0 ? (offset - fraction * edge).squaredNorm() :
                                                            offset.squaredNorm();
                    packet.lower = std::min(packet.lower, cost);
                    if (cost < best || nearest < 0) {
                        best = cost;
                        nearest = id;
                    }
                }
                packet.checked = cell.faces.size();
                if (packet.count == 0) {
                    continue;
                }
            }
            active[kept++] = packet;
        }
        active.resize(kept);
        if (nearest < 0) {
            if (!active.empty()) {
                throw Failure{Status::NumericalFailure, "unresolved obstacle packet"};
            }
            break;
        }
        if (cell.faces.size() >= scene.options.max_faces_per_cell) {
            throw Failure{Status::Capacity, "face capacity exceeded"};
        }
        cell.faces.push_back(separatingFace(scene, cell, obstacles[nearest]));
    }
}

} // namespace SweepCorridor::internal::smooth_union
