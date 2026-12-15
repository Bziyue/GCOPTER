#pragma once

#include "Audit.hpp"
#include <Eigen/Geometry>

namespace SmoothUnion::detail {

/** @brief 中断一次构造的状态和静态诊断，由公开生成入口统一转换为失败结果。 */
struct Failure {
    Status status;
    const char* message;
};

/** @brief 单次构造的只读场景与独占时限；所有距离和世界坐标均以米计。 */
struct Scene {
    const ObstacleMap& map;
    const Options& options;
    Deadline& deadline;
    long double padding; ///< 含证书和浮点保护量的分离净空（米）。
};

/** @brief 一次宽相选中的原始连续实体包与框内位掩码。 */
struct Candidate {
    const ObstacleMap::Packet* source;
    unsigned mask;
};
using Candidates = std::vector<Candidate>;

/** @brief 每个视点独占的活动包，距离仅决定检查顺序。 */
struct Packet {
    const ObstacleMap::Packet* source;
    double lower;
    std::uint32_t checked;
    unsigned mask;
};

/** @brief 同一平面的快速分离阈值，轴向面另存原始中心坐标以识别共面体素。 */
struct Cut {
    double limit;
    double center;
    int axis;
};

/** @brief 同框多次裁剪复用活动掩码和分离面快判阈值。 */
struct Workspace {
    std::vector<Packet> active;
    std::vector<Cut> cuts;
};

/**
 * @brief 直接选择地图中的连续包，边界包只计算一次局部位掩码。
 * @param scene 借用的原始实体地图与时限。
 * @param cell 局部框已确定的单元。
 * @return 供全部同框视点复用的原始候选。
 */
inline Candidates candidates(const Scene& scene, const Draft& cell) {
    Candidates result;
    const auto select = [&](const ObstacleMap::Packet& packet, const Vec3& lo, const Vec3& hi) {
        unsigned mask = (1u << (packet.end - packet.begin)) - 1;
        const double half = scene.map.voxelHalfWidth();
        if (half == 0 || (packet.box.lower.array() < lo.array()).any() ||
            (packet.box.upper.array() > hi.array()).any()) {
            mask = 0;
            for (int id = packet.begin; id < packet.end; ++id) {
                scene.deadline.obstacle();
                const auto& obstacle = scene.map.obstacles()[id];
                const auto& point = obstacle.center;
                if ((point.array() < lo.array()).any() || (point.array() > hi.array()).any()) {
                    continue;
                }
                if (half == 0) {
                    const double scale = point.cwiseAbs().maxCoeff() + obstacle.radius +
                                         cell.lower.cwiseAbs().maxCoeff() + cell.upper.cwiseAbs().maxCoeff();
                    const double gap = (cell.lower - point).cwiseMax(point - cell.upper).maxCoeff();
                    if (gap > obstacle.radius + scene.padding + 32 * std::numeric_limits<double>::epsilon() * scale) {
                        continue;
                    }
                }
                mask |= 1u << (id - packet.begin);
            }
        }
        if (mask) {
            result.push_back({&packet, mask});
        }
        return true;
    };
    scene.map.visitPackets(cell.lower, cell.upper, static_cast<double>(scene.padding), select, &scene.deadline);
    scene.deadline.check();
    return result;
}

/**
 * @brief 由一个保护段或视点和原始实体生成分离半空间。
 * @param scene 当前世界地图及所需净空（米）。
 * @param cell 待保护的世界线段（米），可退化为点。
 * @param obstacle 当前选中的地图实体。
 * @return 含整个保护段的单位法向面；净空不足或数值异常时中断构造。
 */
inline Face separatingFace(const Scene& scene, const Draft& cell, const Sphere& obstacle) {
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
    const Face face{normal, std::nextafter(static_cast<double>(bound), -infinity)};
    constexpr double minimum_slack = 1e-7;
    if (!std::isfinite(face.bound) || !projection.separates(face.bound) ||
        !(safeSignedDistance(face, cell.first) < -minimum_slack &&
          safeSignedDistance(face, cell.last) < -minimum_slack)) {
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
inline void inflate(const Scene& scene, const Candidates& input, Draft& cell, Workspace& work) {
    scene.deadline.check();
    cell.faces.reserve(input.empty() ? box_faces : 16);
    for (int axis = 0; axis < cell.lower.size(); ++axis) {
        cell.faces.push_back({Vec3::Unit(axis), cell.upper[axis]});
        cell.faces.push_back({-Vec3::Unit(axis), -cell.lower[axis]});
    }

    // 按中心到闭段的距离选面，零长度时直接使用到视点的距离。

    auto& active = work.active;
    active.clear();
    active.reserve(input.size());
    work.cuts.resize(box_faces);
    const Vec3 edge = cell.last - cell.first;
    const double length_squared = edge.squaredNorm();
    const double inverse = length_squared > 0 ? 1 / length_squared : 0;
    const Vec3 low = cell.first.cwiseMin(cell.last);
    const Vec3 high = cell.first.cwiseMax(cell.last);
    std::size_t first = 0;
    double minimum = infinity;
    for (const auto& candidate : input) {
        scene.deadline.obstacle();
        const auto& box = candidate.source->box;
        const double lower = (low - box.upper).cwiseMax(box.lower - high).cwiseMax(0).squaredNorm();
        if (lower < minimum) {
            minimum = lower;
            first = active.size();
        }
        active.push_back({candidate.source, lower, box_faces, candidate.mask});
    }
    if (first != 0) {
        std::swap(active[0], active[first]);
    }

    // 同尺寸体素的支撑和点积误差带每面只算一次。近界或异径球按原始实体长双精度复核。

    const double half = scene.map.voxelHalfWidth();
    const double padding = static_cast<double>(scene.padding);
    const double scale = scene.map.coordinateScale() + padding;
    const double band = 256 * std::numeric_limits<double>::epsilon() * scale;
    const auto separates = [&](std::size_t index, const Sphere& obstacle) {
        const auto& face = cell.faces[index];
        if (half > 0) {
            const auto& cut = work.cuts[index];
            if (cut.axis >= 0) {
                return face.normal[cut.axis] * obstacle.center[cut.axis] >= cut.center;
            }
            const double distance = face.normal.dot(obstacle.center) - cut.limit;
            if (std::abs(distance) > band) {
                return distance > 0;
            }
        }
        return projectionLimit(face.normal, obstacle, half, scene.padding).separates(face.bound);
    };
    const auto& obstacles = scene.map.obstacles();
    while (!active.empty()) {
        scene.deadline.check();
        double best = infinity;
        int nearest = -1;
        std::size_t kept = 0;
        const auto& cut = work.cuts.back();
        const auto& last = cell.faces.back();
        const bool prune = half > 0 && cell.faces.size() > box_faces;
        const bool x_upper = last.normal.x() < 0;
        const bool y_upper = last.normal.y() < 0;
        const bool z_upper = last.normal.z() < 0;
        for (auto packet : active) {
            scene.deadline.obstacle();
            if (prune) {
                const auto& box = packet.source->box;
                if (cut.axis >= 0) {
                    const int axis = cut.axis;
                    const double min_projection = last.normal[axis] < 0 ? -box.upper[axis] : box.lower[axis];
                    if (min_projection >= cut.center) {
                        continue;
                    }
                } else if (last.normal.x() * (x_upper ? box.upper.x() : box.lower.x()) +
                           last.normal.y() * (y_upper ? box.upper.y() : box.lower.y()) +
                           last.normal.z() * (z_upper ? box.upper.z() : box.lower.z()) - cut.limit > band) {
                    continue;
                }
            }
            if (nearest < 0 || packet.lower <= best) {
                unsigned remaining = packet.mask;
                packet.lower = infinity;
                while (remaining != 0) {
                    scene.deadline.obstacle();
                    const int slot = std::countr_zero(remaining);
                    remaining &= remaining - 1;
                    const int id = packet.source->begin + slot;
                    const auto& obstacle = obstacles[id];
                    std::size_t pending = cell.faces.size();
                    while (pending > packet.checked && !separates(pending - 1, obstacle)) {
                        scene.deadline.obstacle();
                        --pending;
                    }
                    if (pending > packet.checked) {
                        packet.mask &= ~(1u << slot);
                        continue;
                    }
                    const Vec3 offset = obstacle.center - cell.first;
                    const double fraction = std::clamp(offset.dot(edge) * inverse, 0.0, 1.0);
                    const double cost = length_squared > 0 ? (offset - fraction * edge).squaredNorm() :
                                                            offset.squaredNorm();
                    packet.lower = std::min(packet.lower, cost);
                    if (cost < best || (cost == best && id < nearest) || nearest < 0) {
                        best = cost;
                        nearest = id;
                    }
                }
                packet.checked = static_cast<std::uint32_t>(cell.faces.size());
                if (packet.mask == 0) {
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
        const auto face = separatingFace(scene, cell, obstacles[nearest]);
        cell.faces.push_back(face);
        Cut cut_info{face.bound + half * face.normal.cwiseAbs().sum() + padding, 0, -1};
        for (int axis = 0; axis < 3; ++axis) {
            if (std::abs(face.normal[axis]) == 1 && face.normal[(axis + 1) % 3] == 0 &&
                face.normal[(axis + 2) % 3] == 0) {
                cut_info.axis = axis;
                cut_info.center = face.normal[axis] * obstacles[nearest].center[axis];
                break;
            }
        }
        work.cuts.push_back(cut_info);
    }
}

/**
 * @brief 六项单纯形上 Σp^(3/2) ≥ 1/√6，故封顶最大损失小于带宽的 0.4 倍。
 * @param[in] cell 已确定封顶带宽的单元。
 * @param[in] index 面编号，仅前六个框面需要预留封顶损失。
 * @return 额外内移量（米）。
 */
inline double capMargin(const Draft& cell, std::size_t index) {
    return index < box_faces ? cap_loss_ratio * cell.cap_width : 0;
}

/**
 * @brief 计算保证位于恢复场严格内核所需的面余量。
 * @param[in] cell 已有正面带宽的单元。
 * @param[in] blend 正的并集带宽（米）。
 * @return 两层单纯形最大损失与内缩偏置之和（米）。
 */
inline double coreMargin(const Draft& cell, double blend) {
    return 2 * (cell.face_width + blend) / 3 + field_inset;
}

/**
 * @brief 沿世界射线计算到内移半空间交的可达距离。
 * @param[in] cell 有界凸单元。
 * @param[in] origin 射线起点（米），须在内移后的单元内。
 * @param[in] direction 世界单位方向；非单位时返回沿该向量的比例。
 * @param[in] margin 各面向内平移的距离（米）。
 * @param[in,out] deadline 生成时限。
 * @return 最小非负交点参数，无正向约束时返回正无穷，超时中断生成。
 */
inline double reach(const Draft& cell, const Vec3& origin, const Vec3& direction,
                    double margin, Deadline& deadline) {
    double distance = infinity;
    for (std::size_t index = 0; index < cell.faces.size(); ++index) {
        deadline.obstacle();
        const auto& face = cell.faces[index];
        const double rate = face.normal.dot(direction);
        if (rate > 0) {
            const double gap = -face.signedDistance(origin) - margin - capMargin(cell, index);
            distance = std::min(distance, std::max(0.0, gap) / rate);
        }
    }
    return distance;
}

} // namespace SmoothUnion::detail
