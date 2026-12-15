#pragma once

#include "Inflation.hpp"

namespace SmoothUnion::detail {

/**
 * @brief 六项单纯形上 Σp^(3/2) ≥ 1/√6，故封顶最大损失小于带宽的 0.4 倍。
 * @param cell 已确定封顶带宽的单元。
 * @param index 面编号，仅前六个框面需要预留封顶损失。
 * @return 额外内移量（米）。
 */
inline double capMargin(const Draft& cell, std::size_t index) {
    return index < box_faces ? cap_loss_ratio * cell.cap_width : 0;
}

/**
 * @brief 计算保证位于恢复场严格内核所需的面余量。
 * @param cell 已有正面带宽的单元。
 * @param blend 正的并集带宽（米）。
 * @return 两层单纯形最大损失与内缩偏置之和（米）。
 */
inline double coreMargin(const Draft& cell, double blend) {
    return 2 * (cell.face_width + blend) / 3 + field_inset;
}

/**
 * @brief 沿世界射线计算到内移半空间交的可达距离。
 * @param cell 有界凸单元。
 * @param origin 射线起点（米），须在内移后的单元内。
 * @param direction 世界单位方向；非单位时返回沿该向量的比例。
 * @param margin 各面向内平移的距离（米）。
 * @param deadline 生成时限。
 * @return 最小非负交点参数；无正向约束时返回正无穷。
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

/**
 * @brief 把内部节点或导数控制点限制在相邻两个主单元的共同严格内核。
 * @param cells 按种子顺序排列的主单元。
 * @param blend 并集带宽（米）。
 * @param index 内部节点号，范围为 [1, cells.size())。
 * @param point 已在两端内核内的世界起点（米）。
 * @param target 希望到达的世界点（米）。
 * @param deadline 生成时限。
 * @return 裁剪后的世界点（米）；无法移动时保留原点。
 */
inline Vec3 clip(const std::vector<Draft>& cells, double blend, std::size_t index,
                 const Vec3& point, const Vec3& target, Deadline& deadline) {
    constexpr double interior_fraction = 0.93;
    const Vec3 direction = target - point;
    double fraction = 1;
    for (std::size_t part : {index - 1, index}) {
        const auto& cell = cells[part];
        const double limit = reach(cell, point, direction, coreMargin(cell, blend), deadline);
        fraction = std::min(fraction, interior_fraction * limit);
    }
    return point + fraction * direction;
}

/**
 * @brief 平滑种子节点并共享两侧切矢，构造不参与隐式场求值的 C¹ 引导线。
 * @param cells 非空且连续的主单元序列，保护段长度为正。
 * @param blend 正的并集带宽（米）。
 * @param deadline 本次生成的时间预算。
 * @return 每个主单元内的四个世界 Bézier 控制点（米）；超时或内核校验失败则中断。
 */
inline std::vector<std::array<Vec3, 4>> guide(const std::vector<Draft>& cells,
                                              double blend, Deadline& deadline) {
    std::vector<Vec3> original{cells.front().first};
    std::vector<double> lengths;
    for (const auto& cell : cells) {
        deadline.obstacle();
        original.push_back(cell.last);
        lengths.push_back((cell.last - cell.first).norm());
    }

    // 按原段长插值邻点，每轮从原节点向平滑目标裁剪，固定首尾。

    constexpr int iterations = 12;
    constexpr double anchor_weight = 0.15;
    constexpr double previous_weight = 0.20;
    constexpr double neighbor_weight = 0.65;
    auto path = original;
    auto previous = path;
    for (int step = 0; step < iterations; ++step) {
        previous.swap(path);
        for (std::size_t index = 1; index < cells.size(); ++index) {
            deadline.check();
            const double left = lengths[index - 1];
            const double right = lengths[index];
            const Vec3 average = (right * previous[index - 1] + left * previous[index + 1]) / (left + right);
            const Vec3 target = anchor_weight * original[index] + previous_weight * previous[index] +
                                neighbor_weight * average;
            path[index] = clip(cells, blend, index, original[index], target, deadline);
        }
    }

    // 中心差分除以三次曲线次数得到控制偏移；反平行折返允许零切矢。

    constexpr double degree = 3;
    std::vector<Vec3> offsets(path.size());
    offsets.front() = (path[1] - path.front()) / degree;
    offsets.back() = (path.back() - path[path.size() - 2]) / degree;
    for (std::size_t index = 1; index < cells.size(); ++index) {
        deadline.check();
        const Vec3 offset = (path[index + 1] - path[index - 1]) / (2 * degree);
        const Vec3& node = path[index];
        const Vec3 plus = clip(cells, blend, index, node, node + offset, deadline) - node;
        const Vec3 minus = node - clip(cells, blend, index, node, node - offset, deadline);
        offsets[index] = plus.squaredNorm() < minus.squaredNorm() ? plus : minus;
    }

    // 同一凸内核包含四个控制点，因而包含整段曲线。

    std::vector<std::array<Vec3, 4>> curves(cells.size());
    for (std::size_t index = 0; index < cells.size(); ++index) {
        const auto& cell = cells[index];
        curves[index] = {path[index], path[index] + offsets[index],
                         path[index + 1] - offsets[index + 1], path[index + 1]};
        const double margin = coreMargin(cell, blend);
        for (const auto& point : curves[index]) {
            for (std::size_t side = 0; side < cell.faces.size(); ++side) {
                deadline.obstacle();
                if (!(safeSignedDistance(cell.faces[side], point) < -margin - capMargin(cell, side))) {
                    throw Failure{Status::VerificationFailed, "guide leaves cell core"};
                }
            }
        }
    }
    return curves;
}

} // namespace SmoothUnion::detail
