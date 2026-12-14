#pragma once

#include "Types.hpp"
#include <algorithm>

namespace SweepCorridor::internal::smooth_union {

inline constexpr double pi = 3.14159265358979323846;
inline constexpr double field_inset = pi * 1e-12; ///< 严格内缩偏置（米）。
inline constexpr double infinity = std::numeric_limits<double>::infinity();

/**
 * @brief 从单纯形约束闭式求面上包络 U 或并集上包络 D 及其世界梯度。
 * @param[in,out] jets 非空的有限场微分（米），面层已按最终峰值筛选，允许原地剔除、排序。
 * @param peak 输入的精确极值（米）；面取最大，并集取最小。
 * @param width 正的紧支撑带宽（米）。
 * @param minimum 为真时求 D，否则求 U。
 * @return 平滑值（米）与包络定理给出的无量纲梯度；不包含最终偏置。
 */
inline FieldJet envelope(std::vector<FieldJet>& jets, double peak, double width, bool minimum) {
    const double sign = minimum ? -1.0 : 1.0;
    const auto gap = [=](const FieldJet& jet) {
        return sign * (peak - jet.value);
    };

    // 距峰至少一个带宽的项权重严格为零。单活动项时两层的常数不同。

    auto end = jets.end();
    if (minimum) {
        end = std::remove_if(jets.begin(), end, [&](const FieldJet& jet) {
            return gap(jet) >= width;
        });
    }
    if (end == jets.begin() + 1) {
        const double shift = minimum ? 2 * width / 3 : 0;
        return {peak + shift, jets.front().gradient};
    }
    std::sort(jets.begin(), end, [sign](const FieldJet& left, const FieldJet& right) {
        return sign * left.value > sign * right.value;
    });

    // 按升序加入归一化间隙 a，解 Σ(u - a)² = 1 的较大根。

    double sum = 0;
    double squares = 0;
    double threshold = 1;
    auto stop = jets.begin() + 1;
    for (; stop != end; ++stop) {
        const double distance = gap(*stop) / width;
        if (distance >= threshold) {
            break;
        }
        sum += distance;
        squares += distance * distance;
        const double count = static_cast<double>(stop - jets.begin() + 1);
        const double discriminant = sum * sum + count * (1 - squares);
        threshold = (sum + std::sqrt(std::max(0.0, discriminant))) / count;
    }

    // 最优权重为正部平方；切换时权重与一阶导数同时归零。

    Vec3 gradient = Vec3::Zero();
    double moment = 0;
    for (auto item = jets.begin(); item != stop; ++item) {
        const double root = std::max(0.0, threshold - gap(*item) / width);
        const double weight = root * root;
        gradient += weight * item->gradient;
        moment += weight * root;
    }
    const double offset = minimum ? 0.0 : 2.0 / 3.0;
    return {peak + sign * width * (moment / 3 - threshold + offset), gradient};
}

/**
 * @brief 在世界坐标求凸单元场，扫描中仅剔除必为零权重的面或单元。
 * @param cell 具有非空面集和正带宽的认证单元。
 * @param point 有限世界坐标（米）。
 * @param lower 当前点相对于单元六框面的精确下界（米）。
 * @param[in,out] scratch 调用方独占的面微分缓冲区，内容将被覆盖。
 * @param best 已知的单元最小值（米）；默认不剪枝。
 * @param blend 并集带宽（米）；零表示只寻找更小的单元值。
 * @return U 的值和梯度；可安全剪枝时返回正无穷及零梯度。
 */
inline FieldJet cellField(const SmoothUnionCell& cell, const Vec3& point, double lower,
                          std::vector<FieldJet>& scratch, double best = infinity, double blend = 0) {
    if (lower - best >= blend) {
        return {infinity, Vec3::Zero()};
    }

    // 已扫描面的最大值也是 U 的下界；用差值比较避免大坐标吞掉带宽。

    double peak = lower;
    for (std::size_t index = box_faces; index < cell.faces.size(); ++index) {
        peak = std::max(peak, cell.faces[index].signedDistance(point));
        if (peak - best >= blend) {
            return {infinity, Vec3::Zero()};
        }
    }
    if (!std::isfinite(peak)) {
        return {infinity, Vec3::Zero()};
    }

    // 六框面的最大值已知，若全部在带宽外则直接从障碍面开始。

    scratch.clear();
    const std::size_t begin = peak - lower >= cell.face_width ? box_faces : 0;
    for (std::size_t index = begin; index < cell.faces.size(); ++index) {
        const auto& face = cell.faces[index];
        const double value = face.signedDistance(point);
        if (peak - value < cell.face_width) {
            scratch.push_back({value, face.normal});
        }
    }
    if (scratch.size() == 1) {
        return scratch.front();
    }
    return envelope(scratch, peak, cell.face_width, false);
}

} // namespace SweepCorridor::internal::smooth_union

namespace SweepCorridor {

/** @brief 不可变的严格内接 C² 并集场与独立三次引导线；并发查询不共享工作区。 */
class SmoothUnionCorridor {
    friend class SmoothUnionGenerator;
    std::vector<SmoothUnionCell> cells_;
    std::vector<std::array<Vec3, 4>> spine_;
    std::vector<std::size_t> auxiliary_ends_; ///< 各主单元的同框辅助单元连续区间右开端点。
    double blend_ = 0;

public:
    /**
     * @brief 检查是否没有可查询的单元。
     * @return 默认构造和生成失败时为真。
     */
    bool empty() const {
        return cells_.empty();
    }

    /**
     * @brief 统计全部认证凸体。
     * @return 主、辅单元数之和，空走廊为零。
     */
    std::size_t cellCount() const {
        return cells_.size();
    }

    /**
     * @brief 统计沿种子依次排列的主单元。
     * @return 与引导线段数相同，空走廊为零。
     */
    std::size_t primaryCellCount() const {
        return spine_.size();
    }

    /**
     * @brief 统计全部单元的半空间数，含局部框面。
     * @return 面总数，空走廊为零。
     */
    std::size_t totalFaces() const {
        std::size_t count = 0;
        for (const auto& cell : cells_) {
            count += cell.faces.size();
        }
        return count;
    }

    /**
     * @brief 读取并集层的紧支撑带宽。
     * @return 带宽 r（米），空走廊为零。
     */
    double blendWidth() const {
        return blend_;
    }

    /**
     * @brief 读取并集层之后的固定内缩量。
     * @return 正偏置 δ（米），不随单元数量变化。
     */
    double inset() const {
        return internal::smooth_union::field_inset;
    }

    /**
     * @brief 合并所有局部框，给出非正子水平集的世界包围盒。
     * @return 保守上下界（米），空走廊返回原点退化盒。
     */
    Bounds bounds() const {
        if (empty()) {
            return {Vec3::Zero(), Vec3::Zero()};
        }
        Bounds box{cells_.front().lower, cells_.front().upper};
        for (const auto& cell : cells_) {
            box.lower = box.lower.cwiseMin(cell.lower);
            box.upper = box.upper.cwiseMax(cell.upper);
        }
        return box;
    }

    /**
     * @brief 读取世界坐标认证单元，主单元在前。
     * @return 与走廊同寿命的只读列表，空走廊返回空列表。
     */
    const std::vector<SmoothUnionCell>& cells() const {
        return cells_;
    }

    /**
     * @brief 读取独立的分段 C¹ 三次 Bézier 引导线，不参与场求值。
     * @return 每段四个世界控制点（米），引用寿命随走廊，空走廊无段。
     */
    const std::vector<std::array<Vec3, 4>>& spine() const {
        return spine_;
    }

    /**
     * @brief 闭式计算全局场 D_r(U_t) + δ，无须进度提示或投影求根。
     * @param point 有限世界坐标（米），内外均可。
     * @return 场值（米）和世界梯度；空走廊或非有限点返回正无穷和零梯度。
     */
    FieldJet query(const Vec3& point) const {
        namespace field = internal::smooth_union;
        if (empty() || !point.allFinite()) {
            return {field::infinity, Vec3::Zero()};
        }

        // 优先访问框面下界最小的组，尽早收紧剪枝上限。

        const std::size_t groups = primaryCellCount();
        std::size_t start = 0;
        double nearest = field::infinity;
        for (std::size_t index = 0; index < groups; ++index) {
            const double lower = cells_[index].lowerBound(point);
            if (lower < nearest) {
                nearest = lower;
                start = index;
            }
        }

        std::vector<FieldJet> faces;
        std::vector<FieldJet> active;
        constexpr std::size_t initial_capacity = 8;
        faces.reserve(initial_capacity);
        active.reserve(initial_capacity);
        double best = field::infinity;
        const auto visit = [&](std::size_t index, double lower) {
            const auto jet = field::cellField(cells_[index], point, lower, faces, best, blend_);
            if (jet.value - best < blend_) {
                best = std::min(best, jet.value);
                active.push_back(jet);
            }
        };

        // 主辅单元共享六框面。当前最小值只会下降，被剪掉的整组不可能重新激活。

        for (std::size_t step = 0; step < groups; ++step) {
            std::size_t group = start + step;
            if (group >= groups) {
                group -= groups;
            }
            const double lower = cells_[group].lowerBound(point);
            if (lower - best >= blend_) {
                continue;
            }
            visit(group, lower);
            const std::size_t begin = group == 0 ? groups : auxiliary_ends_[group - 1];
            for (std::size_t index = begin; index < auxiliary_ends_[group]; ++index) {
                visit(index, lower);
            }
        }
        if (active.empty()) {
            return {field::infinity, Vec3::Zero()};
        }
        auto result = field::envelope(active, best, blend_, true);
        result.value += inset();
        return result;
    }

    /**
     * @brief 判断世界点是否属于闭的非正子水平集。
     * @param point 世界坐标（米）。
     * @return 边界计入内部，空走廊或非有限点为假。
     */
    bool contains(const Vec3& point) const {
        return query(point).value <= 0;
    }

    /**
     * @brief 选择使凸单元场最小的见证，恢复期间应固定该编号。
     * @param point 有限世界坐标（米）。
     * @return 从零开始的单元编号，并列取首个；空走廊或非有限点返回 -1。
     */
    int witnessCell(const Vec3& point) const {
        if (!point.allFinite()) {
            return -1;
        }
        std::vector<FieldJet> faces;
        double best = internal::smooth_union::infinity;
        int chosen = -1;
        for (std::size_t index = 0; index < cells_.size(); ++index) {
            const auto& cell = cells_[index];
            const auto jet = internal::smooth_union::cellField(cell, point, cell.lowerBound(point), faces, best);
            if (jet.value < best) {
                best = jet.value;
                chosen = static_cast<int>(index);
            }
        }
        return chosen;
    }

    /**
     * @brief 求全局凸恢复场 H_i = U_i + 2r/3 + δ；其非正集内接并集。
     * @param cell_index 固定见证编号，须在 [0, cellCount()) 内。
     * @param point 有限世界坐标（米）。
     * @return 值（米）和梯度；非法编号抛出 std::out_of_range，非有限点返回正无穷与零梯度。
     */
    FieldJet repairField(int cell_index, const Vec3& point) const {
        const auto& cell = cells_.at(static_cast<std::size_t>(cell_index));
        if (!point.allFinite()) {
            return {internal::smooth_union::infinity, Vec3::Zero()};
        }
        std::vector<FieldJet> faces;
        auto jet = internal::smooth_union::cellField(cell, point, cell.lowerBound(point), faces);
        jet.value += 2 * blend_ / 3;
        jet.value += inset();
        return jet;
    }
};

/** @brief 一次完整生成的结果；失败时不发布部分走廊。 */
struct SmoothUnionResult {
    Status status = Status::InvalidInput;
    std::string message;
    SmoothUnionCorridor corridor;
    SmoothUnionMetrics metrics;

    /**
     * @brief 检查生成状态。
     * @return 仅成功时为真，此时走廊非空。
     */
    explicit operator bool() const {
        return status == Status::Success;
    }
};

} // namespace SweepCorridor
