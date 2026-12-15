#pragma once

#include "Options.hpp"

namespace SmoothUnion::detail::spline {

inline constexpr double reversal_cosine = -0.99; ///< 反向尖点的夹角余弦阈值。

/** @brief 单节点缓存。延迟状态下仅 value 为保守上界，离开饱和区前必须重新求微分。 */
struct Node {
    FieldJet jet{};
    int hint = -1;
    bool is_deferred = false;
    double outgoing_slack_m = 0; ///< 出弦证书尚可容许的总端点扰动。

    /** @brief 检查节点缓存。 @return 见证有效且保存严格内部的有限上界时为真。 */
    bool isValid() const {
        return hint >= 0 && std::isfinite(jet.value) && jet.value < 0;
    }
};

/** @brief 同一严格内核保护的世界弦及其等分计划。 */
struct Chord {
    Vec3 first = Vec3::Zero();
    Vec3 last = Vec3::Zero();
    int witness = 0;
    double length_m = 0;
    bool last_pinned = false;
    std::size_t parts = 1;
    Node middle{};
    Node end{};

    /** @brief 检查世界弦的数值与拓扑。 @return 端点有限、长度可分辨且具有非负见证和正段数时为真。 */
    bool isValid() const {
        return first.allFinite() && last.allFinite() && first != last && witness >= 0 &&
               std::isfinite(length_m) && length_m > 0 && parts > 0;
    }
};

/** @brief 原始保护折线。每一弦均保留归属以便后续安全插点。 */
struct Reference {
    std::vector<Vec3> points{};
    std::vector<int> owners{};
    std::vector<bool> pinned{};

    /** @brief 检查保护折线的索引约定。 @return 点与固定标记对齐、每弦有归属且首尾固定时为真。 */
    bool isValid() const {
        return points.size() >= 2 && points.size() == owners.size() + 1 && pinned.size() == points.size() &&
               pinned.front() && pinned.back();
    }
};

/** @brief 单次规整的只读输入和独占时限。 */
struct Layout {
    const Corridor& corridor;
    SegmentOptions segments{};
    const CenteredPathOptions& centering;
    std::size_t limit = 0;
    Deadline& deadline;

    /** @brief 校验本次规整的只读输入。 @return 有主弦且长度、转角与容量配置有效时为真，时限另行检查。 */
    bool isValid() const {
        return corridor.primaryCellCount() > 0 && segments.isValid() && centering.isValid() &&
               limit > 0 && limit < max_path_points;
    }
};

/**
 * @brief 计算两条世界弦的无符号转角。
 * @param[in] incoming 入弦（米）。
 * @param[in] outgoing 出弦（米）。
 * @return 弧度，零弦按零处理。
 */
inline double turn(const Vec3& incoming, const Vec3& outgoing) {
    return std::atan2(incoming.cross(outgoing).norm(), incoming.dot(outgoing));
}

/**
 * @brief 仅允许在同一严格凸内核中消去短弦接缝，反向或大转角均保留。
 * @param[in] layout 世界走廊、尺寸和时限。
 * @param[in,out] left 接受合并时替换为带见证的新弦。
 * @param[in] right 紧接其后的保护弦（米）。
 * @return 成功合并为真，未获证保持原弦，超时中断。
 */
inline bool mergeShort(const Layout& layout, Chord& left, const Chord& right) {
    const auto& config = layout.segments;
    if (left.last_pinned || std::min(left.length_m, right.length_m) >= config.min_segment_length ||
        left.length_m + right.length_m > config.max_segment_length) {
        return false;
    }
    const Vec3 incoming = left.last - left.first;
    const Vec3 outgoing = right.last - right.first;
    constexpr double near_collinear_rad = pi / 6;
    if (turn(incoming, outgoing) > std::min(config.max_turn_rad, near_collinear_rad)) {
        return false;
    }

    // 每个见证已有一端受保护，补验另一端即可证明整条新弦。

    for (int owner : {left.witness, right.witness}) {
        const Vec3& other = owner == left.witness ? right.last : left.first;
        if (HullAccess::repair(layout.corridor, owner, other, layout.deadline).value < 0) {
            left = {left.first, right.last, owner, (right.last - left.first).norm(), right.last_pinned};
            return true;
        }
    }
    return false;
}

/**
 * @brief 仅用原始相邻主弦判定必须固定的终点，避免短弦合并改变入射方向。
 * @param[in] corridor 借用的世界系走廊。
 * @param[in] index 有效的主单元编号。
 * @return 世界终点或原始反向尖点为真，首点由建链时单独固定。
 */
inline bool pinnedEnd(const Corridor& corridor, std::size_t index) {
    if (index + 1 == corridor.primaryCellCount()) {
        return true;
    }
    const auto& current = corridor.cells()[index];
    const auto& next = corridor.cells()[index + 1];
    const Vec3 incoming = current.last - current.first;
    const Vec3 outgoing = next.last - next.first;
    return incoming.dot(outgoing) <= reversal_cosine * incoming.norm() * outgoing.norm();
}

/**
 * @brief 顺序收集主单元并消除同核短弦。
 * @param[in] layout 有效走廊和几何配置。
 * @return 自有连续保护弦（米），原弦退化、超时或超过骨架容量中断。
 */
inline std::vector<Chord> primaryChords(const Layout& layout) {
    const auto count = layout.corridor.primaryCellCount();
    std::vector<bool> pinned(count + 1, true);
    for (std::size_t index = 0; index < count; ++index) {
        layout.deadline.obstacle();
        pinned[index + 1] = pinnedEnd(layout.corridor, index);
    }

    // 先冻结原始几何约束，合并时只能继承右端标记，不能据新方向重算。

    std::vector<Chord> chords;
    chords.reserve(std::min(layout.limit, count));
    for (std::size_t index = 0; index < count; ++index) {
        layout.deadline.obstacle();
        const Cell& cell = layout.corridor.cells()[index];
        const Chord next{cell.first, cell.last, static_cast<int>(index), (cell.last - cell.first).norm(),
                         pinned[index + 1]};
        if (!next.isValid()) {
            throw Failure{Status::NumericalFailure, "invalid primary chord"};
        }

        if (!chords.empty() && mergeShort(layout, chords.back(), next)) {
            continue;
        }
        if (chords.size() >= layout.limit) {
            throw Failure{Status::Capacity, "primary path exceeds segment capacity"};
        }
        chords.push_back(next);
    }
    return chords;
}

/**
 * @brief 在转换为无符号整数前检查等分容量。
 * @param[in] count 目标等分数。
 * @param[in] limit 剩余段数上限。
 * @return 向上取整的正段数，超限中断。
 */
inline std::size_t checkedParts(double count, std::size_t limit) {
    if (!(count <= static_cast<double>(limit)) || limit == 0) {
        throw Failure{Status::Capacity, "chord subdivision exceeds capacity"};
    }
    return static_cast<std::size_t>(std::max(1.0, std::ceil(count)));
}

/**
 * @brief 按保护弦上的浅点估算可用宽度，降低单个开阔中点掩盖窄门的风险。
 * @param[in] layout 世界系场与共享时限。
 * @param[in,out] chord 规整前的保护弦（米），保留中点与终点的实测微分。
 * @param[in] start 起点或前弦接缝的实测缓存。
 * @return 中点和最浅探测点的加权深度（米），仅用于分段，非安全证书，超时中断。
 */
inline double chordDepth(const Layout& layout, Chord& chord, const Node& start) {
    constexpr int intervals = 4;
    constexpr double shallow_weight = 0.75;
    const Vec3 delta = chord.last - chord.first;
    const auto sample = [&](const Vec3& point) {
        int hint = chord.witness;
        const auto jet = HullAccess::query(layout.corridor, point, hint, layout.deadline);
        return Node{jet, hint};
    };
    chord.middle = sample(chord.first + 0.5 * delta);
    chord.end = sample(chord.last);
    const double middle_m = -chord.middle.jet.value;
    double shallow_m = std::min({-start.jet.value, middle_m, -chord.end.jet.value});

    // 最短弦约束已排除内部等分时，无需再探测两个四分点。

    if (chord.length_m >= 2 * layout.segments.min_segment_length) {
        for (int index = 1; index < intervals; index += 2) {
            const Vec3 point = chord.first + (static_cast<double>(index) / intervals) * delta;
            shallow_m = std::min(shallow_m, -sample(point).jet.value);
        }
    }
    return std::lerp(middle_m, shallow_m, shallow_weight);
}

/**
 * @brief 按保护弦局部深度与两端分摊的弯角估算均分段数。
 * @param[in] layout 规整规格和世界场。
 * @param[in] first 全链首点实测场微分与见证。
 * @param[in,out] chords 按相邻顺序写入段数，不改变接缝位置（米）。
 * @return 无返回值，超时或容量不足时中断。
 */
inline void chooseParts(const Layout& layout, const Node& first, std::vector<Chord>& chords) {
    const auto& config = layout.segments;
    const double upper_m = std::min(config.max_segment_length, layout.centering.sample_spacing);
    double previous_rad = 0;
    for (std::size_t index = 0; index < chords.size(); ++index) {
        layout.deadline.check();
        auto& chord = chords[index];
        const Vec3 delta = chord.last - chord.first;
        const double depth_m = chordDepth(layout, chord, index == 0 ? first : chords[index - 1].end);
        if (!std::isfinite(depth_m)) {
            throw Failure{Status::NumericalFailure, "invalid primary chord depth"};
        }
        double next_rad = 0;
        if (!chord.last_pinned && index + 1 < chords.size()) {
            next_rad = turn(delta, chords[index + 1].last - chord.last);
        }

        // 折返节点本身已固定，无需为反平行弦增加转弯过渡段。

        const double bend = std::midpoint(previous_rad, next_rad) / config.max_turn_rad;
        constexpr double rounding_slack = 1.0 / 3;
        const double target_m = config.clearance_length_ratio * std::max(0.0, depth_m) + config.min_segment_length;
        const double maximum = std::max(1.0, std::floor(chord.length_m / config.min_segment_length));
        const double demand = std::min(maximum, std::max(chord.length_m / target_m, bend));
        chord.parts = checkedParts(std::max(chord.length_m / upper_m, demand - rounding_slack), layout.limit);
        previous_rad = next_rad;
    }
}

/**
 * @brief 从较短邻弦向外传递段长约束，固定接缝优先于最短弦目标。
 * @param[in] layout 规整配置与段数上限。
 * @param[in,out] chords 两次方向扫描只增加等分数。
 * @return 受容量限制的总段数，无法容纳时中断。
 */
inline std::size_t balanceParts(const Layout& layout, std::vector<Chord>& chords) {
    const auto adjust = [&](Chord& chord, const Chord& neighbor) {
        layout.deadline.obstacle();
        const double length_m = neighbor.length_m / neighbor.parts;
        const double target_m = std::max(layout.segments.min_segment_length, length_m) *
                                layout.segments.max_adjacent_ratio;
        const auto parts = checkedParts(chord.length_m / target_m, layout.limit);
        chord.parts = std::max(chord.parts, parts);
    };
    for (std::size_t index = 1; index < chords.size(); ++index) {
        adjust(chords[index], chords[index - 1]);
    }

    // 反向收紧另一侧，在分配节点存储前检查总数。

    std::size_t count = 0;
    for (std::size_t index = chords.size(); index-- > 0;) {
        if (index + 1 < chords.size()) {
            adjust(chords[index], chords[index + 1]);
        }
        if (chords[index].parts > layout.limit - count) {
            throw Failure{Status::Capacity, "natural path exceeds capacity"};
        }
        count += chords[index].parts;
    }
    return count;
}

/**
 * @brief 等分一条世界保护弦，接缝和恰好重合的中点直接复用实测微分。
 * @param[in] layout 有效走廊与共享时限。
 * @param[in] chord 带固定标记和分段计划的保护弦（米）。
 * @param[in,out] path 已写入弦起点的保护链。
 * @param[in,out] nodes 与保护点同步追加的微分和见证。
 * @return 无返回值，弦退化或超时中断。
 */
inline void appendChord(const Layout& layout, const Chord& chord, Reference& path, std::vector<Node>& nodes) {
    for (std::size_t part = 1; part <= chord.parts; ++part) {
        layout.deadline.obstacle();
        Vec3 point = chord.last;
        Node node = chord.end;
        if (part < chord.parts) {
            point = chord.first + (static_cast<double>(part) / chord.parts) * (chord.last - chord.first);
            node = chord.middle;
            if (2 * part != chord.parts) {
                node.jet = HullAccess::query(layout.corridor, point, node.hint, layout.deadline);
            }
        }
        if (point == path.points.back() || !point.allFinite()) {
            throw Failure{Status::NumericalFailure, "unresolved chord interval"};
        }

        // 只在原始接缝继承固定约束，内部等分点保持可移动。

        path.points.push_back(point);
        path.owners.push_back(chord.witness);
        path.pinned.push_back(part == chord.parts && chord.last_pinned);
        nodes.push_back(node);
    }
}

/**
 * @brief 直接等分已认证保护弦，保留接缝的原始浮点值。
 * @param[in] layout 非空走廊、分段约束和独占时限。
 * @param[out] nodes 与保护点一一对应的独占缓存，避免居中首轮重复查询。
 * @return 世界系保护点（米）及各弦主单元编号，弦长不可分辨、超时或超容量则中断。
 */
inline Reference naturalPath(const Layout& layout, std::vector<Node>& nodes) {
    if (layout.limit == 0) {
        throw Failure{Status::Capacity, "no room for primary chords"};
    }
    if (!layout.isValid()) {
        throw Failure{Status::InvalidInput, "invalid primary layout"};
    }

    // 在分配点列前统一检查分段容量。

    auto chords = primaryChords(layout);
    Node first;
    first.hint = chords.front().witness;
    first.jet = HullAccess::query(layout.corridor, chords.front().first, first.hint, layout.deadline);
    chooseParts(layout, first, chords);
    const auto count = balanceParts(layout, chords);

    // 每个内部节点只作一次凸组合，细化时仍可追溯到原来的保护弦。

    Reference path;
    path.points.reserve(count + 1);
    path.owners.reserve(count);
    path.pinned.reserve(count + 1);
    path.points.push_back(chords.front().first);
    path.pinned.push_back(true);
    nodes.clear();
    nodes.reserve(count + 1);
    nodes.push_back(first);
    for (const auto& chord : chords) {
        appendChord(layout, chord, path, nodes);
    }
    return path;
}

} // namespace SmoothUnion::detail::spline
