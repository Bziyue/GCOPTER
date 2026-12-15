#pragma once

#include "NaturalPath.hpp"
#include <array>

namespace SmoothUnion::detail::spline {

/** @brief 借用一次居中迭代中的世界系输入，长度以米计。 */
struct Sweep {
    const Layout& layout;
    const std::vector<Vec3>& points;
    const Reference& reference;
    std::vector<Node>& nodes;
    std::vector<Vec3>& next;
    double gain = 0;
    bool is_final = false;

    /** @brief 核对同步松弛的缓冲。 @return 输入、输出、保护点和缓存一一对应且增益有效时为真。 */
    bool isValid() const {
        return points.size() == reference.points.size() && next.size() == points.size() &&
               nodes.size() == points.size() && std::isfinite(gain) && gain >= 0;
    }
};

/**
 * @brief 判断整步是否仍在无居中推力的安全球内，保护大场值的相对舍入误差。
 * @param[in] trial 世界系候选点（米）。
 * @param[in] origin 上次接受点（米）。
 * @param[in] preferred_m 饱和深度（米）。
 * @param[in,out] node 仅在可延迟时传播上界。
 * @return 可跳过本次实查为真，接近舍入极限时返回假。
 */
inline bool defer(const Vec3& trial, const Vec3& origin, double preferred_m, Node& node) {
    if (node.jet.value > -preferred_m || trial.cwiseAbs().maxCoeff() >= high_coord_threshold) {
        return false;
    }
    constexpr double roundoff_factor = 32;
    constexpr double query_guard_m = 1e-8;
    const double movement_m = (trial - origin).norm();
    const double roundoff_m = roundoff_factor * hull::eps * (1 + std::abs(node.jet.value) + movement_m);
    const double upper_m = node.jet.value + movement_m + (query_guard_m + roundoff_m);
    if (movement_m <= roundoff_m || !(upper_m < -preferred_m)) {
        return false;
    }
    node.jet.value = upper_m;
    node.is_deferred = true;
    return true;
}

/** @brief 只在弦验证期间借用世界点及其保守场上界（米）。 */
struct ChordEnd {
    const Vec3& point;
    double phi_m = 0;
    int hint = 0;

    /** @brief 检查世界端点场值和见证。 @return 具有有限负上界和非负提示时为真。 */
    bool isValid() const {
        return std::isfinite(phi_m) && phi_m < 0 && hint >= 0;
    }
};

/**
 * @brief 复用四路面投影给出同一凸恢复场可容许的端点扰动半径。
 * @param[in] corridor 只读走廊。
 * @param[in] owner 待验主单元或辅助单元编号。
 * @param[in] first 世界系起点（米）。
 * @param[in] last 世界系终点（米）。
 * @param[in,out] deadline 共享毫秒时限。
 * @return 扣除两层平滑损失及内缩后的半径（米），非正需另证，超时中断。
 */
inline double coreSlack(const Corridor& corridor, int owner, const Vec3& first, const Vec3& last,
                        Deadline& deadline) {
    const auto& cell = corridor.cells()[owner];
    const double sides = std::max(cell.lowerBound(first), cell.lowerBound(last));
    if (sides >= 0) {
        return 0;
    }

    // 逐层上扩最大残差，避免为两个端点分别计算恢复场微分。

    const double magnitude = first.cwiseAbs().cwiseMax(last.cwiseAbs()).maxCoeff();
    const std::array<Vec3, 2> ends{first, last};
    const double peak = HullAccess::peak(corridor, owner, ends, sides, magnitude, deadline);
    const double cap = hull::paddedSum(sides, cap_loss_ratio * cell.cap_width);
    const double face_loss = cell.faceCount() == box_faces ? 0 : 2 * cell.face_width / 3;
    const double offset = hull::paddedSum(2 * corridor.blendWidth() / 3, field_inset);
    const double upper_m = hull::paddedSum(hull::paddedSum(std::max(peak, cap), face_loss), offset);
    if (upper_m < 0 || peak >= -offset) {
        return -upper_m;
    }

    // 粗略平滑损失掩盖窄弯余量时，先复核同核两端，再考虑更昂贵的跨缝细分。

    constexpr double roundoff_factor = 64;
    const double scale_m = 1 + magnitude + std::abs(peak) + cell.cap_width + cell.face_width + offset;
    const double guard_m = roundoff_factor * hull::eps * (cell.faceCount() + 1) * scale_m;
    const double first_m = HullAccess::repair(corridor, owner, first, deadline).value;
    if (!std::isfinite(first_m) || !(first_m < -guard_m)) {
        return 0;
    }
    const double last_m = HullAccess::repair(corridor, owner, last, deadline).value;
    return std::isfinite(last_m) ? -std::max(first_m, last_m) - guard_m : 0;
}

/**
 * @brief 先验原保护单元，再试两个端点的空间见证，减少跨缝全局场查询。
 * @param[in] corridor 调用期间有效的只读走廊。
 * @param[in] owner 优先检查的有效单元编号。
 * @param[in] first 世界弦起点与见证。
 * @param[in] last 世界弦终点与见证。
 * @param[in,out] deadline 共享毫秒时限。
 * @return 正值为整弦的安全扰动半径（米），非正需细分，超时中断。
 */
inline double sharedSlack(const Corridor& corridor, int owner, ChordEnd first, ChordEnd last,
                          Deadline& deadline) {
    double slack_m = coreSlack(corridor, owner, first.point, last.point, deadline);
    if (slack_m <= 0 && first.hint != owner) {
        slack_m = coreSlack(corridor, first.hint, first.point, last.point, deadline);
    }
    if (slack_m <= 0 && last.hint != owner && last.hint != first.hint) {
        slack_m = coreSlack(corridor, last.hint, first.point, last.point, deadline);
    }
    return slack_m;
}

inline constexpr int chord_depth_limit = 8; ///< 仅跨缝弦局部二分，耗尽后宁可回溯。

/**
 * @brief 取两端 1-Lipschitz 锥的均值作为整弦场上界，无需额外查询。
 * @param[in] first 弦起点及保守场值（米）。
 * @param[in] last 弦终点及保守场值（米）。
 * @param[in] length_m 两端世界距离（米）。
 * @return 扣除浮点余量后的内域半径（米），非正时须另证。
 */
inline double ballSlack(ChordEnd first, ChordEnd last, double length_m) {
    constexpr double roundoff_factor = 32;
    const double scale_m = 1 + length_m + std::abs(first.phi_m) + std::abs(last.phi_m);
    return -0.5 * (first.phi_m + last.phi_m + length_m) - roundoff_factor * hull::eps * scale_m;
}

/**
 * @brief 由两端内球证明整弦严格内接，跨接缝时只二分未覆盖部分。
 * @param[in] corridor 世界坐标只读走廊。
 * @param[in] first 弦起点和场上界（米）。
 * @param[in] last 弦终点和场上界（米）。
 * @param[in] owner 原保护弦或上层中点的有效见证编号。
 * @param[in,out] deadline 本次构造的共享时限。
 * @param[in] depth 剩余二分层数，耗尽时拒绝未证弦。
 * @return 两端均可承受的扰动半径（米），非正表示未证，超时中断。
 */
inline double chordSlack(const Corridor& corridor, ChordEnd first, ChordEnd last, int owner,
                         Deadline& deadline, int depth) {
    const double length_m = (last.point - first.point).norm();
    const double ball_m = ballSlack(first, last, length_m);
    if (ball_m > 0) {
        return ball_m;
    }

    const double core_m = sharedSlack(corridor, owner, first, last, deadline);
    if (core_m > 0 || depth == 0) {
        return core_m;
    }

    // 分居两个单元时，先试两端见证分别覆盖半弦，扣除浮点中点与理论中点的距离上界。

    deadline.obstacle();
    const Vec3 point = first.point + 0.5 * (last.point - first.point);
    constexpr double roundoff_factor = 32;
    const double rounding_m = roundoff_factor * hull::eps * (1 + length_m + point.cwiseAbs().maxCoeff());
    const double first_m = coreSlack(corridor, first.hint, first.point, point, deadline);
    const double last_m = coreSlack(corridor, last.hint, point, last.point, deadline);
    if (std::min(first_m, last_m) > rounding_m) {
        return std::min(first_m, last_m) - rounding_m;
    }

    // 中点实测只能否决，两个子区间都获证才返回正半径。

    int hint = owner;
    const double phi_m = HullAccess::query(corridor, point, hint, deadline).value;
    const ChordEnd middle{point, phi_m, hint};
    if (!middle.isValid() || middle.phi_m >= -rounding_m) {
        return 0;
    }
    const double left_m = first_m > rounding_m ? first_m : chordSlack(corridor, first, middle, hint, deadline, depth - 1);
    if (!(left_m > 0)) {
        return 0;
    }
    const double right_m = last_m > rounding_m ? last_m : chordSlack(corridor, middle, last, hint, deadline, depth - 1);
    return std::min(left_m, right_m) - rounding_m;
}

/**
 * @brief 按实际端点位移扣除旧证书余量，余量不足时验证新弦。
 * @param[in] sweep 当前松弛轮，左邻采用已接受位置，右邻采用原位置。
 * @param[in] index 待更新的内部节点。
 * @param[in] trial 候选世界点及其场上界（米）。
 * @param[out] left_m 新入弦的剩余扰动半径（米）。
 * @param[out] right_m 新出弦的剩余扰动半径（米）。
 * @return 两侧都获证时为真，拒绝时不提交任何一侧的缓存，超时中断。
 */
inline bool checkLinks(const Sweep& sweep, std::size_t index, ChordEnd trial, double& left_m, double& right_m) {
    const auto& nodes = sweep.nodes;
    const auto& layout = sweep.layout;
    const auto& owners = sweep.reference.owners;
    constexpr double rounding = 16 * hull::eps;
    const double displacement_m = (trial.point - sweep.points[index]).norm();
    const auto remaining = [&](double slack_m) {
        return slack_m - displacement_m - rounding * (1 + slack_m + displacement_m);
    };
    left_m = remaining(nodes[index - 1].outgoing_slack_m);
    right_m = remaining(nodes[index].outgoing_slack_m);

    // 端点移动引起的任意弦内点位移不大于该端点位移。

    if (!(left_m > 0)) {
        const ChordEnd left{sweep.next[index - 1], nodes[index - 1].jet.value, nodes[index - 1].hint};
        left_m = chordSlack(layout.corridor, left, trial, owners[index - 1], layout.deadline, chord_depth_limit);
        if (!(left_m > 0)) {
            return false;
        }
    }
    if (!(right_m > 0)) {
        const ChordEnd right{sweep.points[index + 1], nodes[index + 1].jet.value, nodes[index + 1].hint};
        right_m = chordSlack(layout.corridor, trial, right, owners[index], layout.deadline, chord_depth_limit);
    }
    return right_m > 0;
}

/**
 * @brief 在世界系沿试探步回溯，节点深度和相邻整弦都合格后才提交。
 * @param[in,out] sweep 借用本轮的独占位置、场缓存与时限。
 * @param[in] index 内部节点编号。
 * @param[in] step 初始位移（米）。
 * @return 接受移动时为真，耗尽重试保留原点，超时中断。
 */
inline bool advance(Sweep& sweep, std::size_t index, Vec3 step) {
    constexpr int max_attempts = 10;
    const auto& layout = sweep.layout;
    const auto& origin = sweep.points[index];
    auto& node = sweep.nodes[index];
    const double ceiling_m = std::max(node.jet.value, -layout.centering.min_clearance);
    for (int attempt = 0; attempt < max_attempts; ++attempt) {
        if (attempt > 0) {
            layout.deadline.check();
        }
        const Vec3 trial = origin + step;
        Node candidate = node;
        if (!defer(trial, origin, layout.centering.preferred_clearance, candidate)) {
            candidate.jet = HullAccess::query(layout.corridor, trial, candidate.hint, layout.deadline);
            candidate.is_deferred = false;
        }

        // 延迟值、见证和两侧余量必须随坐标一起提交，拒绝点不能污染下一次回溯。

        double left_m = 0;
        if (candidate.isValid() && candidate.jet.value <= ceiling_m &&
            checkLinks(sweep, index, {trial, candidate.jet.value, candidate.hint}, left_m, candidate.outgoing_slack_m)) {
            sweep.next[index] = trial;
            sweep.nodes[index - 1].outgoing_slack_m = left_m;
            node = candidate;
            return true;
        }
        step *= 0.5;
    }
    return false;
}

/**
 * @brief 按弦长加权平滑并将负梯度投影到切向的正交平面。
 * @param[in,out] sweep 本轮旧点列、退火增益及独占的下一轮世界坐标与缓存。
 * @param[in] index 内部点编号。
 * @return 仍需迭代时为真，超时或非有限步长中断。
 */
inline bool relaxNode(Sweep& sweep, std::size_t index) {
    const auto& node = sweep.nodes[index];
    const auto& config = sweep.layout.centering;
    sweep.next[index] = sweep.points[index];
    const Vec3 left = sweep.points[index] - sweep.points[index - 1];
    const Vec3 right = sweep.points[index + 1] - sweep.points[index];
    const double incoming_m = left.norm();
    const double outgoing_m = right.norm();
    if (sweep.reference.pinned[index] || left.dot(right) <= reversal_cosine * incoming_m * outgoing_m) {
        return false;
    }

    // 饱和时不读取可能已经延迟的梯度。短边限制位移以免相邻节点交换。

    const double deficit_m = std::max(0.0, config.preferred_clearance + node.jet.value);
    const Vec3 smooth = (incoming_m * right - outgoing_m * left) / (incoming_m + outgoing_m);

    // 离散拉普拉斯随两侧弦长乘积增长，用参考长度归一化。末轮消除相邻法向噪声。

    const double scale_m = config.smoothing_length;
    const double weight = sweep.is_final ? 1.0 : std::min(1.0, scale_m * scale_m / (incoming_m * outgoing_m));
    Vec3 step = config.smooth_weight * weight * smooth;
    if (deficit_m > 0 && sweep.gain > 0) {
        const Vec3 tangent = (left / incoming_m + right / outgoing_m).normalized();
        const Vec3 normal = node.jet.gradient - tangent.dot(node.jet.gradient) * tangent;
        step -= sweep.gain * deficit_m * normal;
    }

    // 将两个端点的各自位移限制到短弦的一半以内。

    constexpr double convergence_m = 1e-10;
    constexpr double max_fraction = 0.4;
    const double size_m = step.norm();
    if (!std::isfinite(size_m)) {
        throw Failure{Status::NumericalFailure, "non-finite centering step"};
    }
    if (size_m < convergence_m) {
        return deficit_m > 0 && sweep.gain > 0;
    }
    step *= std::min(1.0, max_fraction * std::min(incoming_m, outgoing_m) / size_m);
    return advance(sweep, index, step);
}

/**
 * @brief 仅对主弦规整节点执行同步松弛，固定首尾及原始反向折返点。
 * @param[in] layout 世界走廊和居中约束。
 * @param[in] reference 带归属的保护弦。
 * @param[in,out] points 从原始保护点开始的世界坐标（米）。
 * @param[in,out] nodes 与保护点对齐的独占缓存，沿用分段实测值，延迟项在统计前实查。
 * @return 无返回值，超时或节点不在走廊内时中断。
 */
inline void relax(const Layout& layout, const Reference& reference, std::vector<Vec3>& points,
                  std::vector<Node>& nodes) {
    auto next = points;
    Sweep sweep{layout, points, reference, nodes, next};
    if (!sweep.isValid()) {
        throw Failure{Status::NumericalFailure, "inconsistent centering state"};
    }
    for (const auto& node : nodes) {
        layout.deadline.obstacle();
        if (!node.isValid()) {
            throw Failure{Status::VerificationFailed, "protected point outside corridor"};
        }
    }

    // 用旧位置计算松弛步，按从左至右的提交次序复核相邻弦。

    const int passes = layout.centering.iterations;
    for (int pass = 0; pass < passes; ++pass) {
        layout.deadline.check();
        const double fade = std::min(1.0, 2.0 * (passes - pass) / passes);
        constexpr double residual_gain = 0.6;
        const bool is_final = pass + 1 == passes && passes > 1;
        const double gain = layout.centering.center_weight * std::lerp(residual_gain, 1.0, fade * fade * fade);
        sweep.gain = is_final ? 0.0 : gain;
        sweep.is_final = is_final;
        bool moving = false;
        for (std::size_t index = 1; index + 1 < points.size(); ++index) {
            layout.deadline.obstacle();
            moving |= relaxNode(sweep, index);
        }
        points.swap(next);
        if (!moving) {
            break;
        }
    }
}

/**
 * @brief 复核每个最终节点的实际深度和非退化弧长。
 * @param[in] layout 借用的世界走廊和时限。
 * @param[out] reference 输出未松弛保护折线，保留供插点回退使用。
 * @return 自有居中折线（米），数值退化、点不在内域或超时中断。
 */
inline CenteredPath center(const Layout& layout, Reference& reference) {
    std::vector<Node> nodes;
    reference = naturalPath(layout, nodes);
    if (!reference.isValid()) {
        throw Failure{Status::InvalidInput, "invalid protection chain"};
    }
    CenteredPath path;
    path.points = reference.points;
    relax(layout, reference, path.points, nodes);

    // 把延迟上界还原为实测值，检查严格内接后才发布。

    path.arc_lengths.resize(nodes.size());
    path.clearances.resize(nodes.size());
    for (std::size_t index = 0; index < nodes.size(); ++index) {
        layout.deadline.obstacle();
        auto& node = nodes[index];
        const auto& point = path.points[index];
        if (node.is_deferred) {
            node.jet = HullAccess::query(layout.corridor, point, node.hint, layout.deadline);
        }
        if (!(node.jet.value < 0) || !std::isfinite(node.jet.value)) {
            throw Failure{Status::VerificationFailed, "centered point outside corridor"};
        }
        path.clearances[index] = -node.jet.value;
        if (index > 0) {
            const double length_m = (point - path.points[index - 1]).norm();
            const double total_m = path.total_length + length_m;
            if (!(total_m > path.total_length) || !std::isfinite(total_m)) {
                throw Failure{Status::NumericalFailure, "unresolved centered chord"};
            }
            path.total_length = total_m;
            path.arc_lengths[index] = total_m;
        }
    }
    layout.deadline.check();
    path.status = Status::Success;
    return path;
}

} // namespace SmoothUnion::detail::spline

namespace SmoothUnion {

/**
 * @brief 从有序主单元构造居中航点，保护相邻整弦严格内接，另行认证插值样条。
 * @param[in] corridor 非空只读走廊，调用期间须保持有效。
 * @param[in] options 居中参数（米、毫秒）。
 * @param[in] segments 保护弦规整参数，可由样条配置的 segmentOptions() 提取。
 * @return 调用方独占的世界点列、弧长和深度（米），失败时仅返回状态、诊断及耗时。
 */
inline CenteredPath buildCenteredPath(const Corridor& corridor, const CenteredPathOptions& options = {},
                                      const SegmentOptions& segments = {}) {
    namespace init = detail::spline;
    const auto start = detail::Clock::now();
    CenteredPath result;
    detail::runSpline(result, "centering deadline exceeded", [&] {
        if (!options.isValid() || !segments.isValid() || corridor.empty()) {
            throw detail::Failure{Status::InvalidInput, "invalid centering options or empty corridor"};
        }
        detail::Deadline deadline(options.budget_ms, start);
        deadline.check();
        const init::Layout layout{corridor, segments, options, init::max_path_points - 1, deadline};
        init::Reference reference;
        result = init::center(layout, reference);
    });
    result.elapsed_ms = detail::elapsedMs(start);
    return result;
}

} // namespace SmoothUnion
