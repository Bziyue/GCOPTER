#pragma once

#include "spline/Centering.hpp"
#include "spline/Pullback.hpp"

namespace SmoothUnion::detail::spline {

/**
 * @brief 检查边界的世界系一至三阶导数。
 * @param[in] boundary 起止导数（米、秒制），不随样条阶数改变单位。
 * @return 全部有限时为真。
 */
inline bool validBoundary(const Boundary& boundary) {
    return boundary.start.v.allFinite() && boundary.end.v.allFinite() &&
           boundary.start.a.allFinite() && boundary.end.a.allFinite() &&
           boundary.start.j.allFinite() && boundary.end.j.allFinite();
}

/**
 * @brief 按主单元分段，独立限制居中预算，随后按动力学赋时。
 * @tparam Order 三维样条次数（3、5 或 7）。
 * @param[in] context 本次构造的世界系走廊与总时限。
 * @param[in] boundary 世界系起止导数（米、秒制）。
 * @param[out] result 固定两端的居中航点和逐段正时长（秒）。
 * @return 原始保护弦，供未获证段细化；超时、超容量或退化时中断。
 */
template <int Order>
Reference seed(const Context& context, const Boundary& boundary, SplineInitResult<Order>& result) {
    const auto& options = context.options;
    const auto budget_ms = std::min(options.centering.budget_ms, options.budget_ms);
    Deadline timer(budget_ms, context.start);
    timer.check();
    const auto limit = std::min(max_path_points - 1, segmentLimit(options));
    const Layout layout{context.corridor, options.segmentOptions(), options.centering, limit, timer};
    Reference reference;
    auto path = center(layout, reference);

    // 赋时基于松弛后的真实弦长，原保护点不随优化移动。

    result.waypoints = std::move(path.points);
    result.durations = timing(result.waypoints, path.arc_lengths, boundary, options.nominal_speed,
                              Order, context.deadline);
    return reference;
}

/**
 * @brief 优先在当前航点之间取安全中点，切角时回到原主单元保护弦。
 * @param[in] context 世界场与时限。
 * @param[in] first 当前段起点（米）。
 * @param[in] last 当前段终点（米）。
 * @param[in] chord 原保护弦、主单元见证及长度。
 * @return 严格内接且两侧弦长可分辨的点，超时或无可用点时中断。
 */
inline Vec3 safeMiddle(const Context& context, const Vec3& first, const Vec3& last, const Chord& chord) {
    const auto& corridor = context.corridor;
    int hint = chord.witness;
    const auto sample = [&](const Vec3& point) {
        const double value_m = HullAccess::query(corridor, point, hint, context.deadline).value;
        return ChordEnd{point, value_m, hint};
    };
    const ChordEnd start = sample(first);
    const ChordEnd end = sample(last);
    if (!start.isValid() || !end.isValid()) {
        throw Failure{Status::NumericalFailure, "invalid midpoint endpoints"};
    }
    const auto connects = [&](ChordEnd middle) {
        return middle.point != first && middle.point != last && middle.isValid() &&
               chordSlack(corridor, start, middle, chord.witness, context.deadline, chord_depth_limit) > 0 &&
               chordSlack(corridor, middle, end, chord.witness, context.deadline, chord_depth_limit) > 0;
    };
    const Vec3 midpoint = first + 0.5 * (last - first);
    const ChordEnd current = sample(midpoint);
    const double target_m = std::max(context.margin_m, context.options.centering.min_clearance);
    if (current.phi_m <= -target_m && connects(current)) {
        return midpoint;
    }

    // 原保护中点也必须能接到拉回后的实际端点，极窄时只要求严格内接。

    const Vec3 original = chord.first + 0.5 * (chord.last - chord.first);
    if (HullAccess::repair(corridor, chord.witness, original, context.deadline).value < 0 &&
        connects(sample(original))) {
        return original;
    }
    if (connects(current)) {
        return midpoint;
    }
    throw Failure{Status::NumericalFailure, "unresolved protected midpoint"};
}

/**
 * @brief 只二分未获证原段，保持保护弦归属、已接受航点和每个原段的总秒数。
 * @tparam Order 三维样条次数（3、5 或 7）。
 * @param[in] context 走廊、余量和总时限。
 * @param[in] assessment 与当前段数一致的失败标记。
 * @param[in,out] reference 同步细分的世界系保护弦（米）。
 * @param[in,out] result 逐段插点并平分时长后的样条输入。
 * @return 无返回值，中点不可分辨或超时中断。
 */
template <int Order>
void refine(const Context& context, const Assessment& assessment, Reference& reference,
            SplineInitResult<Order>& result) {
    Reference refined;
    std::vector<Vec3> points{result.waypoints.front()};
    std::vector<double> times;
    refined.points.push_back(reference.points.front());
    refined.pinned.push_back(reference.pinned.front());

    // 新的二分点可移动，原有端点和反向尖点按原索引继承固定约束。

    for (std::size_t index = 0; index < result.durations.size(); ++index) {
        context.deadline.check();
        const auto& first = reference.points[index];
        const auto& last = reference.points[index + 1];
        const int owner = reference.owners[index];
        double time_s = result.durations[index];
        if (assessment.failed[index]) {
            const Chord chord{first, last, owner, (last - first).norm()};
            points.push_back(safeMiddle(context, result.waypoints[index], result.waypoints[index + 1], chord));
            refined.points.push_back(first + 0.5 * (last - first));
            refined.owners.push_back(owner);
            refined.pinned.push_back(false);
            time_s *= 0.5;
            times.push_back(time_s);
        }
        points.push_back(result.waypoints[index + 1]);
        refined.points.push_back(last);
        refined.pinned.push_back(reference.pinned[index + 1]);
        refined.owners.push_back(owner);
        times.push_back(time_s);
    }

    // 只有整轮细分成功后才替换输入。

    result.waypoints.swap(points);
    result.durations.swap(times);
    reference = std::move(refined);
    ++result.refinement_rounds;
}

/**
 * @brief 先尝试不改变拓扑的稀疏拉回，必要时才插点重求解。
 * @tparam Order 三维样条次数（3、5 或 7）。
 * @param[in] context 当前世界场、余量和总时限。
 * @param[in] boundary 端点导数（米、秒制）。
 * @param[in,out] result 独占求解器与最终诊断。
 * @return 无返回值，资源或数值失败中断，修复轮次耗尽保留未获证样条。
 */
template <int Order>
void initialize(const Context& context, const Boundary& boundary, SplineInitResult<Order>& result) {
    const auto& options = context.options;
    auto reference = seed(context, boundary, result);
    solve(result, boundary, context.deadline);
    retime(result, context.deadline);

    // 初解获证时不分配反传工作区，所有试探均需独立连续复核。

    auto assessment = assess(context, result.spline);
    while (!assessment.proof) {
        if (result.pullback_steps < options.max_pullback_steps) {
            pullback(context, reference, result, assessment);
        }
        if (assessment.proof || result.refinement_rounds >= options.max_refinement_rounds) {
            break;
        }
        const auto next = result.durations.size() + assessment.failures;
        if (next > options.max_segments || assessment.failures == 0) {
            break;
        }
        if (next > segmentLimit(options) || next >= max_path_points) {
            throw Failure{Status::Capacity, "refinement exceeds verification capacity"};
        }
        refine(context, assessment, reference, result);
        solve(result, boundary, context.deadline);
        assessment = assess(context, result.spline);
    }

    // 只为最终输出做统计与失败段峰值诊断。

    diagnose(context, assessment, result);
    if (!result.feasible) {
        result.message = "continuous clearance not certified within repair limits";
    }
    context.deadline.check();
    result.status = Status::Success;
}

} // namespace SmoothUnion::detail::spline

namespace SmoothUnion {

/**
 * @brief 自主单元保护折线生成居中初始样条，使用 Bézier 凸包驱动连续认证与修复。
 * @tparam Order 多项式次数，仅支持 3、5、7。
 * @param[in] corridor 调用期间有效的只读走廊，主单元给出首末位置（世界系，米）。
 * @param[in] boundary 世界系起末导数（米、秒制），默认静止。
 * @param[in] options 分段、居中、赋时和恢复参数，总时限以毫秒计。
 * @return 自有样条（零时刻起）与诊断；失败不发布部分解，成功时仍须检查 feasible。
 */
template <int Order>
SplineInitResult<Order> initializeSpline(const Corridor& corridor,
                                        const SplineTrajectory::BoundaryConditions<3>& boundary = {},
                                        const SplineInitOptions& options = {}) {
    namespace init = detail::spline;
    const auto start = detail::Clock::now();
    SplineInitResult<Order> result;
    detail::runSpline(result, "spline initialization deadline exceeded", [&] {
        if (!options.isValid() || corridor.empty() || !init::validBoundary(boundary)) {
            throw detail::Failure{Status::InvalidInput, "invalid spline options, boundary or corridor"};
        }

        // 阶段时限均受本次总时限约束，仅在检查后移动完整解。

        detail::Deadline deadline(options.budget_ms, start);
        const init::Context context{corridor, options, deadline, start,
                                    std::max(options.safety_margin, options.hull.safety_margin)};
        SplineInitResult<Order> candidate;
        init::initialize(context, boundary, candidate);
        result = std::move(candidate);
    });
    result.elapsed_ms = detail::elapsedMs(start);
    return result;
}

} // namespace SmoothUnion
