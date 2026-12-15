#pragma once

#include "SplineHull.hpp"
#include <new>
#include <numeric>
#include <utility>

namespace SmoothUnion {

/** @brief 将多项式次数映射为对应的三维最小导数样条。 */
template <int Order>
struct SplineForOrder {
    static_assert(Order == 3 || Order == 5 || Order == 7, "SmoothUnion spline order must be 3, 5 or 7");
};

template <>
struct SplineForOrder<3> {
    using type = SplineTrajectory::CubicSplineND<3>;
};

template <>
struct SplineForOrder<5> {
    using type = SplineTrajectory::QuinticSplineND<3>;
};

template <>
struct SplineForOrder<7> {
    using type = SplineTrajectory::SepticSplineND<3>;
};

template <int Order>
using SplineOfOrder = typename SplineForOrder<Order>::type;

/** @brief 骨架的长度和场深度以米计，弧长重采样后固定两端。 */
struct CenteredPathOptions {
    double preferred_clearance = 0.75; ///< 到达此场深度后停止居中推力。
    double sample_spacing = 0.45;
    int iterations = 16;
    double center_weight = 0.55;
    double smooth_weight = 0.45;
    double min_clearance = 0.02; ///< 原本更浅的点不允许变浅。
    double budget_ms = 50.0;

    /** @brief 校验骨架参数。 @return 深度有序、权重非负、间距和预算有效时为真。 */
    bool isValid() const {
        return std::isfinite(preferred_clearance) && preferred_clearance >= min_clearance &&
               std::isfinite(min_clearance) && min_clearance > 0 &&
               std::isfinite(sample_spacing) && sample_spacing > 0 && iterations >= 0 &&
               std::isfinite(center_weight) && center_weight >= 0 &&
               std::isfinite(smooth_weight) && smooth_weight >= 0 &&
               std::isfinite(budget_ms) && budget_ms > 0;
    }
};

/** @brief 居中后的世界折线，弧长及实测场深度与点逐项对应。 */
struct CenteredPath {
    Status status = Status::InvalidInput;
    std::string message;
    std::vector<Vec3> points;
    std::vector<double> arc_lengths;
    std::vector<double> clearances;
    double total_length = 0;
    double elapsed_ms = 0;

    /** @brief 检查骨架构造状态。 @return 成功时为真。 */
    explicit operator bool() const {
        return status == Status::Success;
    }
};

/** @brief 样条初值参数，长度以米、速度以米每秒、转角以弧度计。 */
struct SplineInitOptions {
    CenteredPathOptions centering;
    double nominal_speed = 3.0;
    double min_segment_length = 0.8;
    double max_segment_length = 4.5;
    double clearance_length_ratio = 3.2;
    double max_turn_rad = 0.55;
    double max_adjacent_ratio = 2.0;
    double safety_margin = 0.0; ///< 要求的场深度，与建图时的障碍膨胀量相互独立。
    int check_samples_per_segment = 10;
    int max_refinement_rounds = 4;
    std::size_t max_segments = 160;
    double budget_ms = 100.0; ///< 包含居中、求解和校验。

    SplineHullCertOptions hull; ///< 与外层安全余量取较大值，受总时限约束。

    /** @brief 校验样条参数。 @return 分段、时限及求解器行数范围均有效时为真。 */
    bool isValid() const {
        for (double value : {nominal_speed, min_segment_length, max_segment_length, clearance_length_ratio,
                             max_turn_rad, max_adjacent_ratio, budget_ms}) {
            if (!std::isfinite(value) || value <= 0) {
                return false;
            }
        }
        return centering.isValid() && hull.isValid() && min_segment_length <= max_segment_length && max_adjacent_ratio >= 1 &&
               std::isfinite(safety_margin) && safety_margin >= 0 && check_samples_per_segment >= 2 &&
               max_refinement_rounds >= 0 && max_segments > 0 &&
               max_segments <= std::numeric_limits<int>::max() / 8;
    }
};

/** @brief 初始样条和最后一轮校验结果，成功构造与连续认证分别报告。 */
template <int Order>
struct SplineInitResult {
    Status status = Status::InvalidInput;
    std::string message;
    SplineOfOrder<Order> spline;
    std::vector<Vec3> waypoints;
    std::vector<double> durations;
    double max_phi = 0;
    double median_clearance = 0;
    double min_clearance = 0;
    int refinement_rounds = 0;
    bool feasible = false;
    bool polytope_certified = false;
    bool field_certified = false;
    double max_phi_bound = detail::infinity;
    std::size_t certified_pieces = 0;
    int max_subdivision_depth = 0;
    double elapsed_ms = 0;

    /** @brief 检查求解状态。 @return 产出有效样条时为真，另查 feasible 判断连续可行性。 */
    explicit operator bool() const {
        return status == Status::Success;
    }
};

namespace detail::spline {

using Boundary = SplineTrajectory::BoundaryConditions<3>;
inline constexpr std::size_t max_path_points = 65536;
inline constexpr std::size_t max_checks = 262144;

/** @brief 分配前同时限制段数与逐段采样量（含两端）。 @param options 初始化参数。 @return 可校验的最大段数。 */
inline std::size_t segmentLimit(const SplineInitOptions& options) {
    return std::min(options.max_segments, max_checks / (static_cast<std::size_t>(options.check_samples_per_segment) + 1));
}

/** @brief 按累计弧长线性插值。 @param path 非退化折线。 @param s 弧长。 @return 精确保留两端的世界点。 */
inline Vec3 at(const CenteredPath& path, double s) {
    if (s <= 0) {
        return path.points.front();
    }
    if (s >= path.total_length) {
        return path.points.back();
    }
    const auto& arc = path.arc_lengths;
    const auto i = std::upper_bound(arc.begin(), arc.end(), s) - arc.begin();
    const double t = (s - arc[i - 1]) / (arc[i] - arc[i - 1]);
    return path.points[i - 1] + t * (path.points[i] - path.points[i - 1]);
}

/** @brief 追加可分辨的非零弦。 @param path 弧长表。 @param point 新弦终点。 */
inline void append(CenteredPath& path, const Vec3& point) {
    if (!path.points.empty()) {
        const double length = (point - path.points.back()).norm();
        if (length == 0) {
            return;
        }
        const double next = path.total_length + length;
        if (!(next > path.total_length) || !std::isfinite(next)) {
            throw Failure{Status::NumericalFailure, "unresolved path length"};
        }
        path.total_length = next;
    }
    path.points.push_back(point);
    path.arc_lengths.push_back(path.total_length);
}

/** @brief 先检查数量再转整数。 @param count 估算的分段数。 @return 向上取整的正段数。 */
inline int subdivisions(double count) {
    if (!(count < std::numeric_limits<int>::max())) {
        throw Failure{Status::Capacity, "sampling resolution exceeds index range"};
    }
    return std::max(1, static_cast<int>(std::ceil(count)));
}

/**
 * @brief 每条细弦的两端都在同一个主单元的凸内核，弧长插值不会跨越单元接缝切角。
 * @param corridor 带有三次引导线的走廊。
 * @param spacing 目标间距。
 * @param deadline 居中时限。
 * @return 分段近似等弧长采样点，保留原接缝和段内反向折返点。
 */
inline std::vector<Vec3> resample(const Corridor& corridor, double spacing, Deadline& deadline) {
    CenteredPath table;
    std::vector<std::size_t> seams;
    seams.reserve(corridor.spine().size());
    append(table, corridor.spine().front().front());
    for (const auto& c : corridor.spine()) {
        deadline.check();
        const double polygon = (c[1] - c[0]).norm() + (c[2] - c[1]).norm() + (c[3] - c[2]).norm();
        const int n = std::max(12, subdivisions(4 * polygon / spacing));
        if (static_cast<std::size_t>(n) > max_path_points - table.points.size()) {
            throw Failure{Status::Capacity, "spine sampling capacity exceeded"};
        }
        for (int j = 1; j < n; ++j) {
            deadline.obstacle();
            const double t = static_cast<double>(j) / n;
            const double u = 1 - t;
            append(table, c[0] + t * (3 * u * u * (c[1] - c[0]) + 3 * u * t * (c[2] - c[0]) +
                                       t * t * (c[3] - c[0])));
        }
        append(table, c[3]);
        seams.push_back(table.points.size() - 1);
    }
    std::vector<Vec3> points{table.points.front()};
    points.reserve(table.points.size() / 4 + seams.size() + 1);
    std::size_t seam = 0;
    std::size_t segment = 1;
    double begin = 0;
    for (std::size_t i = 1; i < table.points.size(); ++i) {
        deadline.obstacle();
        const auto& q = table.points;
        while (seams[seam] < i) {
            ++seam;
        }
        if (i < seams[seam] && (q[i] - q[i - 1]).dot(q[i + 1] - q[i]) >= 0) {
            continue;
        }
        const double end = table.arc_lengths[i];
        const int n = subdivisions((end - begin) / spacing);
        if (static_cast<std::size_t>(n) > max_path_points - points.size()) {
            throw Failure{Status::Capacity, "centered path capacity exceeded"};
        }
        for (int j = 1; j < n; ++j) {
            deadline.obstacle();
            const double s = std::lerp(begin, end, static_cast<double>(j) / n);
            const auto& arc = table.arc_lengths;
            while (segment < i && arc[segment] <= s) {
                ++segment;
            }
            const double t = (s - arc[segment - 1]) / (arc[segment] - arc[segment - 1]);
            points.push_back(q[segment - 1] + t * (q[segment] - q[segment - 1]));
        }
        points.push_back(q[i]);
        begin = end;
    }
    return points;
}

/**
 * @brief 法向推力与按相邻弦长加权的弹性平滑同步更新，回溯限制场值。
 * @param corridor 解析场。
 * @param points 等弧长采样点，首尾固定。
 * @param options 居中参数。
 * @param deadline 居中时限。
 * @return 最后接受位置的场微分，直接用于清距统计。
 */
inline std::vector<FieldJet> relax(const Corridor& corridor, std::vector<Vec3>& points,
                                   const CenteredPathOptions& options, Deadline& deadline) {
    auto next = points;
    std::vector<FieldJet> jets(points.size());
    std::vector<int> hints(points.size());
    std::vector<unsigned char> deferred(points.size(), 0);
    int hint = -1;
    for (std::size_t i = 0; i < points.size(); ++i) {
        deadline.check();
        jets[i] = HullAccess::query(corridor, points[i], hint, deadline);
        hints[i] = hint;
    }
    for (int pass = 0; pass < options.iterations; ++pass) {
        deadline.check();
        bool converged = true;
        // 后半程逐渐交给弹性平滑，降低相邻单元法向交替对高阶导数的激励。
        const double fade = std::min(1.0, 2.0 * (options.iterations - pass) / options.iterations);
        for (std::size_t i = 1; i + 1 < points.size(); ++i) {
            if ((i & 7) == 0) {
                deadline.check();
            }
            const Vec3& q = points[i];
            next[i] = q;
            const Vec3 left = q - points[i - 1];
            const Vec3 right = points[i + 1] - q;
            const double a = left.norm();
            const double b = right.norm();
            if (a == 0 || b == 0 || left.dot(right) <= -0.99 * a * b) {
                continue;
            }
            const auto& jet = jets[i];
            const double deficit = std::max(0.0, options.preferred_clearance + jet.value);
            const Vec3 smooth = (a * right - b * left) / (a + b);
            Vec3 step = options.smooth_weight * smooth;
            if (deficit > 0 && options.center_weight > 0) {
                const Vec3 tangent = (left / a + right / b).normalized();
                const Vec3 normal = jet.gradient - tangent.dot(jet.gradient) * tangent;
                step -= fade * fade * fade * options.center_weight * deficit * normal;
                // 推力随轮次衰减，当前抵消不代表下一轮也静止。
                converged = false;
            }
            const double size = step.norm();
            if (!std::isfinite(size)) {
                throw Failure{Status::NumericalFailure, "non-finite centering step"};
            }
            if (size < 1e-10) {
                continue;
            }
            step *= std::min(1.0, 0.4 * std::min(a, b) / size);
            converged = false;
            for (int retry = 0; retry < 10; ++retry) {
                if (retry != 0) {
                    deadline.check();
                }
                const Vec3 trial = q + step;
                // 1-Lipschitz 球仍完全位于推力饱和区时，只传播场值上界。退出球时立即恢复精确查询。
                if (deficit == 0 && trial.cwiseAbs().maxCoeff() < high_coord_threshold) {
                    const double movement = (trial - q).norm();
                    const double roundoff = 32 * hull::eps * (1 + std::abs(jet.value) + movement);
                    // 每次都向上扩张。若移动距离接近场值本身的 ULP，必须实查。
                    const double upper = (jet.value + movement) + (1e-8 + roundoff);
                    if (movement > roundoff && upper < -options.preferred_clearance) {
                        next[i] = trial;
                        jets[i].value = upper;
                        deferred[i] = 1;
                        break;
                    }
                }
                hint = hints[i];
                const auto candidate = HullAccess::query(corridor, trial, hint, deadline);
                if (candidate.value < 0 && candidate.value <= std::max(jet.value, -options.min_clearance)) {
                    next[i] = trial;
                    jets[i] = candidate;
                    hints[i] = hint;
                    deferred[i] = 0;
                    break;
                }
                step *= 0.5;
            }
        }
        points.swap(next);
        if (converged) {
            break;
        }
    }
    for (std::size_t i = 0; i < points.size(); ++i) {
        if (deferred[i]) {
            deadline.check();
            jets[i] = HullAccess::query(corridor, points[i], hints[i], deadline);
        }
    }
    return jets;
}

} // namespace detail::spline

/**
 * @brief 从走廊引导线构造居中骨架，实测每个节点的场深度。
 * @param corridor 非空走廊。
 * @param options 居中迭代及采样配置。
 * @return 成功时包含折线、累计弧长和深度，失败时仅返回状态、原因及耗时。
 */
inline CenteredPath buildCenteredPath(const Corridor& corridor, const CenteredPathOptions& options = {}) {
    const auto start = detail::Clock::now();
    CenteredPath result;
    detail::runSpline(result, "centering deadline exceeded", [&] {
        if (!options.isValid() || corridor.empty() || corridor.spine().empty()) {
            throw detail::Failure{Status::InvalidInput, "invalid centering options or empty corridor"};
        }
        detail::Deadline deadline(options.budget_ms, start);
        auto points = detail::spline::resample(corridor, options.sample_spacing, deadline);
        const auto jets = detail::spline::relax(corridor, points, options, deadline);
        CenteredPath path;
        path.points.reserve(points.size());
        path.arc_lengths.reserve(points.size());
        path.clearances.reserve(points.size());
        for (std::size_t i = 0; i < points.size(); ++i) {
            deadline.check();
            const double depth = -jets[i].value;
            if (!(depth > 0) || !std::isfinite(depth)) {
                throw detail::Failure{Status::VerificationFailed, "centered point outside corridor"};
            }
            detail::spline::append(path, points[i]);
            if (path.clearances.size() < path.points.size()) {
                path.clearances.push_back(depth);
            }
        }
        if (path.points.size() < 2) {
            throw detail::Failure{Status::NumericalFailure, "degenerate centered path"};
        }
        deadline.check();
        path.status = Status::Success;
        result = std::move(path);
    });
    result.elapsed_ms = detail::elapsedMs(start);
    return result;
}

namespace detail::spline {

/** @brief 计算相邻弦转角。 @param a 入弦。 @param b 出弦。 @return 弧度，退化弦按零处理。 */
inline double turn(const Vec3& a, const Vec3& b) {
    return std::atan2(a.cross(b).norm(), a.dot(b));
}

/**
 * @brief 双向限制相邻弧长比，再用统一倍率在段长上下界内恢复总长。
 * @param knots 待调整的弧长节点，首尾不动。
 * @param options 初始分段约束。
 * @param deadline 初始化时限。
 */
inline void balance(std::vector<double>& knots, const SplineInitOptions& options, Deadline& deadline) {
    const std::size_t n = knots.size() - 1;
    const double total = knots.back();
    const double lower = std::min(options.min_segment_length, total / n);
    const double upper = options.max_segment_length;
    std::vector<double> lengths;
    bool balanced = true;
    for (std::size_t i = 0; i < n; ++i) {
        deadline.obstacle();
        const double ds = knots[i + 1] - knots[i];
        if (!(ds > 0)) {
            throw Failure{Status::NumericalFailure, "unresolved arc interval"};
        }
        const double previous = i == 0 ? ds : lengths.back();
        balanced = balanced && ds >= lower && ds <= upper &&
                   std::max(ds, previous) <= options.max_adjacent_ratio * std::min(ds, previous);
        lengths.push_back(std::clamp(ds, lower, upper));
    }
    if (balanced) {
        return;
    }
    for (std::size_t i = 1; i < n; ++i) {
        deadline.obstacle();
        lengths[i] = std::min(lengths[i], lengths[i - 1] * options.max_adjacent_ratio);
    }
    for (std::size_t i = n - 1; i > 0; --i) {
        deadline.obstacle();
        lengths[i - 1] = std::min(lengths[i - 1], lengths[i] * options.max_adjacent_ratio);
    }
    // 同一倍率缩放再逐项夹紧只会减小相邻比。先按弧长总和确定倍率区间。
    double lo = 0;
    double hi = (total / n) / *std::min_element(lengths.begin(), lengths.end());
    for (int pass = 0; pass < 48; ++pass) {
        const double mid = std::midpoint(lo, hi);
        double sum = 0;
        for (double length : lengths) {
            deadline.obstacle();
            sum += std::clamp(mid * length, lower, upper);
        }
        if (sum < total) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    for (std::size_t i = 1; i < n; ++i) {
        deadline.obstacle();
        knots[i] = knots[i - 1] + std::clamp(hi * lengths[i - 1], lower, upper);
    }
}

/**
 * @brief 在相邻折返点之间按等代价分段，平衡段长时固定两端。
 * @param path 居中骨架。
 * @param first 起点下标。
 * @param last 终点下标。
 * @param options 初始分段约束。
 * @param order 多项式次数。
 * @param deadline 初始化时限。
 * @param knots 追加分段后的全局弧长节点。
 */
inline void partitionSpan(const CenteredPath& path, std::size_t first, std::size_t last,
                          const SplineInitOptions& options, int order, Deadline& deadline,
                          std::vector<double>& knots) {
    const auto& q = path.points;
    const auto& arc = path.arc_lengths;
    const double total = arc[last] - arc[first];
    const double factor = 1 + 0.05 * (5 - order);
    std::vector<double> cost{0};
    double previous = 0;
    for (std::size_t i = first + 1; i <= last; ++i) {
        deadline.obstacle();
        const double ds = arc[i] - arc[i - 1];
        const double angle = i < last ? turn(q[i] - q[i - 1], q[i + 1] - q[i]) : 0;
        const double width = std::midpoint(path.clearances[i - 1], path.clearances[i]);
        const double length = std::clamp(factor * options.clearance_length_ratio * width,
                                         options.min_segment_length, options.max_segment_length);
        const double bend = std::midpoint(previous, angle) / (factor * options.max_turn_rad);
        cost.push_back(cost.back() + std::min(ds / options.min_segment_length, std::max(ds / length, bend)));
        previous = angle;
    }
    const double minimum = std::max(1.0, std::ceil(total / options.max_segment_length));
    const double maximum = std::max(minimum, std::floor(total / options.min_segment_length));
    double count = std::clamp(std::ceil(cost.back()), minimum, maximum);
    if ((q[last] - q[first]).norm() < 0.5 * total) {
        count = std::max(count, 2.0);
    }
    if (!(count + (knots.size() - 1) <= segmentLimit(options))) {
        throw Failure{Status::Capacity, "initial partition exceeds segment capacity"};
    }
    const auto n = static_cast<std::size_t>(count);
    std::vector<double> local{0};
    std::size_t i = 1;
    for (std::size_t j = 1; j < n; ++j) {
        deadline.obstacle();
        const double target = cost.back() * (static_cast<double>(j) / n);
        while (i + 1 < cost.size() && cost[i] < target) {
            deadline.obstacle();
            ++i;
        }
        const double u = (target - cost[i - 1]) / (cost[i] - cost[i - 1]);
        local.push_back(std::lerp(arc[first + i - 1], arc[first + i], u) - arc[first]);
    }
    local.push_back(total);
    balance(local, options, deadline);
    for (std::size_t j = 1; j < n; ++j) {
        deadline.obstacle();
        knots.push_back(arc[first] + local[j]);
    }
    knots.push_back(arc[last]);
}

/**
 * @brief 强制保留反向折返点，在各区间内独立分配段数。
 * @param path 居中骨架。
 * @param options 初始分段约束。
 * @param order 多项式次数。
 * @param deadline 初始化时限。
 * @return 以米为单位的有序骨架弧长节点。
 */
inline std::vector<double> partition(const CenteredPath& path, const SplineInitOptions& options,
                                     int order, Deadline& deadline) {
    const auto& q = path.points;
    std::vector<double> knots{0};
    std::size_t first = 0;
    for (std::size_t i = 1; i + 1 < q.size(); ++i) {
        deadline.obstacle();
        const Vec3 left = q[i] - q[i - 1];
        const Vec3 right = q[i + 1] - q[i];
        if (left.dot(right) <= -0.99 * left.norm() * right.norm()) {
            partitionSpan(path, first, i, options, order, deadline, knots);
            first = i;
        }
    }
    partitionSpan(path, first, q.size() - 1, options, order, deadline, knots);
    return knots;
}

/**
 * @brief 初次分段和过冲细分后都检查零弦回环，沿骨架二分，已有时长随之平分。
 * @param path 居中骨架。
 * @param knots 有序弧长节点。
 * @param result 待填充航点和对应时长。
 * @param limit 段数上限。
 * @param deadline 初始化时限。
 */
template <int Order>
void sampleKnots(const CenteredPath& path, std::vector<double>& knots, SplineInitResult<Order>& result,
                 std::size_t limit, Deadline& deadline) {
    auto& points = result.waypoints;
    auto& times = result.durations;
    points.clear();
    points.push_back(path.points.front());
    for (std::size_t i = 0; i + 1 < knots.size();) {
        deadline.obstacle();
        const double a = knots[i];
        const double b = knots[i + 1];
        const Vec3 next = at(path, b);
        if ((next - points.back()).norm() > 1e-8 * (b - a)) {
            points.push_back(next);
            ++i;
            continue;
        }
        if (knots.size() - 1 >= limit) {
            throw Failure{Status::Capacity, "loop exceeds segment capacity"};
        }
        const double mid = std::midpoint(a, b);
        if (!(a < mid && mid < b)) {
            throw Failure{Status::NumericalFailure, "unresolved loop interval"};
        }
        knots.insert(knots.begin() + i + 1, mid);
        if (!times.empty()) {
            const double half = times[i] * 0.5;
            times[i] = half;
            times.insert(times.begin() + i + 1, half);
        }
    }
}

/**
 * @brief 巡航时长按局部转角降速，首末端以沿弦的有效速度和二阶预测过渡。
 * @param points 初始航点。
 * @param knots 对应的骨架弧长。
 * @param boundary 世界坐标端点导数。
 * @param speed 名义巡航速度。
 * @param order 多项式次数。
 * @param deadline 初始化时限。
 * @return 逐段正时长，单位秒。
 */
inline std::vector<double> timing(const std::vector<Vec3>& points, const std::vector<double>& knots,
                                  const Boundary& boundary, double speed, int order, Deadline& deadline) {
    const std::size_t n = knots.size() - 1;
    std::vector<double> times;
    double previous = 0;
    for (std::size_t i = 0; i < n; ++i) {
        deadline.obstacle();
        const Vec3 chord = points[i + 1] - points[i];
        const double angle = i + 1 < n ? turn(chord, points[i + 2] - points[i + 1]) : 0;
        const double base = (knots[i + 1] - knots[i]) / speed;
        times.push_back(base * (1 + 0.45 * (previous + angle)));
        previous = angle;
    }
    for (bool start : {true, false}) {
        const auto i = start ? 0 : n - 1;
        const Vec3 tangent = (points[i + 1] - points[i]).normalized();
        const Vec3& velocity = start ? boundary.start.v : boundary.end.v;
        const Vec3& acceleration = start ? boundary.start.a : boundary.end.a;
        const double base = (knots[i + 1] - knots[i]) / speed;
        const double along = velocity.dot(tangent);
        const double lateral = (velocity - along * tangent).norm();
        const double prediction = order == 3 ? 0 : (start ? 1 : -1) * base * acceleration.dot(tangent) / 3;
        const double deficit = std::clamp(1 - (along + prediction - 0.5 * lateral) / speed, -0.3, 1.4);
        const double extra = (0.45 + 0.1 * order) * deficit;
        times[i] *= 1 + extra / (n == 1 ? 2 : 1);
        if (n > 2) {
            times[start ? 1 : n - 2] *= 1 + 0.15 * extra;
        }
    }
    // 极短静止单段按至少 5 cm 的巡航时间起步，避免末端高阶导数相消时放大舍入误差。
    if (n == 1 && order >= 5 && boundary.start.v.isZero(0) && boundary.end.v.isZero(0) &&
        boundary.start.a.isZero(0) && boundary.end.a.isZero(0) &&
        (order < 7 || (boundary.start.j.isZero(0) && boundary.end.j.isZero(0)))) {
        times.front() = std::max(times.front(), 0.05 / speed);
    }
    return times;
}

/**
 * @brief 求解前限制时间正逆幂为正规数。五阶求解器还会预计算六次逆幂。
 * @param times 待求解的段时长。
 * @param deadline 初始化时限。
 */
template <int Order>
void checkTimes(const std::vector<double>& times, Deadline& deadline) {
    constexpr int power = Order == 5 ? 6 : Order;
    static const double lower = std::pow(std::numeric_limits<double>::min(), 1.0 / power);
    for (double t : times) {
        deadline.obstacle();
        if (!(t >= lower && t <= 1 / lower)) {
            throw Failure{Status::NumericalFailure, "unrepresentable spline time powers"};
        }
    }
}

/**
 * @brief 用实际断点时长复核每段插值和受约束的端点导数。
 * @param spline 初次求解或重定时后的样条。
 * @param deadline 初始化时限。
 */
template <int Order>
void checkSolution(const SplineOfOrder<Order>& spline, Deadline& deadline) {
    deadline.check();
    if (!spline.isValid()) {
        throw Failure{Status::NumericalFailure, "invalid spline coefficients or durations"};
    }
    const auto& points = spline.waypoints();
    const auto& bc = spline.boundary();
    for (const auto piece : spline.polynomial()) {
        deadline.obstacle();
        const int i = piece.index();
        const double t = piece.duration();
        for (bool start : {true, false}) {
            const double time = start ? 0 : t;
            const Vec3 target = points.row(start ? i : i + 1).transpose();
            const Vec3 error = piece.evaluateLocal(time) - target;
            constexpr double eps = std::numeric_limits<double>::epsilon();
            if (!error.allFinite() || (error.cwiseAbs().array() > 1e-9 + 8 * eps * target.cwiseAbs().array()).any()) {
                throw Failure{Status::NumericalFailure, "spline waypoint residual too large"};
            }
            if (start ? i != 0 : i + 1 != spline.numSegments()) {
                continue;
            }
            const auto check = [&](int k, const Vec3& expected) {
                const Vec3 residual = piece.evaluateLocal(time, k) - expected;
                const Vec3 tolerance = 1e-8 * expected.cwiseAbs().cwiseMax(1.0);
                if (!residual.allFinite() || (residual.cwiseAbs().array() > tolerance.array()).any()) {
                    throw Failure{Status::NumericalFailure, "spline boundary derivative residual too large"};
                }
            };
            check(1, start ? bc.start.v : bc.end.v);
            if constexpr (Order >= 5) {
                check(2, start ? bc.start.a : bc.end.a);
            }
            if constexpr (Order == 7) {
                check(3, start ? bc.start.j : bc.end.j);
            }
        }
    }
}

/**
 * @brief 在总时间不变的约束下沿能量梯度微调初值，回溯只接受能量下降的分配。
 * @param result 已求解的初值及其时长。
 * @param deadline 初始化时限。
 */
template <int Order>
void retime(SplineInitResult<Order>& result, Deadline& deadline) {
    auto& times = result.durations;
    if (times.size() < 2) {
        return;
    }
    const double total = std::accumulate(times.begin(), times.end(), 0.0);
    SplineOfOrder<Order> candidate;
    std::vector<double> trial(times.size());
    Eigen::VectorXd grad(times.size());
    double energy = result.spline.energy();
    for (int pass = 0; pass < 3; ++pass) {
        deadline.check();
        const auto& spline = result.spline;
        spline.energyDurationGradient(grad);
        const Eigen::Map<const Eigen::VectorXd> current(times.data(), times.size());
        // 剔除加权均值后，增量 ΔTᵢ ∝ −Tᵢ(gᵢ − ḡ) 的和为零。
        const double scale = grad.cwiseAbs().maxCoeff();
        const double mean = grad.dot(current) / total;
        grad.array() -= mean;
        const double peak = grad.cwiseAbs().maxCoeff();
        if (!(energy > 0) || !std::isfinite(energy) || !grad.allFinite() || peak <= 1e-12 * scale) {
            return;
        }
        bool accepted = false;
        for (double step = 0.12; step >= 0.0075; step *= 0.5) {
            deadline.check();
            for (std::size_t i = 0; i < times.size(); ++i) {
                deadline.obstacle();
                trial[i] = times[i] * (1 - step * (grad[i] / peak));
            }
            const double ratio = total / std::accumulate(trial.begin(), trial.end(), 0.0);
            double prefix = 0;
            for (std::size_t i = 0; i + 1 < trial.size(); ++i) {
                deadline.obstacle();
                trial[i] *= ratio;
                prefix += trial[i];
            }
            trial.back() = total - prefix;
            checkTimes<Order>(trial, deadline);
            if (prefix + trial.back() != total) {
                continue;
            }
            const auto status = candidate.update(trial, spline.waypoints(), 0.0, spline.boundary());
            deadline.check();
            if (!status) {
                continue;
            }
            const double trial_energy = candidate.energy();
            if (std::isfinite(trial_energy) && trial_energy < energy) {
                checkSolution<Order>(candidate, deadline);
                energy = trial_energy;
                times.swap(trial);
                std::swap(result.spline, candidate);
                accepted = true;
                break;
            }
        }
        if (!accepted) {
            break;
        }
    }
}

/**
 * @brief 把局部时间的速度幂基转到归一化 Bernstein 基，用控制向量凸包估计段内速率上界。
 * @tparam Order 样条次数。
 * @param piece 借用的单段多项式。
 * @return 最大速度控制向量的模，单位米每秒。
 */
template <int Order, class Piece>
double speedBound(const Piece& piece) {
    const auto coefficients = piece.coefficients();
    double bound = 0;
    for (int i = 0; i < Order; ++i) {
        Vec3 control = coefficients.row(1).transpose();
        double factor = 1;
        for (int k = 1; k <= i; ++k) {
            // 第 k 项倍率为 T^k C(i,k) / C(Order-1,k)。
            factor *= piece.duration() * (i - k + 1) / (Order - k);
            control += ((k + 1) * factor) * coefficients.row(k + 1).transpose();
        }
        bound = std::max(bound, control.norm());
    }
    return bound;
}

/**
 * @brief 只为未获证的原段加密诊断。两端场值均值加可达弧长的一半界定区间峰值。
 * @tparam Order 样条次数。
 * @param piece 未通过认证的原段。
 * @param peak 已观测的全局峰值，由采样回调更新。
 * @param measure 带时限和采样容量检查的回调。
 */
template <int Order>
void diagnosePeak(const auto& piece, const double& peak, const auto& measure) {
    const double speed = speedBound<Order>(piece);
    const auto inspect = [&](auto&& self, double a, double b, double fa, double fb, int depth) -> void {
        if (depth == 0 || std::midpoint(fa, fb) + 0.5 * speed * (b - a) <= peak) {
            return;
        }
        const double mid = std::midpoint(a, b);
        const double value = measure(piece, mid).value;
        self(self, a, mid, fa, value, depth - 1);
        self(self, mid, b, value, fb, depth - 1);
    };
    const double end = piece.duration();
    const double first = measure(piece, 0).value;
    const double last = measure(piece, end).value;
    inspect(inspect, 0, end, first, last, 10);
}

/**
 * @brief 以连续证书驱动细分。等时网格保留实测净空统计，只精化最有可能达到全局峰值的区间。
 * @param corridor 解析场。
 * @param options 期望深度和每段检查密度。
 * @param result 刚求解的样条及本轮统计。
 * @param deadline 初始化时限。
 * @param start 初始化起始时刻。
 * @return 与段号对应的细分标记。
 */
template <int Order>
std::vector<bool> verify(const Corridor& corridor, const SplineInitOptions& options,
                         SplineInitResult<Order>& result, Deadline& deadline, Clock::time_point start) {
    auto hull_options = options.hull;
    hull_options.safety_margin = std::max(hull_options.safety_margin, options.safety_margin);
    hull_options.budget_ms = std::min(hull_options.budget_ms, options.budget_ms - elapsedMs(start));
    deadline.check();
    const auto& poly = result.spline.polynomial();
    const auto cert = certifySplineHull(corridor, poly, hull_options);
    deadline.check();
    if (!cert && cert.status != Status::VerificationFailed) {
        throw Failure{cert.status, "spline hull certification failed"};
    }
    result.polytope_certified = cert.polytope_certified;
    result.field_certified = cert.field_certified;
    result.max_phi_bound = cert.max_phi_bound;
    result.max_subdivision_depth = cert.max_subdivision_depth;
    result.max_phi = cert.max_sampled_phi;
    result.certified_pieces = 0;
    std::vector<bool> split(result.durations.size(), false);
    for (const auto& leaf : cert.pieces) {
        deadline.obstacle();
        if (leaf.field_certified && leaf.witness_cell >= 0) {
            ++result.certified_pieces;
        } else {
            split[leaf.source_segment] = true;
        }
    }
    const auto samples = static_cast<std::size_t>(options.check_samples_per_segment);
    if (result.durations.size() > segmentLimit(options)) {
        throw Failure{Status::Capacity, "too many verification samples"};
    }
    std::vector<double> depths;
    depths.reserve(result.durations.size() * samples + 1);
    std::size_t checks = 0;
    int hint = -1;
    Vec3 endpoint = Vec3::Zero();
    FieldJet endpoint_jet;
    const auto measure = [&](const auto& piece, double t) {
        if ((checks & 7) == 0) {
            deadline.check();
        }
        if (++checks > max_checks) {
            throw Failure{Status::Capacity, "adaptive verification capacity exceeded"};
        }
        const Vec3 point = piece.evaluateLocal(t);
        // 左右端点的独立 Horner 结果完全相同时复用微分，仍分别检查两段的导数和场深度。
        const bool shared = t == 0 && piece.index() > 0 && point == endpoint;
        const auto jet = shared ? endpoint_jet : HullAccess::query(corridor, point, hint, deadline);
        if (t == piece.duration()) {
            endpoint = point;
            endpoint_jet = jet;
        }
        if (!std::isfinite(jet.value)) {
            throw Failure{Status::NumericalFailure, "non-finite spline sample"};
        }
        result.max_phi = std::max(result.max_phi, jet.value);
        if (jet.value > -hull_options.safety_margin) {
            split[piece.index()] = true;
            result.field_certified = false;
        }
        return jet;
    };
    int best_segment = -1;
    double best_begin = 0;
    double best_end = 0;
    double best_peak = -infinity;
    for (const auto piece : poly) {
        double last = 0;
        double previous = 0;
        for (std::size_t j = 0; j <= samples; ++j) {
            const double t = piece.duration() * (static_cast<double>(j) / samples);
            const auto jet = measure(piece, t);
            if (j != 0 || piece.index() == 0) {
                depths.push_back(-jet.value);
            }
            const double slope = jet.gradient.dot(piece.evaluateLocal(t, 1));
            if (!std::isfinite(slope)) {
                throw Failure{Status::NumericalFailure, "non-finite spline slope"};
            }
            if (previous > 0 && slope < 0) {
                // 割线预测驻点，只用于统计排名。安全判定始终取上面的连续证书。
                const double u = previous / (previous - slope);
                const double peak = measure(piece, std::lerp(last, t, u)).value;
                if (peak > best_peak) {
                    best_peak = peak;
                    best_segment = piece.index();
                    best_begin = last;
                    best_end = t;
                }
            }
            previous = slope;
            last = t;
        }
    }
    if (!cert) {
        for (const auto piece : poly) {
            if (split[piece.index()]) {
                diagnosePeak<Order>(piece, result.max_phi, measure);
            }
        }
    }
    if (best_segment >= 0) {
        const auto piece = poly[best_segment];
        for (int k = 0; k < 12; ++k) {
            const double mid = std::midpoint(best_begin, best_end);
            if (measure(piece, mid).gradient.dot(piece.evaluateLocal(mid, 1)) > 0) {
                best_begin = mid;
            } else {
                best_end = mid;
            }
        }
    }
    deadline.check();
    const auto mid = depths.begin() + depths.size() / 2;
    std::nth_element(depths.begin(), mid, depths.end());
    deadline.check();
    result.median_clearance = *mid;
    if (depths.size() % 2 == 0) {
        result.median_clearance = std::midpoint(*std::max_element(depths.begin(), mid), *mid);
    }
    result.min_clearance = -result.max_phi;
    result.feasible = result.polytope_certified && result.field_certified &&
                      result.max_phi <= -hull_options.safety_margin;
    deadline.check();
    return split;
}

/**
 * @brief 在过冲段插入骨架弧长中点，平分原时长，其余段保持原节点和时长。
 * @param split 过冲标记。
 * @param knots 待更新的弧长节点。
 * @param result 待更新的样条输入。
 * @param deadline 初始化时限。
 */
template <int Order>
void refine(const std::vector<bool>& split, std::vector<double>& knots,
            SplineInitResult<Order>& result, Deadline& deadline) {
    std::vector<double> arcs{0};
    std::vector<double> times;
    for (std::size_t i = 0; i < split.size(); ++i) {
        deadline.check();
        double duration = result.durations[i];
        if (split[i]) {
            const double mid = std::midpoint(knots[i], knots[i + 1]);
            if (!(mid > knots[i] && mid < knots[i + 1])) {
                throw Failure{Status::NumericalFailure, "unresolved refinement interval"};
            }
            arcs.push_back(mid);
            duration *= 0.5;
            times.push_back(duration);
        }
        arcs.push_back(knots[i + 1]);
        times.push_back(duration);
    }
    knots.swap(arcs);
    result.durations.swap(times);
    ++result.refinement_rounds;
}

} // namespace detail::spline

/**
 * @brief 构造可直接供样条优化器使用的初值，并对过冲段执行有限轮局部细分。
 * @tparam Order 多项式次数，仅支持 3、5、7。
 * @param corridor 非空走廊，首末位置来自引导线。
 * @param boundary 世界坐标端点导数，默认静止。
 * @param options 居中、分段、时间分配和采样校验参数。
 * @return 成功构造时保留样条，feasible 表示最后一轮连续双重认证通过。
 */
template <int Order>
SplineInitResult<Order> initializeSpline(const Corridor& corridor,
                                        const SplineTrajectory::BoundaryConditions<3>& boundary = {},
                                        const SplineInitOptions& options = {}) {
    namespace init = detail::spline;
    const auto start = detail::Clock::now();
    detail::Deadline deadline(options.budget_ms, start);
    SplineInitResult<Order> result;
    detail::runSpline(result, "spline initialization deadline exceeded", [&] {
        if (!options.isValid() || corridor.empty() || !boundary.start.v.allFinite() ||
            !boundary.end.v.allFinite() || !boundary.start.a.allFinite() ||
            !boundary.end.a.allFinite() || !boundary.start.j.allFinite() || !boundary.end.j.allFinite()) {
            throw detail::Failure{Status::InvalidInput, "invalid spline options, boundary or corridor"};
        }
        deadline.check();
        auto centering = options.centering;
        centering.budget_ms = std::min(centering.budget_ms, options.budget_ms);
        const auto path = buildCenteredPath(corridor, centering);
        deadline.check();
        if (!path) {
            result.status = path.status;
            result.message = path.message;
        } else {
            auto knots = init::partition(path, options, Order, deadline);
            SplineInitResult<Order> candidate;
            for (;;) {
                deadline.check();
                init::sampleKnots(path, knots, candidate, init::segmentLimit(options), deadline);
                if (candidate.refinement_rounds == 0) {
                    candidate.durations = init::timing(candidate.waypoints, knots, boundary,
                                                       options.nominal_speed, Order, deadline);
                }
                typename SplineOfOrder<Order>::WaypointMatrix points(candidate.waypoints.size(), 3);
                for (std::size_t i = 0; i < candidate.waypoints.size(); ++i) {
                    deadline.obstacle();
                    points.row(i) = candidate.waypoints[i].transpose();
                }
                init::checkTimes<Order>(candidate.durations, deadline);
                const auto status = candidate.spline.update(candidate.durations, points, 0.0, boundary);
                if (!status) {
                    const auto failure = status.code == SplineTrajectory::ErrorCode::ResourceLimit ?
                                         Status::Capacity : Status::NumericalFailure;
                    throw detail::Failure{failure, status.message};
                }
                init::checkSolution<Order>(candidate.spline, deadline);
                if (candidate.refinement_rounds == 0) {
                    init::retime(candidate, deadline);
                }
                const auto split = init::verify(corridor, options, candidate, deadline, start);
                if (candidate.feasible) {
                    break;
                }
                if (candidate.refinement_rounds >= options.max_refinement_rounds) {
                    candidate.message = "continuous clearance not certified within refinement limit";
                    break;
                }
                const auto next = split.size() + std::count(split.begin(), split.end(), true);
                if (next > options.max_segments) {
                    candidate.message = "continuous clearance not certified within segment capacity";
                    break;
                }
                if (next > init::segmentLimit(options)) {
                    throw detail::Failure{Status::Capacity, "refinement exceeds verification capacity"};
                }
                init::refine(split, knots, candidate, deadline);
            }
            deadline.check();
            candidate.status = Status::Success;
            result = std::move(candidate);
        }
    });
    result.elapsed_ms = detail::elapsedMs(start);
    return result;
}

} // namespace SmoothUnion
