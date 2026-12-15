#pragma once

#include "../SplineHull.hpp"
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

/** @brief 骨架的长度和场深度以米计，保护弦分段后固定两端。 */
struct CenteredPathOptions {
    double preferred_clearance = 1.0; ///< 到达此场深度后停止居中推力。
    double sample_spacing = std::numeric_limits<double>::max(); ///< 保护弦额外间距上限（米），默认不限。
    int iterations = 12;
    double center_weight = 0.55;
    double smooth_weight = 0.45;
    double min_clearance = 0.02; ///< 原本更浅的点不允许变浅。
    double budget_ms = 50.0;
    double smoothing_length = 0.6; ///< 弹性平滑参考弦长（米）。

    /** @brief 校验骨架参数。 @return 深度有序、权重非负、间距和预算有效时为真。 */
    bool isValid() const {
        return std::isfinite(preferred_clearance) && preferred_clearance >= min_clearance &&
               std::isfinite(min_clearance) && min_clearance > 0 &&
               std::isfinite(sample_spacing) && sample_spacing > 0 && iterations >= 0 &&
               std::isfinite(center_weight) && center_weight >= 0 &&
               std::isfinite(smoothing_length) && smoothing_length > 0 &&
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

/** @brief 主单元规整参数，目标弦长以米计，转角以弧度计。 */
struct SegmentOptions {
    double min_segment_length = 0.8;
    double max_segment_length = 4.5;
    double clearance_length_ratio = 3.2;
    double max_turn_rad = 0.55;
    double max_adjacent_ratio = 2.0;

    /** @brief 检查分段尺度。 @return 所有尺度为正有限且上下限有序时为真。 */
    bool isValid() const {
        for (double value : {min_segment_length, max_segment_length, clearance_length_ratio,
                             max_turn_rad, max_adjacent_ratio}) {
            if (!std::isfinite(value) || value <= 0) {
                return false;
            }
        }
        return min_segment_length <= max_segment_length && max_adjacent_ratio >= 1;
    }
};

/** @brief 初始化配置，速度以米每秒计，拉回与轨迹细分各自独立限次。 */
struct SplineInitOptions {
    CenteredPathOptions centering{};
    double nominal_speed = 3.0;
    double min_segment_length = SegmentOptions{}.min_segment_length;
    double max_segment_length = SegmentOptions{}.max_segment_length;
    double clearance_length_ratio = SegmentOptions{}.clearance_length_ratio;
    double max_turn_rad = SegmentOptions{}.max_turn_rad;
    double max_adjacent_ratio = SegmentOptions{}.max_adjacent_ratio;
    double safety_margin = 0.0; ///< 要求的场深度，与建图时的障碍膨胀量相互独立。
    int check_samples_per_segment = 10;
    int max_refinement_rounds = 4;
    std::size_t max_segments = 160;
    double budget_ms = 100.0; ///< 包含居中、求解和校验。

    SplineHullCertOptions hull{}; ///< 与外层安全余量取较大值，受总时限约束。
    int max_pullback_steps = 6; ///< 整次初始化允许接受的拉回步数，零禁用。
    int pullback_depth = 2; ///< 位置控制点二分深度，独立于连续认证。
    double pullback_step = 0.4; ///< 单步相对于局部弦长及段时长的最大变化比例。

    /** @brief 提取主弦规整参数。 @return 独立值对象，长度以米计，角度以弧度计，合法性由调用方检查。 */
    SegmentOptions segmentOptions() const {
        return {min_segment_length, max_segment_length, clearance_length_ratio, max_turn_rad, max_adjacent_ratio};
    }

    /** @brief 校验求解与认证配置。 @return 所有参数可用于构造时为真。 */
    bool isValid() const {
        constexpr int max_coefficients = 8;
        if (!segmentOptions().isValid() || !centering.isValid() || !hull.isValid()) {
            return false;
        }
        const SplineTrajectory::HullOptions topology{SplineTrajectory::Deriv::Pos, pullback_depth};
        const bool valid_pullback = max_pullback_steps >= 0 && pullback_step > 0 && pullback_step < 1 &&
            SplineTrajectory::ConvexHullWorkspace<3>::validateTopology(1, max_coefficients, topology);
        return valid_pullback && std::isfinite(nominal_speed) && nominal_speed > 0 &&
               std::isfinite(budget_ms) && budget_ms > 0 && std::isfinite(safety_margin) &&
               safety_margin >= 0 && check_samples_per_segment >= 2 &&
               max_refinement_rounds >= 0 && max_segments > 0 &&
               max_segments <= std::numeric_limits<int>::max() / max_coefficients;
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
    int pullback_steps = 0; ///< 已接受的稀疏梯度步数，不含回溯试探。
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

/** @brief 分配前同时限制段数与逐段采样量（含两端）。 @param[in] options 初始化参数。 @return 可校验的最大段数。 */
inline std::size_t segmentLimit(const SplineInitOptions& options) {
    return std::min(options.max_segments, max_checks / (static_cast<std::size_t>(options.check_samples_per_segment) + 1));
}

/** @brief 记录一次初始化借用的世界场与预算，所有权留在公开入口。 */
struct Context {
    const Corridor& corridor;
    const SplineInitOptions& options;
    Deadline& deadline;
    Clock::time_point start;
    double margin_m;
};

} // namespace detail::spline
} // namespace SmoothUnion
