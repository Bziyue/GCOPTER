#pragma once

#include "NaturalPath.hpp"

namespace SmoothUnion::detail::spline {

/** @brief 端点过渡所需的物理量，长度以米、时间以秒计。 */
struct EndMotion {
    Vec3 tangent = Vec3::Zero();
    Vec3 velocity = Vec3::Zero();
    Vec3 acceleration = Vec3::Zero();
    double signed_time_s = 0;
    double speed_m_s = 0;
    int order = 0;

    /** @brief 检查世界系起停预测的输入。 @return 方向可辨、物理量有限且巡航速度和阶数有效时为真。 */
    bool isValid() const {
        return tangent.allFinite() && !tangent.isZero() && velocity.allFinite() && acceleration.allFinite() &&
               std::isfinite(signed_time_s) && std::isfinite(speed_m_s) && speed_m_s > 0 &&
               (order == 3 || order == 5 || order == 7);
    }
};

/**
 * @brief 用沿弦速度、横向速度与加速度的一阶预测计算起停过渡。
 * @param[in] motion 世界系运动状态，末端按反向时间外推。
 * @return 相对巡航时长的修正量，物理量不可分辨时中断。
 */
inline double transition(const EndMotion& motion) {
    constexpr double lateral_loss = 0.5;
    constexpr double lower_deficit = -0.3;
    constexpr double upper_deficit = 1.4;
    constexpr double rest_gain = 0.45;
    constexpr double degree_gain = 0.1;
    constexpr double prediction_weight = 1.0 / 3;
    if (!motion.isValid()) {
        throw Failure{Status::NumericalFailure, "invalid endpoint motion"};
    }

    // 切向速度抵消起停损失，侧向速度增加过渡时间。

    const double along = motion.velocity.dot(motion.tangent);
    const double lateral = (motion.velocity - along * motion.tangent).norm();
    const double change = motion.signed_time_s * motion.acceleration.dot(motion.tangent);
    const double prediction = motion.order == 3 ? 0 : prediction_weight * change;
    const double relative = (along + prediction - lateral_loss * lateral) / motion.speed_m_s;
    const double deficit = std::clamp(1 - relative, lower_deficit, upper_deficit);
    return (rest_gain + degree_gain * motion.order) * deficit;
}

/**
 * @brief 巡航时长按局部转角降速，首末端作速度与加速度过渡。
 * @param[in] points 世界航点（米）。
 * @param[in] knots 对应的累计弧长（米）。
 * @param[in] boundary 世界坐标端点导数（米、秒制）。
 * @param[in] speed_m_s 正的名义巡航速度（米每秒）。
 * @param[in] order 多项式次数。
 * @param[in,out] deadline 初始化毫秒时限。
 * @return 逐段初始时长（秒），超时中断，求解前另检查可表示范围。
 */
inline std::vector<double> timing(const std::vector<Vec3>& points, const std::vector<double>& knots,
                                  const Boundary& boundary, double speed_m_s, int order, Deadline& deadline) {
    constexpr double turn_gain = 0.45;
    constexpr double neighbor_gain = 0.15;
    constexpr double min_rest_distance_m = 0.05;
    const std::size_t count = knots.size() - 1;
    std::vector<double> times;
    times.reserve(count);
    double previous_rad = 0;
    for (std::size_t index = 0; index < count; ++index) {
        deadline.obstacle();
        const Vec3 chord = points[index + 1] - points[index];
        const double angle_rad = index + 1 < count ? turn(chord, points[index + 2] - points[index + 1]) : 0;
        const double base_s = (knots[index + 1] - knots[index]) / speed_m_s;
        times.push_back(base_s * (1 + turn_gain * (previous_rad + angle_rad)));
        previous_rad = angle_rad;
    }

    // 起停只影响端部及其邻段，单段由两端分担修正。

    for (bool start : {true, false}) {
        const auto index = start ? 0 : count - 1;
        const Vec3 tangent = (points[index + 1] - points[index]).normalized();
        const auto& state = start ? boundary.start : boundary.end;
        const double base_s = (knots[index + 1] - knots[index]) / speed_m_s;
        const double extra = transition({tangent, state.v, state.a, start ? base_s : -base_s, speed_m_s, order});
        times[index] *= 1 + extra / (count == 1 ? 2 : 1);
        if (count > 2) {
            times[start ? 1 : count - 2] *= 1 + neighbor_gain * extra;
        }
    }

    // 极短静止单段避免高阶末端导数相消。

    if (count == 1 && order >= 5 && boundary.start.v.isZero(0) && boundary.end.v.isZero(0) &&
        boundary.start.a.isZero(0) && boundary.end.a.isZero(0) &&
        (order < 7 || (boundary.start.j.isZero(0) && boundary.end.j.isZero(0)))) {
        times.front() = std::max(times.front(), min_rest_distance_m / speed_m_s);
    }
    return times;
}

/**
 * @brief 求解前限制时间正逆幂为正规数。五阶求解器还会预计算六次逆幂。
 * @tparam Order 三维样条次数（3、5 或 7）。
 * @param[in] times 待求解的段时长。
 * @param[in,out] deadline 初始化毫秒时限。
 * @return 无返回值，数值不可分辨或超时则中断。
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
 * @brief 复核该阶样条实际约束的边界导数。
 * @tparam Order 多项式次数。
 * @param[in] piece 世界系分段多项式。
 * @param[in] time_s 段内时刻（秒）。
 * @param[in] expected 物理边界导数（米、秒制）。
 * @return 无返回值，非有限或超差时中断。
 */
template <int Order>
void checkDerivatives(const auto& piece, double time_s, const auto& expected) {
    const auto check = [&](int derivative, const Vec3& target) {
        constexpr double derivative_tolerance = 1e-8;
        const Vec3 residual = piece.evaluateLocal(time_s, derivative) - target;
        const Vec3 tolerance = derivative_tolerance * target.cwiseAbs().cwiseMax(1.0);
        if (!residual.allFinite() || (residual.cwiseAbs().array() > tolerance.array()).any()) {
            throw Failure{Status::NumericalFailure, "spline boundary derivative residual too large"};
        }
    };
    check(1, expected.v);
    if constexpr (Order >= 5) {
        check(2, expected.a);
    }
    if constexpr (Order == 7) {
        check(3, expected.j);
    }
}

/**
 * @brief 用实际断点时长复核每段插值和受约束的端点导数。
 * @tparam Order 三维样条次数（3、5 或 7）。
 * @param[in] spline 初次求解或重定时后的样条。
 * @param[in,out] deadline 初始化毫秒时限。
 * @return 无返回值，数值不可分辨或超时则中断。
 */
template <int Order>
void checkSolution(const SplineOfOrder<Order>& spline, Deadline& deadline) {
    deadline.check();
    if (!spline.isValid()) {
        throw Failure{Status::NumericalFailure, "invalid spline coefficients or durations"};
    }
    const auto& points = spline.waypoints();
    const auto& bc = spline.boundary();
    constexpr double absolute_error_m = 1e-9;
    constexpr double relative_error = 8 * std::numeric_limits<double>::epsilon();

    // 逐段用实际断点的差求端点，首末另检查本阶约束的导数。

    for (const auto piece : spline.polynomial()) {
        deadline.obstacle();
        const int index = piece.index();
        const double duration_s = piece.duration();
        for (bool start : {true, false}) {
            const double time_s = start ? 0 : duration_s;
            const Vec3 target = points.row(start ? index : index + 1).transpose();
            const Vec3 error = piece.evaluateLocal(time_s) - target;
            if (!error.allFinite() || (error.cwiseAbs().array() >
                                       absolute_error_m + relative_error * target.cwiseAbs().array()).any()) {
                throw Failure{Status::NumericalFailure, "spline waypoint residual too large"};
            }
            if (start ? index != 0 : index + 1 != spline.numSegments()) {
                continue;
            }
            checkDerivatives<Order>(piece, time_s, start ? bc.start : bc.end);
        }
    }
}

/** @brief 固定总时间投影所用的相对时长方向，梯度借用至本轮结束。 */
struct TimeDirection {
    const Eigen::VectorXd& gradient;
    double peak = 0;
    double total_s = 0;

    /** @brief 检查投影分母与固定总时长（秒）。 @return 梯度有限且归一化尺度为正有限时为真。 */
    bool isValid() const {
        return gradient.size() > 0 && gradient.allFinite() && std::isfinite(peak) && peak > 0 &&
               std::isfinite(total_s) && total_s > 0;
    }
};

/**
 * @brief 归一化试探时长并由最后一段吸收求和舍入误差。
 * @tparam Order 三维样条次数（3、5 或 7）。
 * @param[in] current 当前段时长（秒）。
 * @param[in] direction 去除加权均值后的能量梯度。
 * @param[in] step 本次最大相对变化比例。
 * @param[out] trial 与当前段数相同的独占时长缓冲（秒）。
 * @param[in,out] deadline 初始化时限。
 * @return 总时间逐位一致时为真，超时或时间幂次不可表示时中断。
 */
template <int Order>
bool projectTimes(const std::vector<double>& current, const TimeDirection& direction, double step,
                  std::vector<double>& trial, Deadline& deadline) {
    for (std::size_t index = 0; index < current.size(); ++index) {
        deadline.obstacle();
        trial[index] = current[index] * (1 - step * (direction.gradient[index] / direction.peak));
    }

    // 不能以梯度投影在实数域守恒替代实际浮点总时间检查。

    const double ratio = direction.total_s / std::accumulate(trial.begin(), trial.end(), 0.0);
    double prefix_s = 0;
    for (std::size_t index = 0; index + 1 < trial.size(); ++index) {
        deadline.obstacle();
        trial[index] *= ratio;
        prefix_s += trial[index];
    }
    trial.back() = direction.total_s - prefix_s;
    checkTimes<Order>(trial, deadline);
    return prefix_s + trial.back() == direction.total_s;
}

/**
 * @brief 复用候选求解器做固定总时间回溯，局部残差超限时保留已验证解并缩步。
 * @tparam Order 样条次数。
 * @param[in,out] result 世界系已验证样条与逐段时长（秒）。
 * @param[in] direction 借用本轮投影梯度与固定总时长。
 * @param[in,out] trial 本次独占的候选求解器与时长缓冲。
 * @param[in,out] energy 与已接受样条同步的物理导数平方积分。
 * @param[in,out] deadline 总时限。
 * @return 仅接受残差合格的严格下降步，回溯耗尽为假，超时及资源失败中断。
 */
template <int Order>
bool reduceEnergy(SplineInitResult<Order>& result, const TimeDirection& direction,
                  SplineInitResult<Order>& trial, double& energy, Deadline& deadline) {
    constexpr double initial_step = 0.16;
    constexpr int max_backtracks = 4;
    const auto& spline = result.spline;
    for (int attempt = 0; attempt <= max_backtracks; ++attempt) {
        deadline.check();
        const double step = std::ldexp(initial_step, -attempt);
        try {
            if (!projectTimes<Order>(result.durations, direction, step, trial.durations, deadline)) {
                continue;
            }
            const auto status = trial.spline.update(trial.durations, spline.waypoints(), 0.0, spline.boundary());
            deadline.check();
            if (status.code == SplineTrajectory::ErrorCode::ResourceLimit) {
                throw Failure{Status::Capacity, status.message};
            }
            if (!status) {
                continue;
            }

            // 仅对确实下降的候选复核，再同步提交解与下一轮使用的能量。

            const double trial_energy = trial.spline.energy();
            if (!std::isfinite(trial_energy) || trial_energy >= energy) {
                continue;
            }
            checkSolution<Order>(trial.spline, deadline);
            result.durations.swap(trial.durations);
            std::swap(result.spline, trial.spline);
            energy = trial_energy;
            return true;
        } catch (const Failure& failure) {
            if (failure.status != Status::NumericalFailure) {
                throw;
            }
        }
    }
    return false;
}

/**
 * @brief 固定总秒数沿能量梯度下降，瞬时投影接近零时早停。
 * @tparam Order 三维样条次数（3、5 或 7）。
 * @param[in,out] result 已通过残差检查的样条及秒制输入。
 * @param[in,out] deadline 本次初始化时限。
 * @return 无返回值，局部数值失败时缩步或保留原解，超时或资源失败中断。
 */
template <int Order>
void retime(SplineInitResult<Order>& result, Deadline& deadline) {
    const auto& times = result.durations;
    if (times.size() < 2) {
        return;
    }
    constexpr int passes = 4;
    constexpr double relative_tolerance = 1e-12;
    const double total_s = std::accumulate(times.begin(), times.end(), 0.0);
    double energy = result.spline.energy();
    if (!(energy > 0) || !std::isfinite(energy)) {
        return;
    }

    // 两个求解器轮换所有权，接受后无需再次积分。

    SplineInitResult<Order> trial;
    trial.durations.resize(times.size());
    Eigen::VectorXd gradient(times.size());
    for (int pass = 0; pass < passes; ++pass) {
        deadline.check();
        result.spline.energyDurationGradient(gradient);
        const Eigen::Map<const Eigen::VectorXd> current(times.data(), times.size());

        // 剔除加权均值后，增量 ΔTᵢ ∝ −Tᵢ(gᵢ − ḡ) 的和为零。

        const double scale = gradient.cwiseAbs().maxCoeff();
        const double mean = gradient.dot(current) / total_s;
        gradient.array() -= mean;
        const double peak = gradient.cwiseAbs().maxCoeff();
        const TimeDirection direction{gradient, peak, total_s};
        if (!direction.isValid() || peak <= relative_tolerance * scale) {
            return;
        }
        if (!reduceEnergy(result, direction, trial, energy, deadline)) {
            return;
        }
    }
}

/**
 * @brief 把三维航点装入上游行矩阵，统一处理时长、求解状态与残差。
 * @tparam Order 三维样条次数（3、5 或 7）。
 * @param[in,out] result 提供世界位置（米）、逐段时长（秒），独占输出样条。
 * @param[in] boundary 物理时间的世界系端点导数。
 * @param[in,out] deadline 初始化时限。
 * @return 无返回值，求解失败、残差失真或超时中断。
 */
template <int Order>
void solve(SplineInitResult<Order>& result, const Boundary& boundary, Deadline& deadline) {
    checkTimes<Order>(result.durations, deadline);
    typename SplineOfOrder<Order>::WaypointMatrix points(result.waypoints.size(), 3);
    for (std::size_t index = 0; index < result.waypoints.size(); ++index) {
        deadline.obstacle();
        points.row(index) = result.waypoints[index].transpose();
    }

    // 对上游成功返回的解仍检查其实际插值精度。

    const auto status = result.spline.update(result.durations, points, 0.0, boundary);
    if (!status) {
        const bool exhausted = status.code == SplineTrajectory::ErrorCode::ResourceLimit;
        throw Failure{exhausted ? Status::Capacity : Status::NumericalFailure, status.message};
    }
    checkSolution<Order>(result.spline, deadline);
}

} // namespace SmoothUnion::detail::spline
