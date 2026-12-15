#include <SmoothUnion/SmoothUnion.hpp>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <numeric>
#include <type_traits>

namespace {

using namespace SmoothUnion;
using Boundary = SplineTrajectory::BoundaryConditions<3>;
using Path = std::vector<Vec3>;

static_assert(std::is_same_v<SplineOfOrder<3>, SplineTrajectory::CubicSplineND<3>>);
static_assert(std::is_same_v<SplineOfOrder<5>, SplineTrajectory::QuinticSplineND<3>>);
static_assert(std::is_same_v<SplineOfOrder<7>, SplineTrajectory::SepticSplineND<3>>);

/** @brief 构造无障碍场。 @param seed 折线。 @param range 局部视野。 @return 有效走廊。 */
Corridor makeCorridor(const Path& seed, double range = 3) {
    Options options;
    options.local_range = range;
    options.explore_rays = 0;
    const Bounds world{Vec3::Constant(-30), Vec3::Constant(30)};
    auto result = Generator(options).generate(seed, ObstacleMap::fromPoints({}), world);
    assert(result);
    return std::move(result.corridor);
}

/** @brief 用独立加密网格复核场值。 @param corridor 参考场。 @param result 已构造样条。 @return 所有样本峰值。 */
template <int Order>
double denseMaximum(const Corridor& corridor, const SplineInitResult<Order>& result) {
    double peak = -std::numeric_limits<double>::infinity();
    for (const auto piece : result.spline.polynomial()) {
        for (int j = 0; j <= 500; ++j) {
            const Vec3 point = piece.evaluateLocal(piece.duration() * (j / 500.0));
            assert(point.allFinite());
            peak = std::max(peak, corridor.query(point).value);
        }
    }
    return peak;
}

/** @brief 验证首末位置及各阶实际约束的导数。 @param corridor 三维走廊。 */
template <int Order>
void checkBoundary(const Corridor& corridor) {
    Boundary bc;
    bc.start_velocity = {0.6, 0.5, 0.2};
    bc.end_velocity = {0.4, -0.1, 0.3};
    bc.start_acceleration = {0.05, 0.02, -0.04};
    bc.end_acceleration = {-0.08, 0.13, 0.01};
    bc.start_jerk = {-0.2, 0.12, 0.01};
    bc.end_jerk = {0.05, 0.15, 0.11};
    SplineInitOptions options;
    options.safety_margin = 0.03;
    const auto r = initializeSpline<Order>(corridor, bc, options);
    assert(r && r.feasible && r.spline.isValid() && r.elapsed_ms > 0);
    assert(r.waypoints.size() == r.durations.size() + 1);
    assert(r.waypoints.front() == corridor.spine().front()[0]);
    assert(r.waypoints.back() == corridor.spine().back()[3]);
    assert(r.durations == r.spline.durations());
    assert(r.max_phi <= -options.safety_margin && r.min_clearance == -r.max_phi);
    assert(r.median_clearance >= r.min_clearance);
    assert(denseMaximum(corridor, r) <= -options.safety_margin);
    const auto& poly = r.spline.polynomial();
    for (std::size_t i = 0; i < r.durations.size(); ++i) {
        assert(r.durations[i] > 0 && std::isfinite(r.durations[i]));
        assert((poly.evaluate(r.spline.breakpoints()[i]) - r.waypoints[i]).norm() < 1e-10);
    }
    const double end = r.spline.endTime();
    assert((poly.evaluate(end) - r.waypoints.back()).norm() < 1e-10);
    assert((poly.evaluate(0, 1) - bc.start_velocity).norm() < 1e-10);
    assert((poly.evaluate(end, 1) - bc.end_velocity).norm() < 1e-10);
    if constexpr (Order >= 5) {
        assert((poly.evaluate(0, 2) - bc.start_acceleration).norm() < 1e-9);
        assert((poly.evaluate(end, 2) - bc.end_acceleration).norm() < 1e-9);
    }
    if constexpr (Order == 7) {
        assert((poly.evaluate(0, 3) - bc.start_jerk).norm() < 1e-8);
        assert((poly.evaluate(end, 3) - bc.end_jerk).norm() < 1e-8);
    }
}

/** @brief 验证狭窄折角内的居中增益、场值回溯与弧长一致性。 */
void checkCentering() {
    const Bounds world{{-6, -0.8, -0.55}, {4, 6, 2.5}};
    const Path seed{{-3, 0, 0}, {3, 0, 0}, {3, 4, 0}};
    const auto map = ObstacleMap::fromSpheres({{{0, 2, 0.5}, 1.2}});
    const auto result = Generator().generate(seed, map, world);
    assert(result);
    const auto& corridor = result.corridor;
    CenteredPathOptions options;
    options.iterations = 0;
    const auto raw = buildCenteredPath(corridor, options);
    const auto path = buildCenteredPath(corridor);
    assert(raw && path && path.elapsed_ms > 0 && path.points.size() == raw.points.size());
    assert(path.points.front() == seed.front() && path.points.back() == seed.back());
    assert(path.points.size() == path.arc_lengths.size() && path.points.size() == path.clearances.size());
    assert(path.arc_lengths.front() == 0 && path.arc_lengths.back() == path.total_length);
    for (std::size_t i = 0; i < path.points.size(); ++i) {
        const double depth = -corridor.query(path.points[i]).value;
        assert(depth == path.clearances[i] && depth > 0);
        assert(depth >= std::min(raw.clearances[i], options.min_clearance));
        if (i > 0) {
            const double ds = path.arc_lengths[i] - path.arc_lengths[i - 1];
            assert(ds > 0 && std::abs(ds - (path.points[i] - path.points[i - 1]).norm()) < 1e-12);
        }
    }
    const auto median = [](std::vector<double> values) {
        std::sort(values.begin(), values.end());
        return values[values.size() / 2];
    };
    assert(median(path.clearances) > median(raw.clearances) + 0.1);
    const auto open = makeCorridor({{-10, 0, 0}, {10, 0, 0}});
    const auto straight = buildCenteredPath(open);
    assert(straight && std::abs(straight.total_length - 20) < 1e-10);
    const auto wide = initializeSpline<5>(open);
    const auto narrow = initializeSpline<5>(makeCorridor({{-10, 0, 0}, {10, 0, 0}}, 0.45));
    assert(wide && narrow && wide.durations.size() < narrow.durations.size());
}

/** @brief 验证沿弧长限制相邻段比、弯道加密及名义速度的时间尺度。 */
void checkPartition() {
    const auto line = makeCorridor({{-10, 0, 0}, {10, 0, 0}});
    SplineInitOptions options;
    options.nominal_speed = 1.5;
    const auto slow = initializeSpline<5>(line, {}, options);
    options.nominal_speed = 3;
    const auto fast = initializeSpline<5>(line, {}, options);
    assert(slow && fast && slow.waypoints == fast.waypoints);
    assert(std::abs(slow.spline.duration() - 2 * fast.spline.duration()) < 1e-9);
    const auto bend = makeCorridor({{-10, 0, 0}, {0, 0, 0}, {0, 10, 0}});
    options.max_adjacent_ratio = 1.2;
    options.max_turn_rad = 0.12;
    const auto tight = initializeSpline<5>(bend, {}, options);
    options.max_turn_rad = 2;
    const auto loose = initializeSpline<5>(bend, {}, options);
    assert(tight && loose && tight.durations.size() > loose.durations.size());
    const auto path = buildCenteredPath(bend);
    const auto arc = [&](const Vec3& point) {
        for (std::size_t i = 1; i < path.points.size(); ++i) {
            const double a = (point - path.points[i - 1]).norm();
            const double b = (point - path.points[i]).norm();
            const double ds = path.arc_lengths[i] - path.arc_lengths[i - 1];
            if (std::abs(a + b - ds) < 1e-10) {
                return path.arc_lengths[i - 1] + a;
            }
        }
        return -1.0;
    };
    double previous = 0;
    for (std::size_t i = 1; i < tight.waypoints.size(); ++i) {
        const double ds = arc(tight.waypoints[i]) - arc(tight.waypoints[i - 1]);
        assert(ds >= options.min_segment_length - 1e-9 && ds <= options.max_segment_length + 1e-9);
        if (i > 1) {
            assert(std::max(ds, previous) <= options.max_adjacent_ratio * std::min(ds, previous) + 1e-9);
        }
        previous = ds;
    }
}

/** @brief 侧向初速使窄直角走廊发生过冲，细分后应在相同总时间内恢复可行。 */
void checkRefinement() {
    const auto corridor = makeCorridor({{0, 0, 0}, {4, 0, 0}, {4, 4, 0}}, 0.2);
    Boundary bc;
    bc.start_velocity = {0, 2, 0};
    SplineInitOptions options;
    options.max_refinement_rounds = 0;
    const auto initial = initializeSpline<5>(corridor, bc, options);
    assert(initial && !initial.feasible && initial.max_phi > 0 && initial.refinement_rounds == 0);
    assert(std::abs(initial.max_phi - denseMaximum(corridor, initial)) < 1e-4);
    const auto fixed = initializeSpline<5>(corridor, bc);
    assert(fixed && fixed.feasible && fixed.refinement_rounds > 0 && fixed.refinement_rounds <= 4);
    assert(fixed.durations.size() > initial.durations.size() && denseMaximum(corridor, fixed) < 0);
    assert(std::abs(fixed.spline.duration() - initial.spline.duration()) < 1e-12);
    for (const auto& point : initial.waypoints) {
        assert(std::find(fixed.waypoints.begin(), fixed.waypoints.end(), point) != fixed.waypoints.end());
    }
    options.max_segments = initial.durations.size();
    options.max_refinement_rounds = 4;
    const auto capped = initializeSpline<5>(corridor, bc, options);
    assert(capped && !capped.feasible && capped.durations.size() == options.max_segments);
    bc.start_velocity = {0, 20, 0};
    options = {};
    options.max_refinement_rounds = 1;
    const auto extreme = initializeSpline<7>(corridor, bc, options);
    assert(extreme && !extreme.feasible && extreme.max_phi > 0 && extreme.refinement_rounds == 1);
    assert(std::abs(extreme.max_phi - denseMaximum(corridor, extreme)) < 1e-3);

    // 两等分和端点导数均无法单独识别这个七阶窄峰。
    const auto bend = makeCorridor({{0, 0, 0}, {4, 0, 0}, {4, 4, 0}}, 0.5);
    options.check_samples_per_segment = 2;
    options.max_refinement_rounds = 0;
    bc.start_velocity = {0, 1.98, 0};
    const auto coarse = initializeSpline<7>(bend, bc, options);
    assert(coarse && !coarse.feasible && coarse.max_phi > 0 && denseMaximum(bend, coarse) > 0);
    options.max_refinement_rounds = 4;
    const auto guarded = initializeSpline<7>(bend, bc, options);
    assert(guarded && guarded.feasible && guarded.refinement_rounds > 0 && denseMaximum(bend, guarded) < 0);
}

/** @brief 对称解不响应梯度舍入噪声，非对称解在相同总时间内降低能量。 */
void checkFixedTime() {
    const auto line = makeCorridor({{0, 0, 0}, {2, 0, 0}});
    SplineInitOptions options;
    options.centering.sample_spacing = 3;
    options.min_segment_length = 1;
    options.max_segment_length = 1;
    const auto stationary = initializeSpline<3>(line, {}, options);
    assert(stationary && stationary.feasible && stationary.durations.size() == 2);
    const double end = (1.0 / 3) * 1.75;
    assert(stationary.durations[0] == end && stationary.durations[1] == end);
    assert(stationary.spline.duration() == 2 * end);

    Boundary bc;
    bc.start_velocity.x() = 1.5;
    const auto moving = initializeSpline<3>(line, bc, options);
    assert(moving && moving.feasible && moving.durations.size() == 2);
    const double start = (1.0 / 3) * 1.375;
    const SplineOfOrder<3> initial({start, end}, moving.spline.waypoints(), 0.0, bc);
    assert(moving.spline.energy() < initial.energy());
    assert(std::accumulate(moving.durations.begin(), moving.durations.end(), 0.0) == start + end);
    assert(moving.spline.duration() == initial.duration());
}

/** @brief 验证正逆时间幂失效、有限系数插值失真和采样容量均被拒绝。 */
void checkLimits() {
    const auto line = makeCorridor({{0, 0, 0}, {1, 0, 0}});
    SplineInitOptions options;
    for (double speed : {1e-120, 1e120}) {
        options.nominal_speed = speed;
        assert(options.isValid());
        assert(initializeSpline<3>(line, {}, options).status == Status::NumericalFailure);
        const auto failed = initializeSpline<5>(line, {}, options);
        assert(failed.status == Status::NumericalFailure && !failed.feasible && !failed.spline.isValid());
        assert(initializeSpline<7>(line, {}, options).status == Status::NumericalFailure);
    }
    Boundary bc;
    bc.start_velocity.x() = 1e30;
    assert(initializeSpline<5>(line, bc).status == Status::NumericalFailure);
    // 时间幂仍可表示，但七阶末端导数相消后已无法分辨静止约束。
    options.nominal_speed = 3e6;
    assert(initializeSpline<7>(line, {}, options).status == Status::NumericalFailure);

    const auto four = makeCorridor({{0, 0, 0}, {4, 0, 0}});
    options = {};
    options.centering.sample_spacing = 1e-8;
    const auto path = buildCenteredPath(four, options.centering);
    assert(path.status == Status::Capacity && path.points.empty());
    assert(initializeSpline<5>(four, {}, options).status == Status::Capacity);
    options = {};
    options.check_samples_per_segment = 262144;
    assert(initializeSpline<5>(line, {}, options).status == Status::Capacity);
    options.check_samples_per_segment = 140000;
    options.max_segment_length = 2;
    assert(initializeSpline<5>(four, {}, options).status == Status::Capacity);
}

/** @brief 对称双折返必须经过正负两端，连续闭环也不能退化为零弦。 */
void checkReversals() {
    const auto fold = makeCorridor({{0, 0, 0}, {1, 0, 0}, {-1, 0, 0}, {0, 0, 0}});
    const auto result = initializeSpline<5>(fold);
    assert(result && result.feasible && result.waypoints.size() == 4);
    assert(result.waypoints[1].x() > 0.1 && result.waypoints[2].x() < -0.1);
    for (std::size_t i = 1; i < result.waypoints.size(); ++i) {
        assert((result.waypoints[i] - result.waypoints[i - 1]).norm() > 0.1);
    }
    SplineInitOptions options;
    options.max_segments = 2;
    assert(initializeSpline<5>(fold, {}, options).status == Status::Capacity);

    // 两圈方形没有反向尖点，等代价中点恰好回到起点。
    CenteredPath loops;
    detail::spline::append(loops, Vec3::Zero());
    for (int i = 0; i < 2; ++i) {
        for (const Vec3& point : Path{{1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 0}}) {
            detail::spline::append(loops, point);
        }
    }
    loops.clearances.assign(loops.points.size(), 1);
    options.max_segments = 4;
    options.min_segment_length = 4;
    options.max_segment_length = 4;
    detail::Deadline deadline(100);
    auto knots = detail::spline::partition(loops, options, 5, deadline);
    SplineInitResult<5> sample;
    sample.durations = {2, 4};
    detail::spline::sampleKnots(loops, knots, sample, options.max_segments, deadline);
    assert((knots == std::vector<double>{0, 2, 4, 6, 8}));
    assert((sample.durations == std::vector<double>{1, 1, 2, 2}));
}

/** @brief 大采样间距仍保留每个接缝，细分插点沿直角通道通过。 */
void checkCoarseCorner() {
    const auto bend = makeCorridor({{0, 0, 0}, {4, 0, 0}, {4, 4, 0}}, 0.2);
    SplineInitOptions options;
    options.centering.sample_spacing = 20;
    options.min_segment_length = 3;
    options.max_segment_length = 3;
    const auto result = initializeSpline<5>(bend, {}, options);
    assert(result && result.feasible && denseMaximum(bend, result) < 0);
    options.centering.iterations = 0;
    const auto raw = buildCenteredPath(bend, options.centering);
    assert(raw && raw.points.size() >= 3);
    for (const auto& piece : bend.spine()) {
        assert(std::find(raw.points.begin(), raw.points.end(), piece[3]) != raw.points.end());
    }
}

/** @brief 验证失败状态、不发布残缺结果、极短单段和原地折返。 */
void checkEdges() {
    assert(buildCenteredPath({}).status == Status::InvalidInput);
    assert(initializeSpline<3>({}).status == Status::InvalidInput);
    const auto c = makeCorridor({{0, 0, 0}, {14, 0, 0}});
    SplineInitOptions options;
    options.centering.sample_spacing = 0;
    assert(!options.isValid() && buildCenteredPath(c, options.centering).status == Status::InvalidInput);
    assert(initializeSpline<3>(c, {}, options).status == Status::InvalidInput);
    options = {};
    options.max_segments = 1;
    const auto capped = initializeSpline<7>(c, {}, options);
    assert(!capped && capped.status == Status::Capacity && !capped.spline.isValid());
    options = {};
    options.max_adjacent_ratio = 0.99;
    assert(!options.isValid());
    options = {};
    options.nominal_speed = std::numeric_limits<double>::infinity();
    assert(!options.isValid());
    options = {};
    options.check_samples_per_segment = 0;
    assert(!options.isValid());
    options = {};
    options.budget_ms = 1e-12;
    const auto timeout = initializeSpline<5>(c, {}, options);
    assert(timeout.status == Status::Timeout && timeout.waypoints.empty() && timeout.durations.empty());
    options = {};
    options.centering.budget_ms = 1e-12;
    assert(buildCenteredPath(c, options.centering).status == Status::Timeout);
    assert(initializeSpline<3>(c, {}, options).status == Status::Timeout);
    Boundary invalid;
    invalid.start_velocity.z() = std::numeric_limits<double>::quiet_NaN();
    assert(initializeSpline<5>(c, invalid).status == Status::InvalidInput);
    const auto short_path = initializeSpline<7>(makeCorridor({{0, 0, 0}, {1e-5, 0, 0}}));
    assert(short_path && short_path.feasible && short_path.durations.size() == 1);
    assert(short_path.spline.polynomial().evaluate(short_path.spline.endTime(), 3).norm() < 1e-8);
    const auto fold = makeCorridor({{0, 0, 0}, {5, 0, 0}, {0, 0, 0}});
    const auto back = initializeSpline<5>(fold);
    assert(back && back.feasible && back.waypoints.size() >= 3);
    assert(back.waypoints.front() == back.waypoints.back() && back.waypoints[1].x() > 0);
}

} // namespace

/** @brief 执行三阶、五阶和七阶初始化回归。 @return 全部断言通过时返回零。 */
int main() {
    const auto c = makeCorridor({{-4, 0, 0}, {0, 1, 1}, {5, 1, 2}});
    checkBoundary<3>(c);
    checkBoundary<5>(c);
    checkBoundary<7>(c);
    checkCentering();
    checkPartition();
    checkRefinement();
    checkFixedTime();
    checkLimits();
    checkReversals();
    checkCoarseCorner();
    checkEdges();
    return 0;
}
