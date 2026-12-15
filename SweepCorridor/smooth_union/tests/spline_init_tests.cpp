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

using Basis = SplineTrajectory::ConvexHullBasis;
using Polynomial = SplineTrajectory::PPolyND<3>;

/** @brief 生成任意次数的三维幂基单段，起始时刻特意取非零。 @param rows 升幂系数。 @return 时长一秒的多项式。 */
Polynomial curve(const Path& rows) {
    Polynomial::CoefficientMatrix coefficients(rows.size(), 3);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        coefficients.row(i) = rows[i].transpose();
    }
    return Polynomial({2, 3}, coefficients, static_cast<int>(rows.size()));
}

/**
 * @brief 独立复查叶子无缝覆盖全时轴，逐点比对硬面见证和连续上界。
 * @param c 被认证走廊。
 * @param poly 分段多项式。
 * @param cert 认证结果。
 * @param margin 要求的净空。
 */
void checkLeaves(const Corridor& c, const auto& poly, const SplineHullCertResult& cert, double margin) {
    assert(cert && cert.polytope_certified && cert.field_certified && !cert.observed_violation);
    assert(cert.max_phi_bound <= -margin && !cert.pieces.empty());
    int segment = 0;
    double begin = 0;
    for (const auto& leaf : cert.pieces) {
        assert(leaf.source_segment == segment && leaf.begin == begin && leaf.end > begin);
        assert(leaf.field_certified && leaf.max_phi_bound <= cert.max_phi_bound);
        assert(leaf.witness_cell >= 0 && static_cast<std::size_t>(leaf.witness_cell) < c.cellCount());
        const auto& cell = c.cells()[leaf.witness_cell];
        const auto piece = poly[segment];
        for (int j = 0; j <= 64; ++j) {
            const double t = std::lerp(begin, leaf.end, j / 64.0) * piece.duration();
            const Vec3 x = piece.evaluateLocal(t);
            assert(c.query(x).value <= leaf.max_phi_bound);
            for (std::size_t i = 0; i < cell.faceCount(); ++i) {
                assert(cell.face(i).signedDistance(x) < 0);
            }
        }
        begin = leaf.end;
        if (begin == 1) {
            ++segment;
            begin = 0;
        }
    }
    assert(segment == poly.numSegments() && begin == 0);
}

/** @brief 验证静止单段、初始化内嵌证书及独立样条与固定容量多项式入口。 */
template <int Order>
void checkOrders() {
    const auto c = makeCorridor({{0, 0, 0}, {2, 0, 0}});
    for (const auto basis : {Basis::Bezier, Basis::MINVO}) {
        SplineInitOptions options;
        options.hull.basis = basis;
        options.safety_margin = 0.1;
        const auto r = initializeSpline<Order>(c, {}, options);
        assert(r && r.feasible && r.field_certified && r.polytope_certified);
        assert(r.certified_pieces == 1 && r.max_subdivision_depth == 0);
        assert(r.max_phi <= r.max_phi_bound && r.max_phi_bound <= -options.safety_margin);
        assert(denseMaximum(c, r) <= r.max_phi_bound);
        options.hull.safety_margin = options.safety_margin;
        const auto cert = certifySplineHull(c, r.spline, options.hull);
        checkLeaves(c, r.spline.polynomial(), cert, options.safety_margin);
        assert(cert.max_phi_bound == r.max_phi_bound);
        const auto direct = certifySplineHull(c, r.spline.polynomial(), options.hull);
        assert(direct && direct.max_phi_bound == cert.max_phi_bound);
    }
}

/** @brief 检查 MINVO 数值负权、单位和误差与转换余量，覆盖整个 0 到 7 阶表。 */
void checkMinvo() {
    for (int degree = 0; degree <= 7; ++degree) {
        const auto& map = detail::hull::minvoMap(degree);
        assert(map.inflation > 0 && map.inflation < 1e-5);
        const Eigen::MatrixXd inverse = map.matrix.inverse();
        for (int j = 0; j <= 1024; ++j) {
            const double t = j / 1024.0;
            Eigen::MatrixXd weights = inverse;
            for (int k = degree; k > 0; --k) {
                for (int i = 0; i < k; ++i) {
                    weights.row(i) = ((1 - t) * weights.row(i) + t * weights.row(i + 1)).eval();
                }
            }
            assert(weights.row(0).minCoeff() >= -map.negative);
            assert(std::abs(weights.row(0).sum() - 1) <= map.unity);
        }
    }
}

/** @brief 跨单元直线需要细分；重叠区域的窄段只有全局球界能证明场深度。 */
void checkSeams() {
    const auto c = makeCorridor({{-5, 0, 0}, {5, 0, 0}}, 1);
    assert(c.cellCount() == 2);
    const auto line = curve({{-5, 0, 0}, {10, 0, 0}, Vec3::Zero(), Vec3::Zero()});
    const auto curved = curve({{-5, 0, 0}, {0, 1.6, 0}, {30, -1.6, 0}, {-20, 0, 0}});
    const Vec3 center(0, 1 - c.blendWidth() / 3, 0);
    assert(c.query(center).value < 0);
    assert(c.repairField(0, center).value > 0 && c.repairField(1, center).value > 0);
    const auto bridge = curve({center, {0.0001, 0, 0}});
    for (const auto basis : {Basis::Bezier, Basis::MINVO}) {
        SplineHullCertOptions options;
        options.basis = basis;
        const auto cert = certifySplineHull(c, line, options);
        checkLeaves(c, line, cert, 0);
        assert(cert.max_subdivision_depth > 0 && cert.pieces.size() >= 2);
        checkLeaves(c, curved, certifySplineHull(c, curved, options), 0);
        const auto ball = certifySplineHull(c, bridge, options);
        checkLeaves(c, bridge, ball, 0);
        assert(ball.pieces.front().used_ball);
        options.safety_margin = 0.1;
        const auto shallow = certifySplineHull(c, bridge, options);
        assert(!shallow && shallow.polytope_certified && !shallow.field_certified && shallow.observed_violation);
        options.safety_margin = 0;
        options.max_subdivision_depth = 0;
        const auto unknown = certifySplineHull(c, line, options);
        assert(!unknown && !unknown.observed_violation && unknown.status == Status::VerificationFailed);
        options.max_subdivision_depth = 12;
        options.max_leaves = 1;
        assert(certifySplineHull(c, line, options).status == Status::Capacity);
        options.budget_ms = 1e-12;
        assert(certifySplineHull(c, line, options).status == Status::Timeout);
    }
    SplineHullCertOptions bad;
    bad.max_subdivision_depth = -1;
    assert(certifySplineHull(c, line, bad).status == Status::InvalidInput);
    assert(certifySplineHull(c, Polynomial{}).status == Status::InvalidInput);
    assert(certifySplineHull({}, line).status == Status::InvalidInput);
    Path coefficients(10, Vec3::Zero());
    coefficients.back().x() = 0.1;
    const auto higher = curve(coefficients);
    checkLeaves(c, higher, certifySplineHull(c, higher), 0);
    coefficients.resize(66, Vec3::Zero());
    coefficients.back().x() = 0.1;
    const auto wide = curve(coefficients);
    checkLeaves(c, wide, certifySplineHull(c, wide), 0);
    bad = {};
    bad.basis = Basis::MINVO;
    assert(certifySplineHull(c, higher, bad).status == Status::InvalidInput);
}

/** @brief 端点安全但中间切过凹角，或仅在四分之一处越界，均不得授予证书。 */
void checkViolations() {
    const auto bend = makeCorridor({{0, 0, 0}, {4, 0, 0}, {4, 4, 0}}, 0.2);
    const auto diagonal = curve({{0, 0, 0}, {4, 4, 0}, Vec3::Zero(), Vec3::Zero()});
    const auto box = makeCorridor({{-1, 0, 0}, {1, 0, 0}}, 1);
    const auto spike = curve({{0, 0, 0}, {0, 24, 0}, {0, -72, 0}, {0, 48, 0}});
    for (const auto basis : {Basis::Bezier, Basis::MINVO}) {
        SplineHullCertOptions options;
        options.basis = basis;
        assert(bend.contains(diagonal.evaluate(2)) && bend.contains(diagonal.evaluate(3)));
        const auto corner = certifySplineHull(bend, diagonal, options);
        assert(!corner && corner.observed_violation && corner.max_sampled_phi > 0);
        assert(corner.max_subdivision_depth == 0 && !corner.polytope_certified);
        assert(box.contains(spike.evaluate(2)) && box.contains(spike.evaluate(2.5)) && box.contains(spike.evaluate(3)));
        const auto hidden = certifySplineHull(box, spike, options);
        assert(!hidden && hidden.observed_violation && hidden.max_subdivision_depth == 1);
        SplineInitOptions init;
        init.hull.basis = basis;
        Boundary boundary;
        boundary.start_velocity.y() = 2;
        const auto recovered = initializeSpline<5>(bend, boundary, init);
        assert(recovered && recovered.feasible && recovered.refinement_rounds > 0);
        checkLeaves(bend, recovered.spline.polynomial(), certifySplineHull(bend, recovered.spline, options), 0);
    }
}

/** @brief 高坐标下正确处理平移后的控制点及邻近障碍分离面，错误提示编号不影响查询。 */
void checkLargeHull() {
    const Vec3 o(1e9, -1e9, 1e9);
    const auto obstacles = ObstacleMap::fromPoints({o + Vec3(0, 1, 1)});
    const Bounds bounds{o - Vec3::Constant(10), o + Vec3::Constant(10)};
    Options options;
    options.explore_rays = 0;
    const auto g = Generator(options).generate({o - Vec3::UnitX(), o + Vec3::UnitX()}, obstacles, bounds);
    assert(g && audit(g.corridor, obstacles, bounds, options));
    const auto line = curve({o - Vec3::UnitX(), {2, 0, 0}, Vec3::Zero(), Vec3::Zero()});
    const auto outside = curve({o + Vec3(0, 1, 1)});
    for (auto basis : {Basis::Bezier, Basis::MINVO}) {
        SplineHullCertOptions cert;
        cert.basis = basis;
        checkLeaves(g.corridor, line, certifySplineHull(g.corridor, line, cert), 0);
        assert(!certifySplineHull(g.corridor, outside, cert));
    }
    const auto c = makeCorridor({{-6, 0, 0}, {0, 0, 0}, {0, 7, 0}, {6, 7, 0}}, 1);
    for (int initial : {-1, 0, 1, 2, 999}) {
        int hint = initial;
        for (int j = 0; j <= 200; ++j) {
            const Vec3 x(-6 + j * 0.05, 0.032 * j, 0.1);
            const auto hinted = c.query(x, hint);
            const auto plain = c.query(x);
            assert(hinted.value == plain.value && hinted.gradient == plain.gradient);
            assert(hint == c.witnessCell(x) && hint >= 0);
            int expected = 0;
            for (int i = 1; i < static_cast<int>(c.cellCount()); ++i) {
                if (c.repairField(i, x).value < c.repairField(expected, x).value) {
                    expected = i;
                }
            }
            assert(hint == expected);
        }
    }
}

/** @brief 场值远大于控制点坐标时，硬面、圆角和连续界仍须向上包住端点。 */
void checkWideFieldBounds() {
    const Vec3 x(-1e7, 0, 0);
    const Face face{Vec3::UnitX(), -std::ldexp(1.0, -31)};
    const long double exact = static_cast<long double>(x.x()) - face.bound;
    assert(detail::safeSignedDistance(face, x) >= exact);

    // Horner 与控制点转换的加法次序不同，端点恰落在大框面距离的舍入分界处。
    Polynomial::CoefficientMatrix rows = Polynomial::CoefficientMatrix::Zero(4, 3);
    rows.col(0) << 0.59999999534338722, -0.4, -0.1, -0.1;
    const Polynomial p({0, 1}, rows, 4);
    const double ulp = x.x() - std::nextafter(x.x(), -detail::infinity);
    const Bounds world{{x.x() - 0.2520001 - 2 * ulp, -4e7, -4e7}, Vec3::Constant(4e7)};
    for (std::size_t count : {1, 2}) {
        Options options;
        options.explore_rays = 0;
        options.local_range = 2e7;
        options.local_progress = 1e7 / count;
        const auto g = Generator(options).generate({x, Vec3::Zero()}, ObstacleMap::fromPoints({}), world);
        assert(g && g.corridor.cellCount() == count && g.corridor.cells()[0].cap_width == ulp);
        const double endpoint = g.corridor.query(p.evaluate(1)).value;
        for (auto basis : {Basis::Bezier, Basis::MINVO}) {
            SplineHullCertOptions proof;
            proof.basis = basis;
            const auto cert = certifySplineHull(g.corridor, p, proof);
            assert(cert && endpoint <= cert.max_phi_bound);
            proof.safety_margin = std::nextafter(-endpoint, detail::infinity);
            assert(!certifySplineHull(g.corridor, p, proof));
        }
    }
}

/** @brief 秒幂基在高次中间步骤已经溢出，即使归一化控制点有限也不能授证。 */
void checkHornerOverflow() {
    const auto c = makeCorridor({{-1, 0, 0}, {1, 0, 0}});
    Polynomial::CoefficientMatrix rows = Polynomial::CoefficientMatrix::Zero(308, 3);
    rows.bottomRows(3).col(1).setConstant(1.78e308);
    const Polynomial p({0, 0.1}, rows, 308);
    assert(p.isValid() && !p.evaluate(0.05).allFinite());
    const auto cert = certifySplineHull(c, p);
    assert(cert.status == Status::NumericalFailure && !cert.message.empty());
    assert(!cert.polytope_certified && !cert.field_certified && cert.pieces.empty());
}

/** @brief 大场值中的亚 ULP 试探步不得靠延迟求值累计越过清距下界。 */
void checkDeferredClearance() {
    Options options;
    options.local_range = 2e9;
    options.explore_rays = 0;
    const Bounds world{Vec3::Constant(-3e9), Vec3::Constant(3e9)};
    const Path seed{{0, 0, 0}, {4, 0, 0}, {4, 4, 0}};
    const auto g = Generator(options).generate(seed, ObstacleMap::fromPoints({}), world);
    assert(g);
    CenteredPathOptions cfg;
    cfg.sample_spacing = 20;
    cfg.iterations = 0;
    const auto raw = buildCenteredPath(g.corridor, cfg);
    assert(raw && raw.points.size() == 3);
    cfg.iterations = 16;
    cfg.smooth_weight = 2e-7;
    cfg.min_clearance = std::nextafter(raw.clearances[1], 0.0);
    cfg.preferred_clearance = cfg.min_clearance;
    const auto path = buildCenteredPath(g.corridor, cfg);
    assert(path && path.clearances[1] >= cfg.min_clearance);
    assert(path.clearances[1] == -g.corridor.query(path.points[1]).value);
}

/** @brief 左右半区间硬见证不同，一侧场深度不足只应撤销场证书。 */
void checkPartialProof() {
    const auto c = makeCorridor({{-5, 0, 0}, {5, 0, 0}}, 1);
    for (double k : {4.8, 5.1}) {
        for (bool reverse : {false, true}) {
            const auto p = reverse ? curve({{-5, 0, 0}, {10, k, 0}, {0, -2 * k, 0}, {0, k, 0}}) :
                                     curve({{-5, 0, 0}, {10, 0, 0}, {0, k, 0}, {0, -k, 0}});
            SplineHullCertOptions options;
            options.safety_margin = 0.2;
            const auto cert = certifySplineHull(c, p, options);
            assert(cert.status == Status::VerificationFailed && cert.observed_violation);
            assert(cert.polytope_certified && !cert.field_certified);
            assert(k != 4.8 || cert.pieces.size() == 2);
            double begin = 0;
            for (const auto& leaf : cert.pieces) {
                assert(leaf.begin == begin && leaf.end > begin);
                assert(leaf.witness_cell == (begin < 0.5 ? 0 : 1));
                assert(leaf.field_certified == (reverse ? begin >= 0.5 : begin < 0.5));
                begin = leaf.end;
            }
            assert(begin == 1);
        }
    }
    // 第一段已经有明确反例，第二段耗尽叶预算或数值失效都必须保留反例。
    Polynomial::CoefficientMatrix rows = Polynomial::CoefficientMatrix::Zero(8, 3);
    rows(0, 1) = 2;
    rows(4, 0) = -5;
    rows(5, 0) = 10;
    SplineHullCertOptions options;
    options.max_leaves = 2;
    for (Status status : {Status::Capacity, Status::NumericalFailure}) {
        if (status == Status::NumericalFailure) {
            rows(7, 0) = 1.78e308;
        }
        const Polynomial p({0, 1, 2}, rows, 4);
        const auto cert = certifySplineHull(c, p, options);
        assert(cert.status == status && cert.observed_violation && cert.max_sampled_phi > 0);
        assert(!cert.message.empty() && !cert.polytope_certified && !cert.field_certified);
        assert(cert.pieces.empty() && cert.max_phi_bound == detail::infinity);
    }
    // 首段消耗两次二分，右半区间回滚到父见证也不退回预算。
    rows.setZero();
    rows(0, 0) = -5;
    rows(1, 0) = 10;
    rows(2, 1) = 4.8;
    rows(3, 1) = -4.8;
    rows(4, 0) = -5;
    rows(5, 0) = 10;
    options.safety_margin = 0.2;
    options.max_leaves = 4;
    const Polynomial both({0, 1, 2}, rows, 4);
    const auto exhausted = certifySplineHull(c, both, options);
    assert(exhausted.status == Status::Capacity && exhausted.observed_violation);
    options.max_leaves = 5;
    const auto partial = certifySplineHull(c, both, options);
    assert(partial.status == Status::VerificationFailed && partial.polytope_certified);
    assert(partial.pieces.size() == 4 && !partial.field_certified);
}

/** @brief 恢复场值必须严格按实际双精度比较，提示顺序不改变并列取首。 */
void checkWitnessRounding() {
    Options options;
    options.local_range = 1;
    options.explore_rays = 0;
    const auto map = ObstacleMap::fromPoints({{0.5, 0.9, 0}});
    const Bounds world{Vec3::Constant(-30), Vec3::Constant(30)};
    const auto g = Generator(options).generate({{-5, 0, 0}, {5, 0, 0}}, map, world);
    assert(g && g.corridor.cellCount() == 2);
    const auto& c = g.corridor;
    for (const auto& x : Path{{0.018658141047424727, -0.1998, 0.2}, {0.01924666362444033, -0.1984, 0.2}}) {
        const int expected = c.repairField(0, x).value <= c.repairField(1, x).value ? 0 : 1;
        assert(c.witnessCell(x) == expected);
        int hint = 1 - expected;
        assert(c.query(x, hint).value == c.query(x).value && hint == expected);
    }
}

/** @brief 两等分恰好漏掉三次曲线正峰，未认证段需独立加密诊断。 */
void checkFailedPeak() {
    const auto line = makeCorridor({{0, 0, 0}, {1, 0, 0}}, 1);
    Boundary bc;
    bc.start_velocity.y() = 13;
    SplineInitOptions options;
    options.check_samples_per_segment = 2;
    options.max_refinement_rounds = 0;
    options.hull.max_subdivision_depth = 0;
    const auto result = initializeSpline<3>(line, bc, options);
    assert(result && !result.feasible && result.max_phi > 0);
    assert(std::abs(result.max_phi - denseMaximum(line, result)) < 1e-4);
    assert(result.min_clearance == -result.max_phi);
}

/** @brief 预置即将到期的轮询计数，确定性验证树、单元面扫描和大活动集均可中断。 */
void checkFieldDeadline() {
    const auto interrupted = [](const auto& run) {
        detail::Deadline timer(1, detail::Clock::now() - std::chrono::seconds(1));
        for (int k = 0; k < 1023; ++k) {
            timer.obstacle();
        }
        try {
            run(timer);
        } catch (const detail::DeadlineExceeded&) {
            return true;
        }
        return false;
    };
    Options options;
    options.explore_rays = 0;
    options.local_progress = 0.0625;
    const Bounds world{Vec3::Constant(-30), Vec3::Constant(30)};
    const auto g = Generator(options).generate({{-5, 0, 0}, {5, 0, 0}}, ObstacleMap::fromPoints({}), world);
    assert(g && g.corridor.cellCount() == 160);
    const Vec3 x = Vec3::Zero();
    int hint = -1;
    assert(interrupted([&](auto& t) { detail::HullAccess::query(g.corridor, x, hint, t); }));
    detail::Deadline timer(100);
    const auto jet = detail::HullAccess::query(g.corridor, x, hint, timer);
    const auto plain = g.corridor.query(x);
    assert(jet.value == plain.value && jet.gradient == plain.gradient);
    detail::Draft cell;
    cell.face_width = 1;
    cell.faces.resize(2048, Face{Vec3::UnitX(), 0});
    detail::Jets jets;
    assert(interrupted([&](auto& t) { detail::cellField(cell, x, {}, jets, false, &t); }));
    for (int i = 0; i < 2048; ++i) {
        jets.add(i * 1e-6, Vec3::UnitX());
    }
    assert(interrupted([&](auto& t) { detail::unionField(jets, 0, 1, &t); }));
    assert(interrupted([&](auto& t) { detail::envelope(jets, 1, 2, 0, &t); }));
}

/** @brief 注入分配异常和诊断写入异常，验证三入口共用的状态映射不会再次抛出。 */
void checkFailureMessages() {
    SplineHullCertResult cert;
    detail::runSpline(cert, "timeout", [] { throw std::bad_alloc{}; });
    assert(cert.status == Status::Capacity && cert.message == "out of memory");
    CenteredPath path;
    detail::runSpline(path, "timeout", [] { throw std::length_error("too large"); });
    assert(path.status == Status::Capacity && !path.message.empty());
    struct RejectMessage {
        void operator=(const char*) {
            throw std::bad_alloc{};
        }
        void clear() noexcept {
        }
    };
    struct ResultStub {
        Status status = Status::Success;
        RejectMessage message;
    };
    ResultStub failed;
    detail::runSpline(failed, "timeout", [] {
        throw detail::Failure{Status::NumericalFailure, "unrepresentable normalized polynomial"};
    });
    assert(failed.status == Status::NumericalFailure);
    const auto invalid = certifySplineHull({}, Polynomial{});
    assert(invalid.status == Status::InvalidInput && !invalid.message.empty());
    assert(!buildCenteredPath({}).message.empty() && !initializeSpline<3>({}).message.empty());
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
    checkOrders<3>();
    checkOrders<5>();
    checkOrders<7>();
    checkMinvo();
    checkSeams();
    checkViolations();
    checkLargeHull();
    checkWideFieldBounds();
    checkHornerOverflow();
    checkDeferredClearance();
    checkPartialProof();
    checkWitnessRounding();
    checkFailedPeak();
    checkFieldDeadline();
    checkFailureMessages();
    return 0;
}
