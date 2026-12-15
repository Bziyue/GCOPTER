#include "TrajectoryOptAdapters/BezierPenaltyCost.hpp"
#include <cstdlib>
#include <iostream>
#include <new>
#include <type_traits>
#include <utility>
#include <stdexcept>

namespace
{
std::size_t allocations = 0;
bool reject_new = false;
}

/** @brief 跟踪容器分配并按需模拟内存耗尽。 */
void *operator new(std::size_t bytes)
{
    ++allocations;
    if (!reject_new)
    {
        if (void *p = std::malloc(bytes ? bytes : 1))
        {
            return p;
        }
    }
    throw std::bad_alloc{};
}

void operator delete(void *p) noexcept
{
    std::free(p);
}

void operator delete(void *p, std::size_t) noexcept
{
    std::free(p);
}

#ifdef GCOPTER_TRACK_MALLOC
extern "C" void *__real_malloc(std::size_t bytes);
extern "C" void *__wrap_malloc(std::size_t bytes)
{
    ++allocations;
    return __real_malloc(bytes);
}
#endif

using Spline = SplineTrajectory::QuinticSplineND<3>;
using Hull = SplineTrajectory::ConvexHullWorkspace<3>;
using Parameters = SplineTrajectory::ParameterView<Spline>;
using Gradient = SplineTrajectory::CoefficientGradientView<Spline>;

void require(bool good, const char *message)
{
    if (!good)
    {
        throw std::runtime_error(message);
    }
}

/** @brief 用非连续激活片和常量密度检查零空间偏导下的显式时间项。 */
struct SelectivePenalty
{
    unsigned mask = 0;
    double operator()(int piece, int, double, const Eigen::Vector3d &p,
                      Eigen::Vector3d &partial, double &) const
    {
        if (mask & (1u << piece))
        {
            partial = p;
            return 0.5 * p.squaredNorm();
        }
        return 1.25;
    }
};

/** @brief 以独立全量反传为参照，检查稀疏列表的复用及梯度累加。 */
void compareDense(const Parameters &state)
{
    traj_opt_adapters::BezierPenaltyCost<Spline, SelectivePenalty> sparse;
    require(!sparse.prepare(2, -1, 1, 0, 0.01), "negative depth");
    for (double speed : {1.4, 0.0})
    {
        const double weight = speed > 0 ? 7 : 0;
        require(sparse.prepare(2, 2, speed, weight, 0.01), "penalty topology");
        for (unsigned mask : {0xffu, 0x52u, 0u, 0x81u, 0x66u})
        {
            sparse.position.mask = mask;
            Spline::CoefficientMatrix actual = Spline::CoefficientMatrix::Constant(12, 3, 0.125);
            Spline::CoefficientMatrix expected = actual;
            Eigen::VectorXd times = Eigen::VectorXd::Constant(2, 0.25);
            Eigen::VectorXd reference = times;
            double start = 0.5;
            Gradient g{actual, times, start};
            const auto cost = sparse(state, g);
            require(bool(cost), "matching topology");
            double total = 0;
            for (int derivative = 0; derivative <= (weight > 0 ? 1 : 0); ++derivative)
            {
                Hull hull;
                hull.update(state.polynomial, {derivative, 2});
                const int width = hull.controlsPerPiece();
                const double count = width * hull.piecesPerSegment();
                Hull::CoefficientMatrix partials(hull.controls().rows(), 3);
                int active = 0;
                for (int row = 0; row < partials.rows(); ++row)
                {
                    const int piece = row / width;
                    const int seg = hull.pieceInfo(piece).source_segment;
                    const Eigen::Vector3d point = hull.controls().row(row).transpose();
                    Eigen::Vector3d partial = Eigen::Vector3d::Zero();
                    double violation = 0;
                    const double density = derivative == 0
                        ? sparse.position(piece, seg, 0, point, partial, violation)
                        : traj_opt_components::accumulateVelocityBoundPenalty(point, speed, 0.01, weight, partial);
                    partials.row(row) = (state.durations[seg] / count * partial).transpose();
                    total += state.durations[seg] / count * density;
                    reference[seg] += density / count;
                    if (!partial.isZero())
                    {
                        active |= 1 << piece;
                    }
                }
                if (derivative == 1)
                {
                    require(active != 0 && active != 0xff, "velocity activation must be sparse");
                }
                hull.backwardAdd(partials, expected, reference);
            }
            require(std::abs(total - cost.cost) < 1e-12 && start == 0.5, "density and start time");
            require(actual == expected && times == reference,
                    "sparse pullback must match full pullback");
        }
    }
}

/** @brief 同一源段第 0、2 片的首行乘上密度权重后恰为 ±2^54。 */
struct CancellationPenalty
{
    double operator()(int piece, int, double alpha, const Eigen::Vector3d &,
                      Eigen::Vector3d &partial, double &) const
    {
        if ((piece == 0 || piece == 2) && alpha == 0.25 * piece)
        {
            partial.x() = std::ldexp(piece == 0 ? 24.0 : -24.0, 54);
        }
        return 0.0;
    }
};

/** @brief 大数先在源段内相消，再叠加已有偏导 1，不能分批吞掉已有贡献。 */
void checkCancellation()
{
    SplineTrajectory::SplineInput<3> input;
    input.durations = {1.0};
    input.waypoints.resize(2, 3);
    input.waypoints << 0,0,0, 1,0,0;
    Spline spline;
    require(bool(spline.update(input)), "unit duration");
    Parameters p{spline.polynomial(), input.durations, input.waypoints, input.boundary, 0.0};
    Spline::CoefficientMatrix actual = Spline::CoefficientMatrix::Ones(6, 3);
    Spline::CoefficientMatrix expected = actual;
    Eigen::VectorXd times = Eigen::VectorXd::Ones(1);
    Eigen::VectorXd reference = times;
    double start = 1.0;
    Gradient g{actual, times, start};
    traj_opt_adapters::BezierPenaltyCost<Spline, CancellationPenalty> penalty;
    require(penalty.prepare(1, 2, 1, 0, 0.01), "cancellation topology");
    require(bool(penalty(p, g)), "cancellation evaluation");
    Hull hull;
    hull.update(p.polynomial, {SplineTrajectory::Deriv::Pos, 2});
    Hull::CoefficientMatrix rows = Hull::CoefficientMatrix::Zero(24, 3);
    rows(0, 0) = std::ldexp(1.0, 54);
    rows(12, 0) = -rows(0, 0);
    hull.backwardAdd(rows, expected, reference);
    require(expected(0, 0) == 1.0 && actual == expected && times == reference && start == 1.0,
            "fragmented leaves lost the existing gradient");
}

/** @brief 验证预算、分配失败、拓扑拒绝及移动后首次求值的无分配保证。 */
void checkWorkspace(const Parameters &state)
{
    using Penalty = traj_opt_adapters::BezierPenaltyCost<Spline, SelectivePenalty>;
    static_assert(!std::is_copy_constructible_v<Penalty> && !std::is_copy_assignable_v<Penalty>);
    using Code = SplineTrajectory::ErrorCode;
    Penalty penalty;
    Spline::CoefficientMatrix rows = Spline::CoefficientMatrix::Ones(12, 3);
    Eigen::VectorXd times = Eigen::VectorXd::Ones(2);
    double start = 1.0;
    Gradient g{rows, times, start};
    const auto reject = [&](Penalty &cost, const Parameters &p, Gradient &out, Code code)
    {
        const auto before_rows = rows;
        const auto before_times = times;
        const auto before_start = start;
        const auto result = cost(p, out);
        require(!result && result.status.code == code && std::isinf(result.cost), "topology rejected");
        require(rows == before_rows && times == before_times && start == before_start, "rejection changed gradients");
    };
    reject(penalty, state, g, Code::NotPrepared);
    require(penalty.prepare(2, 2, 1, 7, 0.01), "initial workspace");
    const auto before_budget = allocations;
    reject_new = true;
    const bool oversized = penalty.prepare(128, 16, 1, 7, 0.01);
    reject_new = false;
    require(!oversized && allocations == before_budget, "reject over budget before allocation");
    reject(penalty, state, g, Code::NotPrepared);
    require(!penalty.prepare(std::numeric_limits<int>::max(), 16, 1, 7, 0.01), "index overflow");
    require(!penalty.prepare(2, 2, 1, 7, 0.01, 1), "custom budget");
    require(penalty.prepare(2, 2, 1, 0, 0.01, 8192), "position-only budget");
    require(!penalty.prepare(2, 2, 1, 7, 0.01, 8192), "velocity also consumes budget");
    reject_new = true;
    const bool prepared = penalty.prepare(2, 2, 1, 7, 0.01);
    reject_new = false;
    require(!prepared, "allocation failure");
    reject(penalty, state, g, Code::NotPrepared);

    require(penalty.prepare(1, 2, 1, 7, 0.01), "smaller topology");
    reject(penalty, state, g, Code::DimensionMismatch);
    require(penalty.prepare(2, 2, 1, 7, 0.01), "matching workspace");
    Gradient short_rows{rows.topRows(11), times, start};
    Gradient short_times{rows, times.head(1), start};
    reject(penalty, state, short_rows, Code::DimensionMismatch);
    reject(penalty, state, short_times, Code::DimensionMismatch);
    const auto cubic = Spline::Polynomial::create(state.polynomial.breakpoints(),
                                                   Spline::CoefficientMatrix::Zero(8, 3), 4);
    const Parameters narrower{cubic, state.durations, state.waypoints, state.boundary, 0.0};
    reject(penalty, narrower, g, Code::DimensionMismatch);
    const std::vector<double> durations{1.0};
    const Parameters wrong{state.polynomial, durations, state.waypoints, state.boundary, 0.0};
    reject(penalty, wrong, g, Code::DimensionMismatch);

    Penalty moved(std::move(penalty));
    reject(penalty, state, g, Code::NotPrepared);
    const auto evaluate = [&](Penalty &cost, unsigned mask)
    {
        cost.position.mask = mask;
        const auto before = allocations;
        const auto result = cost(state, g);
        require(result && allocations == before, "allocation during moved workspace evaluation");
    };
    evaluate(moved, 0xffu);
    penalty = std::move(moved);
    reject(moved, state, g, Code::NotPrepared);
    evaluate(penalty, 0x52u);
    evaluate(penalty, 0x81u);
    evaluate(penalty, 0u);
}

/** @brief 对比联合运动学工作区与三次独立控制点变换，包括固定系数的时长偏导。 */
void checkKinematics(const Spline::Polynomial &poly)
{
    SplineTrajectory::BezierKinematicsWorkspace<3> joint;
    joint.prepare(poly, 2);
    require(joint.isPrepared(), "kinematics preparation");
    joint.update(poly);
    Hull::CoefficientMatrix expected = Hull::CoefficientMatrix::Zero(poly.coefficients().rows(), 3);
    Hull::CoefficientMatrix actual = expected;
    Eigen::VectorXd reference = Eigen::VectorXd::Zero(poly.numSegments());
    Eigen::VectorXd times = reference;
    const auto compare = [&](SplineTrajectory::DerivativeOrder order, const Hull::CoefficientMatrix &controls)
    {
        Hull separate;
        separate.update(poly, {order, 2});
        require(separate.isValid() && separate.controls().isApprox(controls, 1e-12), "kinematics controls");
        separate.backwardAdd(controls, expected, reference);
    };
    // 取各控制点平方范数之和的一半为代价，对控制点的偏导恰等于自身。
    compare(SplineTrajectory::Deriv::Pos, joint.positions());
    compare(SplineTrajectory::Deriv::Vel, joint.velocities());
    compare(SplineTrajectory::Deriv::Acc, joint.accelerations());
    joint.backwardAdd(joint.positions(), joint.velocities(), joint.accelerations(), actual, times);
    require(actual.isApprox(expected, 1e-12) && times.isApprox(reference, 1e-12), "kinematics pullback");
}

/** @brief 两端均在 y=0，检查控制点能捕获端点采样遗漏的中段越界。 */
void checkOvershoot()
{
    SplineTrajectory::BoundaryConditions<3> bc;
    bc.start.v = Eigen::Vector3d(1, 6, 0);
    bc.end.v = Eigen::Vector3d(1, -6, 0);
    Spline::WaypointMatrix points(2, 3);
    points << 0,0,0, 1,0,0;
    Spline curve;
    require(bool(curve.update({1.0}, points, 0.0, bc)), "overshoot spline");
    Hull coarse, fine;
    coarse.update(curve.polynomial(), {SplineTrajectory::Deriv::Pos, 0});
    fine.update(curve.polynomial(), {SplineTrajectory::Deriv::Pos, 2});
    require(coarse.isValid() && fine.isValid(), "hull topology");
    const double midpoint = curve.polynomial().evaluate(0.5).y();
    require(midpoint > 0.2, "midpoint violates y <= 0.2");
    require(fine.controls().col(1).maxCoeff() >= midpoint - 1e-10, "hull detects between-node overshoot");
    require(fine.controls().col(1).maxCoeff() < coarse.controls().col(1).maxCoeff(), "subdivision tightens bound");
    for (int piece = 0; piece < fine.numPieces(); ++piece)
    {
        const auto &info = fine.pieceInfo(piece);
        for (int k = 0; k <= 16; ++k)
        {
            const double alpha = k / 16.0;
            Eigen::Matrix<double, 6, 3> cp = fine.controls().middleRows(piece * 6, 6);
            for (int degree = 5; degree > 0; --degree)
            {
                for (int i = 0; i < degree; ++i)
                {
                    cp.row(i) = ((1 - alpha) * cp.row(i) + alpha * cp.row(i + 1)).eval();
                }
            }
            const auto p = curve.polynomial().evaluate(info.start_time + alpha * info.duration);
            require((cp.row(0).transpose() - p).norm() < 1e-10, "de Casteljau preserves curve");
        }
    }
}

int main()
{
    SplineTrajectory::SplineOptimizer<Spline> optimizer;
    SplineTrajectory::SplineInput<3> problem;
    problem.durations = {1.1, 1.3};
    problem.waypoints.resize(3, 3);
    problem.waypoints << 0,0,1, 1,0.8,1.5, 2,0,1;
    traj_opt_components::PolyhedraH polys(1);
    polys[0].resize(3, 4);
    polys[0] << 0,1,0,-0.2, 0,-1,0,-0.2, 0,0,1,-1.1;
    Eigen::VectorXi indices = Eigen::VectorXi::Zero(2);
    traj_opt_adapters::BezierPenaltyCost<Spline, traj_opt_adapters::SegmentPolytopePenalty> cost;
    cost.position = {&polys, &indices, 0.01, 13};
    require(cost.prepare(2, 2, 0.3, 7, 0.01), "active penalty");
    struct Objective
    {
        decltype(cost) &coefficient;
    } objective{cost};
    require(bool(optimizer.prepare(problem, objective)), "prepare");
    const auto x = optimizer.initialGuess();
    const auto checked = SplineTrajectory::checkGradients(optimizer, x, objective);
    std::cout << "active position + speed gradient error " << checked.relative_error << '\n';
    require(checked && checked.relative_error < 2e-6, "active Bézier penalty full gradient");
    require(cost.max_position_violation > 0 && cost.max_speed_violation > 0, "test constraints must be active");
    require(bool(optimizer.update(x)), "accepted candidate");
    checkCancellation();
    checkWorkspace(optimizer.parameters());
    compareDense(optimizer.parameters());
    checkKinematics(optimizer.polynomial());
    checkOvershoot();

    // 适配器直接返回失败，优化器应把它传播到外层并撤销整次试算的梯度。
    require(cost.prepare(1, 2, 0.3, 7, 0.01), "mismatched callback");
    Eigen::VectorXd gradient = Eigen::VectorXd::Ones(x.size());
    const auto rejected = optimizer.evaluate(x, gradient, objective);
    require(!rejected && rejected.status.code == SplineTrajectory::ErrorCode::DimensionMismatch &&
            std::isinf(rejected.cost) && gradient.isZero(0), "propagate callback rejection");
    std::cout << "PASS: overshoot, subdivision, reconstruction and active constraints\n";
}
