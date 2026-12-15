#include "SplineTrajectory/SplineOptimizer.hpp"
#include "SplineTrajectory/SplineConvexHull.hpp"
#include "misc/trajectory_sampling.hpp"
#include <iostream>
#include <limits>
#include <stdexcept>

void require(bool good, const char *message)
{
    if (!good)
    {
        throw std::runtime_error(message);
    }
}

/** @brief 对三个阶次复核控制点、段时间及边界变量反传，并验证拒绝后可恢复。 */
template<class Spline>
void check()
{
    SplineTrajectory::SplineOptimizer<Spline> optimizer;
    SplineTrajectory::SplineInput<3> problem;
    problem.durations = {1.1, 1.4, 0.9};
    problem.waypoints.resize(4, 3);
    problem.waypoints << 0,0,1, 1,0.8,1.2, 2,-0.4,1.6, 3,0,1;
    SplineTrajectory::ConvexHullWorkspace<3> hull;
    hull.prepare(3, Spline::kCoefficientCount, {SplineTrajectory::Deriv::Pos, 2});
    require(hull.isPrepared(), "hull preparation");
    typename Spline::CoefficientMatrix cp_gradient(hull.controls().rows(), 3);
    auto hull_cost = [&](const SplineTrajectory::ParameterView<Spline> &p,
                         SplineTrajectory::CoefficientGradientView<Spline> &g)
    {
        hull.update(p.polynomial);
        const int count = hull.controls().rows() / 3;
        double cost = 0;
        for (int row = 0; row < hull.controls().rows(); ++row)
        {
            const int seg = row / count;
            const double density = 0.5 * hull.controls().row(row).squaredNorm() / count;
            cost += p.durations[seg] * density;
            g.durations(seg) += density;
            cp_gradient.row(row) = p.durations[seg] / count * hull.controls().row(row);
        }
        hull.backwardAdd(cp_gradient, g);
        return cost;
    };
    struct Objective
    {
        decltype(hull_cost) &coefficient;
    } objective{hull_cost};
    SplineTrajectory::OptimizerOptions options;
    options.duration_weight = 0.5;
    options.mask.start.v = true;
    options.mask.end.a = Spline::kCoefficientCount >= 6;
    options.mask.start.j = Spline::kCoefficientCount >= 8;
    require(bool(optimizer.prepare(problem, options, objective)), "prepare");
    auto x = optimizer.initialGuess();
    const auto result = SplineTrajectory::checkGradients(optimizer, x, objective);
    std::cout << Spline::kCoefficientCount << " coefficients: gradient error " << result.relative_error << '\n';
    require(result && result.relative_error < 2e-6, "control/time/boundary adjoint gradient");
    Eigen::VectorXd g(x.size());
    const auto good = optimizer.evaluate(x, g, objective);
    require(bool(good), "valid initial candidate");
    auto bad = x;
    bad(0) = std::numeric_limits<double>::infinity();
    const auto rejected = optimizer.evaluate(bad, g, objective);
    require(!rejected && !std::isfinite(rejected.cost) && g.isZero(), "nonfinite candidate rejected");
    const auto retry = optimizer.evaluate(x, g, objective);
    require(retry && std::abs(retry.cost - good.cost) < 1e-9, "recovery after rejection");
    require(bool(optimizer.update(x)), "accepted point");
    auto polynomial = optimizer.copyPolynomial();
    require((polynomial.evaluate(polynomial.startTime()) - problem.waypoints.row(0).transpose()).norm() < 1e-9,
            "start endpoint");
}

/** @brief 可视化采样拒绝非法时长，超长时间轴抽稀后仍精确命中末断点。 */
void checkTrajectorySampling()
{
    using gcopter::detail::TrajectorySampling;
    for (const double duration : {-1.0, 0.0, std::numeric_limits<double>::infinity(),
                                  std::numeric_limits<double>::quiet_NaN()})
    {
        require(TrajectorySampling(duration).intervals == 0, "invalid or empty time range");
    }
    const TrajectorySampling normal(0.025);
    require(normal.intervals == 3 && normal.time(1, 0, 0.025) == 0.01 &&
            normal.time(3, 0, 0.025) == 0.025, "retain partial final interval");
    const double start = -std::numeric_limits<double>::max();
    const double end = 1.0;
    const TrajectorySampling huge(end - start);
    require(huge.intervals > 0 && 2 * huge.intervals <= 100000, "bounded marker");
    double previous = start;
    for (std::size_t i = 1; i <= huge.intervals; ++i)
    {
        const double time = huge.time(i, start, end);
        require(std::isfinite(time) && time > previous && time <= end, "adaptive time range");
        previous = time;
    }
    require(previous == end, "exact final time");
}

int main()
{
    checkTrajectorySampling();
    check<SplineTrajectory::CubicSplineND<3>>();
    check<SplineTrajectory::QuinticSplineND<3>>();
    check<SplineTrajectory::SepticSplineND<3>>();
    std::cout << "PASS: library migration regression\n";
}
