#include "gcopter/spline_sfc_optimizer.hpp"
#include <stdexcept>

/** @brief 检查原生 SFC 优化与非零端点导数在样条快照和采样器中的一致性。 */
int main()
{
    gcopter::SplineSFCOptimizer optimizer;
    gcopter::PolyhedronH box(6, 4);
    box << 1,0,0,-5, -1,0,0,-5, 0,1,0,-3, 0,-1,0,-3, 0,0,1,-4, 0,0,-1,0;
    Eigen::Matrix3d head = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d tail = head;
    head.col(0) << -2,0,2;
    tail.col(0) << 2,0,2;
    Eigen::VectorXd bounds(5), weights(5), physical(6);
    bounds << 4,2.1,1.05,2,12;
    weights << 1e5,1e4,1e4,1e4,1e5;
    physical << 1,9.81,0.7,0.7,0.01,0.001;
    for (double speed : {0.0, 0.5})
    {
        head.col(1) << speed,0,0;
        tail.col(1) << speed,0,0;
        head.col(2) << 0,speed,0;
        tail.col(2) << 0,-speed,0;
        if (!optimizer.setup(20, head, tail, {box}, 2, 0.01, 16, bounds, weights, physical))
        {
            throw std::runtime_error("native setup");
        }
        gcopter::SplineSFCOptimizer::Polynomial polynomial;
        const double cost = optimizer.optimize(polynomial, 1e-6);
        if (!std::isfinite(cost) || !polynomial.isValid())
        {
            throw std::runtime_error("native optimize");
        }
        auto sampler = polynomial.makeSampler<2>();
        for (int i = 0; i <= 1000; ++i)
        {
            const double t = polynomial.startTime() + polynomial.duration() * i / 1000.0;
            const auto point = sampler.evaluate(t);
            if ((box.leftCols<3>() * point + box.col(3)).maxCoeff() > 1e-4)
            {
                throw std::runtime_error("box violation");
            }
        }
        for (bool start : {true, false})
        {
            const auto &expected = start ? head : tail;
            const auto values = sampler.evaluateDerivatives(start ? polynomial.startTime() : polynomial.endTime());
            for (int order = 0; order <= 2; ++order)
            {
                if ((values[order] - expected.col(order)).norm() > 1e-7)
                {
                    throw std::runtime_error("boundary derivative");
                }
            }
        }
        std::cout << "PASS: native optimizer, cost=" << cost << ", duration=" << polynomial.duration() << '\n';
    }
}
