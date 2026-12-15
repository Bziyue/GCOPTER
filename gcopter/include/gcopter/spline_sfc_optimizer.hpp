#ifndef SPLINE_SFC_OPTIMIZER_HPP
#define SPLINE_SFC_OPTIMIZER_HPP

#include "SplineTrajectory/SplineOptimizer.hpp"
#include "SplineTrajectory/SplineTrajectory.hpp"
#include "TrajectoryOptAdapters/GcopterPenaltyIntegralCostAdapter.hpp"
#include "TrajectoryOptAdapters/BezierPenaltyCost.hpp"
#include "TrajectoryOptComponents/SFCCommonTypes.hpp"
#include "TrajectoryOptComponents/PolytopeSpatialMap.hpp"
#include "gcopter/flatness.hpp"
#include "gcopter/geo_utils.hpp"
#include "gcopter/lbfgs.hpp"

#include <Eigen/Eigen>

#include <cmath>
#include <cstdlib>
#include <cfloat>
#include <vector>

namespace gcopter
{
    using traj_opt_components::PolyhedraH;
    using traj_opt_components::PolyhedraV;
    using traj_opt_components::PolyhedronH;
    using traj_opt_components::PolyhedronV;
    using PenaltyIntegralCost = traj_opt_adapters::GcopterPenaltyIntegralCostAdapter;

    class SplineSFCOptimizer
    {
    public:
        using SplineType = SplineTrajectory::QuinticSplineND<3>;
        using Polynomial = typename SplineType::Polynomial;
        struct Parameterization
        {
            SplineTrajectory::QuadInvTimeMap time;
            traj_opt_components::PolytopeSpatialMap space;
            SplineTrajectory::NoAuxiliaryMap auxiliary;
        };
        using OptimizerType = SplineTrajectory::SplineOptimizer<SplineType, Parameterization>;

    private:
        OptimizerType optimizer_;
        traj_opt_components::PolytopeSpatialMap spatial_map_;
        PenaltyIntegralCost integral_cost_;
        using BezierCost = traj_opt_adapters::BezierPenaltyCost<SplineType, traj_opt_adapters::SegmentPolytopePenalty>;
        BezierCost bezier_cost_;
        flatness::FlatnessMap flatmap_;

        Eigen::Matrix3d headPVA_;
        Eigen::Matrix3d tailPVA_;

        PolyhedraV vPolytopes_;
        PolyhedraH hPolytopes_;
        Eigen::Matrix3Xd shortPath_;

        Eigen::VectorXi pieceIdx_;
        Eigen::VectorXi vPolyIdx_;
        Eigen::VectorXi hPolyIdx_;

        int polyN_ = 0;
        int pieceN_ = 0;

        double smoothEps_ = 0.0;
        int integralRes_ = 0;
        Eigen::VectorXd magnitudeBd_;
        Eigen::VectorXd penaltyWt_;
        Eigen::VectorXd physicalPm_;
        double allocSpeed_ = 0.0;

        lbfgs::lbfgs_parameter_t lbfgs_params_{};

    private:
        static inline double costDistance(void *ptr,
                                          const Eigen::VectorXd &xi,
                                          Eigen::VectorXd &gradXi)
        {
            void **dataPtrs = (void **)ptr;
            const double &dEps = *((const double *)(dataPtrs[0]));
            const Eigen::Vector3d &ini = *((const Eigen::Vector3d *)(dataPtrs[1]));
            const Eigen::Vector3d &fin = *((const Eigen::Vector3d *)(dataPtrs[2]));
            const PolyhedraV &vPolys = *((PolyhedraV *)(dataPtrs[3]));

            double cost = 0.0;
            const int overlaps = vPolys.size() / 2;

            Eigen::Matrix3Xd gradP = Eigen::Matrix3Xd::Zero(3, overlaps);
            Eigen::Vector3d a, b, d;
            Eigen::VectorXd r;
            double smoothedDistance;
            for (int i = 0, j = 0, k = 0; i <= overlaps; i++, j += k)
            {
                a = i == 0 ? ini : b;
                if (i < overlaps)
                {
                    k = vPolys[2 * i + 1].cols();
                    Eigen::Map<const Eigen::VectorXd> q(xi.data() + j, k);
                    r = q.normalized().head(k - 1);
                    b = vPolys[2 * i + 1].rightCols(k - 1) * r.cwiseProduct(r) +
                        vPolys[2 * i + 1].col(0);
                }
                else
                {
                    b = fin;
                }

                d = b - a;
                smoothedDistance = std::sqrt(d.squaredNorm() + dEps);
                cost += smoothedDistance;

                if (i < overlaps)
                {
                    gradP.col(i) += d / smoothedDistance;
                }
                if (i > 0)
                {
                    gradP.col(i - 1) -= d / smoothedDistance;
                }
            }

            Eigen::VectorXd unitQ;
            double sqrNormQ, invNormQ, sqrNormViolation, c, dc;
            for (int i = 0, j = 0, k; i < overlaps; i++, j += k)
            {
                k = vPolys[2 * i + 1].cols();
                Eigen::Map<const Eigen::VectorXd> q(xi.data() + j, k);
                Eigen::Map<Eigen::VectorXd> gradQ(gradXi.data() + j, k);
                sqrNormQ = q.squaredNorm();
                invNormQ = 1.0 / std::sqrt(sqrNormQ);
                unitQ = q * invNormQ;
                gradQ.head(k - 1) = (vPolys[2 * i + 1].rightCols(k - 1).transpose() * gradP.col(i)).array() *
                                    unitQ.head(k - 1).array() * 2.0;
                gradQ(k - 1) = 0.0;
                gradQ = (gradQ - unitQ * unitQ.dot(gradQ)).eval() * invNormQ;

                sqrNormViolation = sqrNormQ - 1.0;
                if (sqrNormViolation > 0.0)
                {
                    c = sqrNormViolation * sqrNormViolation;
                    dc = 3.0 * c;
                    c *= sqrNormViolation;
                    cost += c;
                    gradQ += dc * 2.0 * q;
                }
            }

            return cost;
        }

        static inline void getShortestPath(const Eigen::Vector3d &ini,
                                           const Eigen::Vector3d &fin,
                                           const PolyhedraV &vPolys,
                                           const double &smoothD,
                                           Eigen::Matrix3Xd &path)
        {
            const int overlaps = vPolys.size() / 2;
            Eigen::VectorXi vSizes(overlaps);
            for (int i = 0; i < overlaps; i++)
            {
                vSizes(i) = vPolys[2 * i + 1].cols();
            }
            Eigen::VectorXd xi(vSizes.sum());
            for (int i = 0, j = 0; i < overlaps; i++)
            {
                xi.segment(j, vSizes(i)).setConstant(std::sqrt(1.0 / vSizes(i)));
                j += vSizes(i);
            }

            double minDistance;
            void *dataPtrs[4];
            dataPtrs[0] = (void *)(&smoothD);
            dataPtrs[1] = (void *)(&ini);
            dataPtrs[2] = (void *)(&fin);
            dataPtrs[3] = (void *)(&vPolys);
            lbfgs::lbfgs_parameter_t shortest_path_params;
            shortest_path_params.past = 3;
            shortest_path_params.delta = 1.0e-3;
            shortest_path_params.g_epsilon = 1.0e-5;

            lbfgs::lbfgs_optimize(xi,
                                  minDistance,
                                  &SplineSFCOptimizer::costDistance,
                                  nullptr,
                                  nullptr,
                                  dataPtrs,
                                  shortest_path_params);

            path.resize(3, overlaps + 2);
            path.leftCols<1>() = ini;
            path.rightCols<1>() = fin;
            Eigen::VectorXd r;
            for (int i = 0, j = 0, k; i < overlaps; i++, j += k)
            {
                k = vPolys[2 * i + 1].cols();
                Eigen::Map<const Eigen::VectorXd> q(xi.data() + j, k);
                r = q.normalized().head(k - 1);
                path.col(i + 1) = vPolys[2 * i + 1].rightCols(k - 1) * r.cwiseProduct(r) +
                                  vPolys[2 * i + 1].col(0);
            }

            return;
        }

        static inline bool processCorridor(const PolyhedraH &hPs,
                                           PolyhedraV &vPs)
        {
            const int sizeCorridor = hPs.size() - 1;

            vPs.clear();
            vPs.reserve(2 * sizeCorridor + 1);

            int nv;
            PolyhedronH curIH;
            PolyhedronV curIV, curIOB;
            for (int i = 0; i < sizeCorridor; i++)
            {
                if (!geo_utils::enumerateVs(hPs[i], curIV))
                {
                    return false;
                }
                nv = curIV.cols();
                curIOB.resize(3, nv);
                curIOB.col(0) = curIV.col(0);
                curIOB.rightCols(nv - 1) = curIV.rightCols(nv - 1).colwise() - curIV.col(0);
                vPs.push_back(curIOB);

                curIH.resize(hPs[i].rows() + hPs[i + 1].rows(), 4);
                curIH.topRows(hPs[i].rows()) = hPs[i];
                curIH.bottomRows(hPs[i + 1].rows()) = hPs[i + 1];
                if (!geo_utils::enumerateVs(curIH, curIV))
                {
                    return false;
                }
                nv = curIV.cols();
                curIOB.resize(3, nv);
                curIOB.col(0) = curIV.col(0);
                curIOB.rightCols(nv - 1) = curIV.rightCols(nv - 1).colwise() - curIV.col(0);
                vPs.push_back(curIOB);
            }

            if (!geo_utils::enumerateVs(hPs.back(), curIV))
            {
                return false;
            }
            nv = curIV.cols();
            curIOB.resize(3, nv);
            curIOB.col(0) = curIV.col(0);
            curIOB.rightCols(nv - 1) = curIV.rightCols(nv - 1).colwise() - curIV.col(0);
            vPs.push_back(curIOB);

            return true;
        }

        static inline void setInitial(const Eigen::Matrix3Xd &path,
                                      const double &speed,
                                      const Eigen::VectorXi &intervalNs,
                                      Eigen::Matrix3Xd &innerPoints,
                                      Eigen::VectorXd &timeAlloc)
        {
            const int sizeM = intervalNs.size();
            const int sizeN = intervalNs.sum();
            innerPoints.resize(3, sizeN - 1);
            timeAlloc.resize(sizeN);

            Eigen::Vector3d a, b, c;
            for (int i = 0, j = 0, k = 0, l; i < sizeM; i++)
            {
                l = intervalNs(i);
                a = path.col(i);
                b = path.col(i + 1);
                c = (b - a) / l;
                timeAlloc.segment(j, l).setConstant(c.norm() / speed);
                j += l;
                for (int m = 0; m < l; m++)
                {
                    if (i > 0 || m > 0)
                    {
                        innerPoints.col(k++) = a + c * m;
                    }
                }
            }
        }

        /** @brief 直接按优化器公布的航点切片累加单位球外惩罚。 */
        struct DomainCost
        {
            double operator()(const SplineTrajectory::DecisionView &state,
                              Eigen::Ref<Eigen::VectorXd> gradient) const
            {
                double cost = 0.0;
                for (const auto &point : state.layout.waypoints)
                {
                    const auto q = state.variables.segment(point.offset, point.dof);
                    const double excess = q.squaredNorm() - 1.0;
                    if (excess > 0.0)
                    {
                        const double square = excess * excess;
                        cost += square * excess;
                        gradient.segment(point.offset, point.dof) += 6.0 * square * q;
                    }
                }
                return cost;
            }
        };

        struct Objective
        {
            PenaltyIntegralCost &integral;
            BezierCost &coefficient;
            DomainCost decision;
        };

        static double costFunctional(void *ptr, const Eigen::VectorXd &x, Eigen::VectorXd &g)
        {
            auto &self = *static_cast<SplineSFCOptimizer *>(ptr);
            Objective objective{self.integral_cost_, self.bezier_cost_, {}};
            return self.optimizer_.evaluate(x, g, objective).cost;
        }

    public:
        bool setup(const double &timeWeight,
                   const Eigen::Matrix3d &initialPVA,
                   const Eigen::Matrix3d &terminalPVA,
                   const PolyhedraH &safeCorridor,
                   const double &lengthPerPiece,
                   const double &smoothingFactor,
                   const int &integralResolution,
                   const Eigen::VectorXd &magnitudeBounds,
                   const Eigen::VectorXd &penaltyWeights,
                   const Eigen::VectorXd &physicalParams,
                   int bezierSubdivisionDepth = 2)
        {
            headPVA_ = initialPVA;
            tailPVA_ = terminalPVA;

            hPolytopes_ = safeCorridor;
            for (size_t i = 0; i < hPolytopes_.size(); i++)
            {
                const Eigen::ArrayXd norms =
                    hPolytopes_[i].leftCols<3>().rowwise().norm();
                hPolytopes_[i].array().colwise() /= norms;
            }
            if (!processCorridor(hPolytopes_, vPolytopes_))
            {
                return false;
            }

            polyN_ = hPolytopes_.size();
            smoothEps_ = smoothingFactor;
            integralRes_ = integralResolution;
            magnitudeBd_ = magnitudeBounds;
            penaltyWt_ = penaltyWeights;
            physicalPm_ = physicalParams;
            allocSpeed_ = magnitudeBd_(0) * 3.0;

            getShortestPath(headPVA_.col(0), tailPVA_.col(0),
                            vPolytopes_, smoothEps_, shortPath_);
            const Eigen::Matrix3Xd deltas = shortPath_.rightCols(polyN_) - shortPath_.leftCols(polyN_);
            pieceIdx_ = (deltas.colwise().norm() / lengthPerPiece).cast<int>().transpose();
            pieceIdx_.array() += 1;
            pieceN_ = pieceIdx_.sum();

            vPolyIdx_.resize(pieceN_ - 1);
            hPolyIdx_.resize(pieceN_);
            for (int i = 0, j = 0, k; i < polyN_; i++)
            {
                k = pieceIdx_(i);
                for (int l = 0; l < k; l++, j++)
                {
                    if (l < k - 1)
                    {
                        vPolyIdx_(j) = 2 * i;
                    }
                    else if (i < polyN_ - 1)
                    {
                        vPolyIdx_(j) = 2 * i + 1;
                    }
                    hPolyIdx_(j) = i;
                }
            }

            spatial_map_.reset(&vPolytopes_, &vPolyIdx_, pieceN_);
            optimizer_ = OptimizerType(Parameterization{{}, spatial_map_, {}});
            SplineTrajectory::OptimizerOptions config;
            config.energy_weight = 1.0;
            config.integration_steps = integralRes_;
            config.duration_weight = timeWeight;
            SplineTrajectory::SplineInput<3> problem;
            problem.waypoints.resize(pieceN_ + 1, 3);
            problem.waypoints.row(0) = headPVA_.col(0).transpose();
            problem.waypoints.row(pieceN_) = tailPVA_.col(0).transpose();

            Eigen::Matrix3Xd innerPoints;
            Eigen::VectorXd timeAlloc;
            setInitial(shortPath_, allocSpeed_, pieceIdx_, innerPoints, timeAlloc);
            problem.waypoints.middleRows(1, pieceN_ - 1) = innerPoints.transpose();
            problem.durations.assign(timeAlloc.data(), timeAlloc.data() + timeAlloc.size());
            problem.boundary.start.v = headPVA_.col(1);
            problem.boundary.start.a = headPVA_.col(2);
            problem.boundary.end.v = tailPVA_.col(1);
            problem.boundary.end.a = tailPVA_.col(2);

            flatmap_.reset(physicalPm_(0), physicalPm_(1), physicalPm_(2),
                           physicalPm_(3), physicalPm_(4), physicalPm_(5));
            integral_cost_.reset(&hPolytopes_, &hPolyIdx_, smoothEps_, magnitudeBd_, penaltyWt_, &flatmap_);
            // 位置与速度转到控制点阶段；平坦性约束仍由积分阶段计算。
            integral_cost_.penalty_weights.head<2>().setZero();
            bezier_cost_.position = {&hPolytopes_, &hPolyIdx_, smoothEps_, penaltyWt_(0)};
            if (!bezier_cost_.prepare(pieceN_, bezierSubdivisionDepth, magnitudeBd_(0), penaltyWt_(1), smoothEps_))
            {
                return false;
            }
            Objective objective{integral_cost_, bezier_cost_, {}};
            return bool(optimizer_.prepare(problem, config, objective));
        }

        /** @brief Optimize a prepared problem; failure clears the output polynomial. */
        double optimize(Polynomial &polynomial, const double &relCostTol)
        {
            Eigen::VectorXd x = optimizer_.initialGuess();
            lbfgs_params_.mem_size = 256;
            lbfgs_params_.past = 3;
            lbfgs_params_.min_step = 1e-32;
            lbfgs_params_.g_epsilon = 0;
            lbfgs_params_.delta = relCostTol;
            Objective objective{integral_cost_, bezier_cost_, {}};
            const char *check = std::getenv("GCOPTER_GRAD_CHECK");
            if (check && std::string(check) == "1")
            {
                // 检查器按绝对范数判定，先用基点梯度换算相对容差，避免大罚权放大单位尺度。
                Eigen::VectorXd gradient(x.size());
                if (!optimizer_.evaluate(x, gradient, objective))
                {
                    polynomial = Polynomial{};
                    return INFINITY;
                }
                const double tolerance = std::max(1e-4, 1e-6 * gradient.stableNorm());
                const auto result = SplineTrajectory::checkGradients(optimizer_, x, objective, 1e-6, tolerance);
                std::cerr << "[GradCheck] relative error: " << result.relative_error
                          << ", absolute error: " << result.error_norm << std::endl;
                if (!result)
                {
                    polynomial = Polynomial{};
                    return INFINITY;
                }
            }
            double cost = 0;
            const int status = lbfgs::lbfgs_optimize(x, cost, costFunctional, nullptr, nullptr, this, lbfgs_params_);
            if (status < 0)
            {
                polynomial = Polynomial{};
                std::cerr << "Optimization Failed: " << lbfgs::lbfgs_strerror(status) << std::endl;
                return INFINITY;
            }
            // 线搜索最后一次试探可能被拒绝，发布前按接受点同步。
            if (!optimizer_.update(x))
            {
                polynomial = Polynomial{};
                return INFINITY;
            }
            polynomial = optimizer_.copyPolynomial();
            return cost;
        }
    };
}
#endif
