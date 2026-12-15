#pragma once

#include <cstddef>
#include <limits>
#include <new>
#include <stdexcept>
#include <vector>

#include "SplineTrajectory/SplineConvexHull.hpp"
#include "SplineTrajectory/SplineOptimizer.hpp"
#include "TrajectoryOptComponents/SpatialCosts/VelocityBoundPenalty.hpp"
#include "TrajectoryOptComponents/SpatialCosts/PolytopePositionPenalty.hpp"
#include "TrajectoryOptComponents/SFCCommonTypes.hpp"

namespace traj_opt_adapters
{
/** @brief 同一源段的所有细分控制点使用同一归一化凸多面体。借用对象须覆盖求解生命周期。 */
struct SegmentPolytopePenalty
{
    const traj_opt_components::PolyhedraH *polys = nullptr;
    const Eigen::VectorXi *indices = nullptr;
    double smoothing = 0.01, weight = 0;
    double operator()(int, int segment, double, const Eigen::Vector3d &point,
                      Eigen::Vector3d &gradient, double &violation) const
    {
        return traj_opt_components::accumulatePolytopePositionPenalty(
            (*polys)[(*indices)(segment)], point, smoothing, weight, gradient, &violation);
    }
};

/**
 * @brief 细分 Bézier 的位置与速度软惩罚，复用固定拓扑工作区。
 * @note 参考 diff-planner-swarm BezierTrajectoryCost；不依赖其规划器业务类型。
 *       position(piece, segment, alpha, p, grad, violation) 返回控制点代价密度。
 *       凸位置集合和速度球有凸包充分性；有限权重软罚本身不是硬安全证书。
 *       非凸位置回调只有控制点惩罚语义，不能推广凸包充分性。
 */
template<class Spline, class PositionPenalty>
class BezierPenaltyCost
{
    using Hull = SplineTrajectory::ConvexHullWorkspace<3>;
    using Parameters = SplineTrajectory::ParameterView<Spline>;
    using Gradient = SplineTrajectory::CoefficientGradientView<Spline>;
    struct Channel
    {
        Hull hull;
        Hull::CoefficientMatrix partials;

        /** @brief 准备同一导数阶次的变换及反传缓冲。 */
        bool prepare(int segments, SplineTrajectory::HullOptions options)
        {
            hull.prepare(segments, Spline::kCoefficientCount, options);
            if (!hull.isPrepared())
            {
                return false;
            }
            partials.resize(hull.controls().rows(), 3);
            return true;
        }

        /** @brief 在更新工作区之前核对实际多项式拓扑与反传行数。 */
        bool matches(const Parameters &state, SplineTrajectory::HullOptions options) const
        {
            return hull.isPrepared() && hull.matches(state.polynomial, options) &&
                   partials.rows() == hull.controls().rows();
        }
    };

    Channel position_channel_, velocity_channel_;
    std::vector<int> active_pieces_;
    double speed_ = 0, speed_weight_ = 0, smoothing_ = 0.01;

    /**
     * @brief 按通道预扣数值缓冲、子段记录与变换核所需字节，共用激活列表只计一次。
     * @param segments 源段数。
     * @param depth 二分深度。
     * @param velocity 是否启用速度惩罚。
     * @param budget 总字节预算。
     * @return 拓扑可表示且各项均未超限时为真。
     */
    static bool fitsBudget(int segments, int depth, bool velocity, std::size_t budget)
    {
        const auto take = [&](std::size_t count, std::size_t bytes)
        {
            if (count > budget / bytes)
            {
                return false;
            }
            budget -= count * bytes;
            return true;
        };
        for (int order = 0; order <= (velocity ? 1 : 0); ++order)
        {
            if (!Hull::validateTopology(segments, Spline::kCoefficientCount, {order, depth}))
            {
                return false;
            }
            // 上游已限制深度并验证 segments * leaves * width 可用 int 表示。
            const std::size_t leaves = std::size_t{1} << depth;
            const std::size_t pieces = leaves * segments;
            const std::size_t width = Spline::kCoefficientCount - order;
            if (!take(pieces, sizeof(Hull::PieceInfo)) || !take(pieces * width, 6 * sizeof(double)) ||
                (order == 0 && !take(pieces, sizeof(int))) ||
                !take(segments, sizeof(double)) || !take(segments * width, 4 * sizeof(double)) ||
                !take(leaves + width, sizeof(double)) || !take(leaves * width, 2 * width * sizeof(double)) ||
                !take(width * width, 2 * sizeof(double) + sizeof(long double)))
            {
                return false;
            }
        }
        return true;
    }

    /** @brief 释放上一次准备或中途失败的工作区，保留调用方配置的位置惩罚。 */
    void clearWorkspace()
    {
        position_channel_ = {};
        velocity_channel_ = {};
        std::vector<int>().swap(active_pieces_);
        max_position_violation = 0;
        max_speed_violation = 0;
        speed_weight_ = 0;
    }

    /** @brief 只反传非零子段，密度对时长的显式偏导始终累加。 */
    template<bool Velocity>
    double accumulate(Channel &channel, const Parameters &state, Gradient &gradient)
    {
        auto &hull = channel.hull;
        auto &partials = channel.partials;
        hull.update(state.polynomial);
        const int controls = hull.controlsPerPiece();
        const double count = double(controls) * hull.piecesPerSegment();
        active_pieces_.clear();
        int previous = -1;
        bool fragmented = false;
        double cost = 0.0;
        for (int piece = 0; piece < hull.numPieces(); ++piece)
        {
            const auto &info = hull.pieceInfo(piece);
            const int segment = info.source_segment;
            const double scale = state.durations[segment] / count;
            bool active = false;
            for (int control = 0; control < controls; ++control)
            {
                const int row = piece * controls + control;
                const Eigen::Vector3d point = hull.controls().row(row).transpose();
                Eigen::Vector3d partial = Eigen::Vector3d::Zero();
                double density;
                if constexpr (Velocity)
                {
                    max_speed_violation = std::max(max_speed_violation, point.norm() - speed_);
                    density = traj_opt_components::accumulateVelocityBoundPenalty(
                        point, speed_, smoothing_, speed_weight_, partial);
                }
                else
                {
                    const double alpha = info.source_fraction_begin +
                        (info.source_fraction_end - info.source_fraction_begin) * control / (controls - 1.0);
                    double violation = 0.0;
                    density = position(piece, segment, alpha, point, partial, violation);
                    max_position_violation = std::max(max_position_violation, violation);
                }
                cost += scale * density;
                gradient.durations(segment) += density / count;
                partials.row(row) = (scale * partial).transpose();
                active = active || (partials.row(row).array() != 0.0).any();
            }
            if (active)
            {
                // 同一源段若分两次累加，会改变大数相消与已有偏导的加法顺序。
                if (piece != previous + 1 && previous >= piece - info.subdivision_index)
                {
                    fragmented = true;
                }
                previous = piece;
                active_pieces_.push_back(piece);
            }
        }
        if (fragmented)
        {
            // 回退时按连续空隙清零，保证稠密内核只读到本次偏导。
            int begin = 0;
            for (int piece : active_pieces_)
            {
                if (piece > begin)
                {
                    partials.middleRows(begin * controls, (piece - begin) * controls).setZero();
                }
                begin = piece + 1;
            }
            partials.bottomRows((hull.numPieces() - begin) * controls).setZero();
        }
        if (fragmented || active_pieces_.size() == static_cast<std::size_t>(hull.numPieces()))
        {
            hull.backwardAdd(partials, gradient);
        }
        else if (!active_pieces_.empty())
        {
            hull.backwardActiveAdd(partials, active_pieces_, gradient);
        }
        return cost;
    }

public:
    // 复制 vector 只保证保留 size，可能丢失预留容量。工作区只允许转移所有权。
    BezierPenaltyCost() = default;
    BezierPenaltyCost(const BezierPenaltyCost &) = delete;
    BezierPenaltyCost &operator=(const BezierPenaltyCost &) = delete;
    BezierPenaltyCost(BezierPenaltyCost &&) = default;
    BezierPenaltyCost &operator=(BezierPenaltyCost &&) = default;

    PositionPenalty position;
    double max_position_violation = 0, max_speed_violation = 0;

    /**
     * @brief 为固定拓扑预分配控制点、偏导和激活列表。
     * @param segments 源段数。
     * @param depth 每段二分深度。
     * @param speed 速度上限。
     * @param speed_weight 速度权重，非正时跳过速度项。
     * @param smoothing 平滑宽度。
     * @param budget_bytes 数值工作区字节预算，默认 64 MiB。
     * @return 准备成功后方可对相同拓扑求值，失败会撤销旧工作区。
     */
    [[nodiscard]] bool prepare(int segments, int depth, double speed, double speed_weight, double smoothing,
                               std::size_t budget_bytes = 64 * 1024 * 1024)
    {
        clearWorkspace();
        if (!fitsBudget(segments, depth, speed_weight > 0, budget_bytes))
        {
            return false;
        }
        try
        {
            // 速度从幂基导数直接变换，避免大世界坐标的位置控制点相减。
            if (!position_channel_.prepare(segments, {SplineTrajectory::Deriv::Pos, depth}) ||
                (speed_weight > 0 && !velocity_channel_.prepare(segments, {SplineTrajectory::Deriv::Vel, depth})))
            {
                clearWorkspace();
                return false;
            }
            active_pieces_.reserve(position_channel_.hull.numPieces());
        }
        catch (const std::bad_alloc &)
        {
            clearWorkspace();
            return false;
        }
        catch (const std::length_error &)
        {
            clearWorkspace();
            return false;
        }
        speed_ = speed;
        speed_weight_ = speed_weight;
        smoothing_ = smoothing;
        return true;
    }

    /**
     * @brief 在写入任何偏导之前验证所有启用通道，包含关闭断言的构建。
     * @param state 借用的物理参数及分段多项式。
     * @param[in,out] gradient 调用方提供的系数与独立时长偏导。
     * @return 成功时返回总惩罚，拓扑错误时返回正无穷及失败状态并保持梯度不变。
     */
    SplineTrajectory::EvaluationResult operator()(const Parameters &state, Gradient &gradient)
    {
        constexpr double failure = std::numeric_limits<double>::infinity();
        const auto &hull = position_channel_.hull;
        if (!hull.isPrepared() || (speed_weight_ > 0 && !velocity_channel_.hull.isPrepared()))
        {
            return {failure, {SplineTrajectory::ErrorCode::NotPrepared, "Bezier penalty not prepared"}};
        }
        const int depth = hull.subdivisionDepth();
        const int segments = hull.numSourceSegments();
        const int rows = segments * Spline::kCoefficientCount;
        if (!position_channel_.matches(state, {SplineTrajectory::Deriv::Pos, depth}) ||
            (speed_weight_ > 0 && !velocity_channel_.matches(state, {SplineTrajectory::Deriv::Vel, depth})) ||
            state.durations.size() != static_cast<std::size_t>(segments) ||
            state.polynomial.coefficients().rows() != rows ||
            gradient.coefficients.rows() != rows || gradient.durations.size() != segments)
        {
            return {failure, {SplineTrajectory::ErrorCode::DimensionMismatch, "Bezier penalty topology mismatch"}};
        }

        max_position_violation = 0.0;
        max_speed_violation = 0.0;
        double cost = accumulate<false>(position_channel_, state, gradient);
        if (speed_weight_ > 0)
        {
            cost += accumulate<true>(velocity_channel_, state, gradient);
        }
        return {cost, SplineTrajectory::Status::success()};
    }
};
} // namespace traj_opt_adapters
