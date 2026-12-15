#pragma once

#include "Solve.hpp"
#include "Verification.hpp"

namespace SmoothUnion::detail::spline {

/** @brief 同一拓扑独占的 Bézier 位置工作区及加法式反传缓冲。 */
struct Pullback {
    using Hull = SplineTrajectory::ConvexHullWorkspace<3>;
    Hull hull;
    Hull::CoefficientMatrix partials;
    Hull::CoefficientMatrix coefficients;
    Eigen::VectorXd durations;
    std::vector<int> active;
    SplineTrajectory::SplineGradients<3> gradient;

    SplineTrajectory::HullOptions topology{};
    bool has_partials = false;

    /**
     * @brief 按共享核、源段、叶片分别扣减工作区预算，先除后乘防止字节数回绕。
     * @param[in] segments 原段数，须先通过上游索引容量检查。
     * @param[in] count 每片位置控制点数。
     * @param[in] leaves 每段的二分叶数。
     * @return 无返回值，超过 64 MiB 时在申请上游核之前中断。
     */
    static void checkStorage(std::size_t segments, std::size_t count, std::size_t leaves) {
        constexpr std::size_t limit_bytes = 64 * 1024 * 1024;
        if (segments == 0 || count == 0 || leaves == 0 || segments > limit_bytes / leaves / count) {
            throw Failure{Status::Capacity, "invalid pullback storage dimensions"};
        }
        std::size_t remaining_bytes = limit_bytes;
        const auto charge = [&](std::size_t rows, std::size_t stride_bytes) {
            if (rows > remaining_bytes / stride_bytes) {
                throw Failure{Status::Capacity, "pullback control storage exceeds capacity"};
            }
            remaining_bytes -= rows * stride_bytes;
        };

        // 拓扑核只计一次。固定阶核另保存转置伴随矩阵，列数须在乘字节数前验证。

        charge(count, sizeof(double));
        charge(leaves, sizeof(double));
        charge(leaves * count, count * sizeof(double));
        if (count <= SplineTrajectory::detail::ConvexHullKernel::kMaxFixedControls) {
            charge(leaves * count, count * sizeof(double));
        }

        // 上游已验证段数 × 叶数 × 点数可由 int 表示。逐段计入秒数、缩放、幂基和两级偏导。

        charge(segments, 3 * sizeof(double));
        charge(segments * count, sizeof(double) + 2 * sizeof(Vec3));
        charge(segments + 1, sizeof(Vec3));

        // 每片各有一份控制点和一份偏导，另存物理区间与最坏情况下的激活编号。

        const auto pieces = segments * leaves;
        charge(pieces * count, 2 * sizeof(Vec3));
        charge(pieces, sizeof(Hull::PieceInfo) + sizeof(int));
    }

    /**
     * @brief 按实际段数核对行数和存储，再准备固定深度位置核，调用方独占当前实例。
     * @param[in] poly 已通过残差复核的世界系样条多项式（米、秒制）。
     * @param[in] depth 每个原段的二分深度。
     * @param[in,out] deadline 总时限，包含上游不可中断的核构造。
     * @return 无返回值，索引、工作区或时限超限时中断。
     */
    void prepare(const auto& poly, int depth, Deadline& deadline) {
        has_partials = false;
        topology = {SplineTrajectory::Deriv::Pos, depth};
        if (!Hull::validateTopology(poly.numSegments(), poly.coefficientCount(), topology)) {
            throw Failure{Status::Capacity, "invalid pullback topology"};
        }
        checkStorage(poly.numSegments(), poly.coefficientCount(), std::size_t{1} << depth);

        // 核构造可能触发分配和缓存同步，返回后先查时限再分配反传缓冲。

        deadline.check();
        hull.prepare(poly, topology);
        deadline.check();
        if (!hull.isPrepared()) {
            throw Failure{Status::Capacity, "pullback workspace unavailable"};
        }
        partials.resize(hull.numPieces() * hull.controlsPerPiece(), 3);
        coefficients.resize(poly.coefficients().rows(), 3);
        durations.resize(poly.numSegments());
        active.clear();
        active.reserve(hull.numPieces());
        deadline.check();
    }

    /**
     * @brief 在调用仅带断言的上游操作前检查输入和全部固定三列缓冲。
     * @param[in] poly 借用的世界系位置多项式（米、秒制）。
     * @return 原段、叶片、幂基行数及拓扑均匹配时为真，无分配。
     */
    bool matches(const auto& poly) const {
        if (!hull.isPrepared() || !hull.matches(poly, topology)) {
            return false;
        }
        const auto rows = hull.numPieces() * hull.controlsPerPiece();
        return hull.controls().rows() == rows && partials.rows() == rows &&
               coefficients.rows() == poly.coefficients().rows() && durations.size() == poly.numSegments();
    }

    /**
     * @brief 计算全局半平方损失，常规方向为 max(0, Φ + γ) ∇Φ。
     * @details 非零余量的内部驻点和外部鞍点均用首个最小见证的单元梯度脱困。
     *          此时保留全局损失与权重，替代方向是确定性启发式方向，不是全局损失的解析梯度。
     * @param[in] context 只读世界场、要求深度（米）和协作时限。
     * @param[in] piece 已更新工作区中的位置片编号。
     * @param[in,out] hint 上次全局查询给出的最小恢复场编号。
     * @return 半平方损失（平方米），非有限控制点或场微分中断。
     */
    double penalize(const Context& context, int piece, int& hint) {
        constexpr double stationary_squared_norm = hull::eps;
        const auto controls = hull.pieceControls(piece);
        auto output = partials.middleRows(piece * hull.controlsPerPiece(), hull.controlsPerPiece());
        output.setZero();
        double loss = 0;
        for (int row = 0; row < controls.rows(); ++row) {
            context.deadline.obstacle();
            const Vec3 point = controls.row(row).transpose();
            auto jet = HullAccess::query(context.corridor, point, hint, context.deadline);
            const double excess_m = jet.value + context.margin_m;
            if (!std::isfinite(excess_m) || hint < 0) {
                throw Failure{Status::NumericalFailure, "invalid pullback control"};
            }
            if (excess_m <= 0) {
                continue;
            }

            // 全局查询已按并列取首产生见证，无需再次遍历空间树。

            if (jet.gradient.squaredNorm() <= stationary_squared_norm) {
                jet = HullAccess::repair(context.corridor, hint, point, context.deadline);
            }
            output.row(row) = excess_m * jet.gradient.transpose();
            loss += 0.5 * excess_m * excess_m;
        }
        if (!std::isfinite(loss) || !output.allFinite()) {
            throw Failure{Status::NumericalFailure, "non-finite control penalty"};
        }
        return loss;
    }

    /**
     * @brief 按叶片顺序收集未获证原段的激活编号与控制点偏导。
     * @param[in] context 世界系几何与共享时限。
     * @param[in] segment 有效的原段索引。
     * @param[in,out] hint 世界场的上次见证。
     * @return 本段半平方损失（平方米），非有限控制点或超时中断。
     */
    double penalizeSegment(const Context& context, int segment, int& hint) {
        const int begin = segment * hull.piecesPerSegment();
        double loss = 0;
        for (int piece = begin; piece < begin + hull.piecesPerSegment(); ++piece) {
            const double value = penalize(context, piece, hint);
            loss += value;
            if (value > 0) {
                active.push_back(piece);
            }
        }
        return loss;
    }

    /**
     * @brief 只查询未获证原段，按升序收集正损失片，下一次求值会覆盖控制点偏导。
     * @param[in] context 世界系几何与协作预算。
     * @param[in] spline 同一拓扑上的当前试探解。
     * @param[in] assessment 对应的失败段标记。
     * @return 未获证段的控制点半平方损失（平方米），拓扑或掩码错配、数值异常或超时中断。
     */
    double evaluate(const Context& context, const auto& spline, const Assessment& assessment) {
        has_partials = false;
        const auto& poly = spline.polynomial();
        if (!matches(poly) || assessment.failed.size() != static_cast<std::size_t>(poly.numSegments())) {
            throw Failure{Status::InvalidInput, "pullback topology or segment mask mismatch"};
        }
        context.deadline.check();
        hull.update(poly);
        context.deadline.check();

        // 仅激活片允许反传，其余行可保留旧值。

        active.clear();
        double loss = 0;
        int hint = -1;
        for (int segment = 0; segment < poly.numSegments(); ++segment) {
            context.deadline.obstacle();
            if (assessment.failed[segment]) {
                loss += penalizeSegment(context, segment, hint);
            }
        }
        if (!std::isfinite(loss)) {
            throw Failure{Status::NumericalFailure, "non-finite hull loss"};
        }
        has_partials = true;
        return loss;
    }

    /**
     * @brief 将激活控制点偏导沿秒幂基和样条解算器反传到物理变量。
     * @param[in,out] spline 与上次求值匹配的独占样条，借用其分解工作区。
     * @param[in,out] deadline 本次初始化共享时限。
     * @return 无返回值，输出保存在当前实例，未求值、拓扑不符、超时或非有限偏导中断。
     */
    void backward(auto& spline, Deadline& deadline) {
        if (!has_partials || !hull.isValid() || !matches(spline.polynomial())) {
            throw Failure{Status::InvalidInput, "pullback adjoint topology mismatch"};
        }
        int previous = -1;
        for (int piece : active) {
            deadline.obstacle();
            if (piece <= previous || piece >= hull.numPieces()) {
                throw Failure{Status::InvalidInput, "invalid active pullback piece"};
            }
            previous = piece;
        }

        // 上游反传为累加语义，先清零再分别检查两级偏导。

        coefficients.setZero();
        durations.setZero();
        deadline.check();
        hull.backwardActiveAdd(partials, active, coefficients, durations);
        deadline.check();
        if (!coefficients.allFinite() || !durations.allFinite()) {
            throw Failure{Status::NumericalFailure, "invalid hull adjoint"};
        }
        deadline.check();
        spline.backward(coefficients, durations, gradient);
        deadline.check();
        if (!gradient.waypoints.allFinite() || !gradient.durations.allFinite()) {
            throw Failure{Status::NumericalFailure, "invalid spline adjoint"};
        }
    }
};

/**
 * @brief 计算内点的位移尺度，固定保护折线的反向尖点。
 * @param[in] reference 与样条节点数相同的原保护折线。
 * @param[in] index 内部节点下标。
 * @return 较短邻弦的长度（米），折返点返回零。
 */
inline double moveScale(const Reference& reference, std::size_t index) {
    if (reference.pinned[index]) {
        return 0;
    }
    const auto& points = reference.points;
    return std::min((points[index] - points[index - 1]).norm(), (points[index + 1] - points[index]).norm());
}

/**
 * @brief 把位置和时长梯度转成局部相对变化，按最大分量归一化。
 * @param[in] reference 原始世界系保护弦（米）。
 * @param[in] times 正段时长（秒）。
 * @param[in,out] gradient 物理梯度，输出位置位移（米）和相对时长增量。
 * @param[in,out] deadline 总时限，超时中断。
 * @return 存在有限非零下降方向时为真。
 */
inline bool project(const Reference& reference, const std::vector<double>& times,
                    SplineTrajectory::SplineGradients<3>& gradient, Deadline& deadline) {
    constexpr double neighbor_gain = 0.7;
    double peak = 0;
    gradient.waypoints.topRows(1).setZero();
    gradient.waypoints.bottomRows(1).setZero();
    for (std::size_t index = 0; index < times.size(); ++index) {
        deadline.obstacle();
        gradient.durations[index] *= times[index];
        if (index > 0) {
            gradient.durations[index] += neighbor_gain * gradient.durations[index - 1];
            constexpr double spatial_gain = 0.25;
            const double length_m = spatial_gain * moveScale(reference, index);
            auto row = gradient.waypoints.row(index);
            peak = std::max(peak, length_m * row.norm());
            row *= length_m * length_m;
        }
    }

    // 正向一阶平滑后乘其转置，构成正定预条件，缓解相邻时长突变造成的过冲。

    for (std::size_t index = times.size(); index-- > 0;) {
        deadline.obstacle();
        if (index + 1 < times.size()) {
            gradient.durations[index] += neighbor_gain * gradient.durations[index + 1];
        }
        peak = std::max(peak, std::abs(gradient.durations[index]));
    }
    if (!(peak > 0) || !std::isfinite(peak)) {
        return false;
    }
    gradient.waypoints /= peak;
    gradient.durations /= peak;
    return gradient.waypoints.allFinite() && gradient.durations.allFinite();
}

/**
 * @brief 回溯试探一步，限制每段相对时长变化并复核插值，连续证书由调用方另查。
 * @tparam Order 三维样条次数（3、5 或 7）。
 * @param[in] context 世界走廊和毫秒预算。
 * @param[in] current 已接受的样条与秒制输入。
 * @param[in] direction 归一化后的世界系位移（米）和相对时长方向，固定点行必须为零。
 * @param[in] step 正且小于一的比例。
 * @param[out] trial 候选航点、时长和求解器，回溯时复用。
 * @return 候选可供认证时为真，局部数值退化时回溯，资源失败或超时中断。
 */
template <int Order>
bool propose(const Context& context, const SplineInitResult<Order>& current,
             const SplineTrajectory::SplineGradients<3>& direction, double step, SplineInitResult<Order>& trial) {
    trial.waypoints = current.waypoints;
    trial.durations = current.durations;
    for (std::size_t index = 0; index < trial.durations.size(); ++index) {
        context.deadline.obstacle();
        trial.durations[index] *= 1 - step * direction.durations[index];
        if (index == 0) {
            continue;
        }
        auto& point = trial.waypoints[index];
        point -= step * direction.waypoints.row(index).transpose();
        if (point == trial.waypoints[index - 1] || point == current.waypoints[index + 1]) {
            return false;
        }
        int hint = -1;
        if (!(HullAccess::query(context.corridor, point, hint, context.deadline).value < 0)) {
            return false;
        }
    }

    // 试探解不可表示时缩步，原有有效样条和证书均未改变。

    try {
        solve(trial, current.spline.boundary(), context.deadline);
    } catch (const Failure& failure) {
        if (failure.status == Status::NumericalFailure) {
            return false;
        }
        throw;
    }
    return true;
}

/**
 * @brief 按整轨硬覆盖、未获证原段数和控制点损失依次择优，回溯耗尽保留已接受的最优解。
 * @tparam Order 三维样条次数（3、5 或 7）。
 * @param[in] context 世界场、步长配置及总时限。
 * @param[in,out] current 当前解，接受后替换航点、时长与样条。
 * @param[in,out] assessment 仅在接受时替换认证结果。
 * @param[in,out] workspace 本次拉回独占的工作区，保存投影方向。
 * @param[in] loss 当前半平方损失（平方米）。
 * @return 接受一步时为真，回溯耗尽为假，资源或认证错误中断。
 */
template <int Order>
bool search(const Context& context, SplineInitResult<Order>& current, Assessment& assessment,
            Pullback& workspace, double loss) {
    constexpr int attempts = 8;
    SplineInitResult<Order> trial;
    for (int attempt = 0; attempt < attempts; ++attempt) {
        context.deadline.check();
        const double step = std::ldexp(context.options.pullback_step, -attempt);
        if (!propose(context, current, workspace.gradient, step, trial)) {
            continue;
        }
        auto proof = assess(context, trial.spline);
        // 硬覆盖优先级最高。前两项相同时才需要对候选额外计算控制点损失。

        const bool covered = assessment.proof.polytope_certified;
        const bool candidate_covered = proof.proof.polytope_certified;
        if (covered && !candidate_covered) {
            continue;
        }
        if (covered == candidate_covered && proof.failures > assessment.failures) {
            continue;
        }
        if (covered == candidate_covered && proof.failures == assessment.failures &&
            !(workspace.evaluate(context, trial.spline, proof) < loss)) {
            continue;
        }

        // 连续认证决定是否可行，控制点代价只决定方向与步长。

        std::swap(current.spline, trial.spline);
        current.durations.swap(trial.durations);
        current.waypoints.swap(trial.waypoints);
        assessment = std::move(proof);
        ++current.pullback_steps;
        return true;
    }
    return false;
}

/**
 * @brief 固定拓扑与首尾边界，在整次初始化的剩余步数内修复未获证段。
 * @tparam Order 三维样条次数（3、5 或 7）。
 * @param[in] context 世界几何与协作时限。
 * @param[in] reference 未移动的保护弦（米）。
 * @param[in,out] current 已求解样条和输入，物理时间以秒计。
 * @param[in,out] assessment 当前样条的认证结果。
 * @return 无返回值，停滞时保留当前解供插点，超时和资源失败中断。
 */
template <int Order>
void pullback(const Context& context, const Reference& reference, SplineInitResult<Order>& current,
              Assessment& assessment) {
    Pullback workspace;
    workspace.prepare(current.spline.polynomial(), context.options.pullback_depth, context.deadline);
    while (!assessment.proof && current.pullback_steps < context.options.max_pullback_steps) {
        const double loss = workspace.evaluate(context, current.spline, assessment);
        if (workspace.active.empty()) {
            break;
        }

        // 两级伴随只在当前解上执行，候选求值不会覆盖投影方向。

        workspace.backward(current.spline, context.deadline);
        if (!project(reference, current.durations, workspace.gradient, context.deadline) ||
            !search(context, current, assessment, workspace, loss)) {
            break;
        }
    }
}

} // namespace SmoothUnion::detail::spline
