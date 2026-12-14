// SPDX-License-Identifier: MIT
#pragma once
#include "problem_impl.hpp"
#include "cap_volume.hpp"

namespace SweepCorridor::internal::h3 {
/**
 * @brief 复核给定节点状态下的连续正则性。
 * @param model 节点与共享导数一致的世界几何模型。
 * @param x 按节点连续存放的六维状态（米）。
 * @param relative_margin 全局归一化参数下尚未乘段宽的正则性要求。
 * @return 所有段均通过相对裕量和指定推进检查时为真。
 */
inline bool regularGeometry(const Model& model, const Eigen::VectorXd& x,
                            cubic::JacobianRequirement relative_margin) {
    const auto g = model.geometry(x);
    cubic::Certificate result;
    for (int i = 0; i < int(g.pieces()); ++i) {
        if (!cubic::jacobianCertificate<3>(g.curve(i), result,
                                           relative_margin.onSpan(g.breaks[i + 1] - g.breaks[i]))) {
            return false;
        }
    }
    return true;
}

/**
 * @brief 将全局牛顿方向投影到首尾允许的位移半空间。
 * @tparam Solve 牛顿系统逆算子类型。
 * @param model 节点与共享导数一致的世界几何模型。
 * @param x 按节点连续存放的六维状态（米）。
 * @param[in,out] step 未投影方向及其受约束的修正值。
 * @param solve 对给定右端应用牛顿矩阵逆的回调。
 * @return 无返回值；活动集投影失败抛出数值异常。
 */
template <class Solve>
inline void constrainCapStep(const Model& model, const Eigen::VectorXd& x, Eigen::VectorXd& step,
                             Solve&& solve) {
    std::array<Vec3, 2> normals{{inwardCapNormal(model, 0), inwardCapNormal(model, 1)}};
    const std::array<int, 2> offsets{{0, int(x.size()) - stateSize}};
    Eigen::Vector2d gaps;
    for (int i = 0; i < 2; ++i) {
        gaps[i] = normals[i].dot(x.segment<3>(offsets[i]));
    }
    const auto slack = [&](int i, const Eigen::VectorXd& d) {
        return gaps[i] + normals[i].dot(d.segment<3>(offsets[i]));
    };
    if (!projectCapStep(2, offsets, normals, step, slack, solve)) {
        throw std::runtime_error("cap constrained Newton direction");
    }
}

struct GlobalNewton {
    const Problem& problem;
    const Model& model;
    Eigen::VectorXd& values;
    OptimizerMetrics& metrics;
    std::array<Anchor, 2> anchors;
    Eigen::VectorXd gradient, step, volume_gradient, inverse_volume, next;
    BlockTridiagonal hessian;
    LineModel line;
    double volume = 0, cap = 0, anchor_cost = 0, discount = 0, decrement = 0;

    /**
     * @brief 绑定当前网格的全局牛顿迭代工作区。
     * @param source 已建立严格内点的全局节点问题。
     * @param[in,out] state 当前全局节点状态及最后接受的可行解（米）。
     * @param[in,out] statistics 本次生成的计数和毫秒计时。
     * @return 无返回值；所引用的问题、状态和统计须保持有效。
     */
    GlobalNewton(const Problem& source, Eigen::VectorXd& state, OptimizerMetrics& statistics)
        : problem(source), model(source.model), values(state), metrics(statistics),
          discount(1 - source.settings.cap_volume_weight) {
        for (int end = 0; end < 2; ++end) {
            anchors[end].u = model.anchor_parameters[end];
        }
    }

    /**
     * @brief 合并内点曲率、锚点微分及折算后的体积梯度。
     * @param mu 非负的约束障碍系数。
     * @param anchor_mu 非负的锚点障碍系数。
     * @return 无返回值；非内点、无效锚点或非正体积抛出异常。
     */
    void assemble(double mu, double anchor_mu) {
        StageTimer timer(problem.settings.profile);
        const double base = problem.objective(values, mu, &gradient, &hessian, false);
        volume = sweptVolume(model, values, &volume_gradient);
        anchor_cost = anchorObjective(model, values, anchors, anchor_mu, &gradient, &hessian);
        if (!std::isfinite(base)) {
            throw std::runtime_error("free-boundary support interior");
        }
        if (!std::isfinite(anchor_cost)) {
            throw std::runtime_error("free-boundary anchor inversion / inclusion");
        }

        // 从总体积及其梯度中扣除端部折算量。

        if (discount > 0) {
            cap = pullCapVolume(model, values, anchors, discount,
                                [&](int node, const CapGradient& derivative) {
                                    volume_gradient.segment<stateSize>(stateOffset(node)) -=
                                        model.jacobian(node).transpose() * derivative.value;
                                });
            volume -= discount * cap;
        }
        if (!(volume > 0)) {
            throw std::runtime_error("free-boundary nonpositive volume");
        }
        volume_gradient /= volume;
        gradient -= volume_gradient;
        metrics.assembly_ms += timer.elapsed();
        metrics.gradient_support_rows += metrics.active_constraints;
        metrics.hessian_support_rows += metrics.active_constraints;
    }

    /**
     * @brief 逐级增加阻尼并求解带端面投影的牛顿方向。
     * @return 下降量足够时为真；分解或投影失败抛出异常。
     */
    bool direction() {
        StageTimer timer(problem.settings.profile);
        double damping = 0;
        while (!hessian.factor(damping)) {
            damping = damping == 0 ? 1e-8 : damping * 10;
            ++metrics.damping_retries;
            if (damping > 1e6) {
                throw std::runtime_error("free-boundary band factorization");
            }
        }

        // 复用带状分解进行体积修正与端面投影。

        const VolumeSolve solve(hessian, volume_gradient, inverse_volume);
        solve(-gradient, step);
        constrainCapStep(model, values, step, solve);
        metrics.solve_ms += timer.elapsed();
        decrement = -gradient.dot(step);
        metrics.final_decrement = decrement;
        return decrement >= problem.settings.gradient_tolerance;
    }

    /**
     * @brief 回溯全局方向，先用保守上界筛选，再核验几何证书。
     * @param mu 非负的约束障碍系数。
     * @param anchor_mu 非负的锚点障碍系数。
     * @return 接受试探状态时为真，失败不写回节点或锚点。
     */
    bool search(double mu, double anchor_mu) {
        line = problem.prepareLine(values, step, mu, std::move(line));
        double alpha = std::min(line.step, capStep(model, values, step));
        ++metrics.feasible_scans;
        metrics.boundary_support_rows += metrics.active_constraints;
        const Vec3 polynomial = volumeLine(model, values, step);
        bool accepted = false;
        std::array<Anchor, 2> trial_anchors;
        for (int trial = 0; trial < 28 && alpha > 1e-12; ++trial, alpha *= .5) {
            double volume_change =
                alpha * (polynomial[0] + alpha * (polynomial[1] + alpha * polynomial[2]));
            next = values + alpha * step;
            trial_anchors = anchors;
            const double trial_cost = anchorObjective(model, next, trial_anchors, anchor_mu);
            if (!std::isfinite(trial_cost)) {
                continue;
            }
            if (discount > 0) {
                volume_change -= discount * (capVolume(model, next, trial_anchors) - cap);
            }
            if (!(volume_change > -volume)) {
                continue;
            }
            const double other = -std::log1p(volume_change / volume) + trial_cost - anchor_cost,
                         decrease = -1e-4 * alpha * decrement;
            ++metrics.bound_line_evaluations;
            metrics.line_support_rows += metrics.active_constraints;

            // 上界不能证明充分下降时，再计算精确障碍变化。

            bool sufficient = line.upperBound(alpha) + other <= decrease;
            if (sufficient) {
                ++metrics.bound_line_accepts;
            } else {
                ++metrics.exact_line_evaluations;
                metrics.line_support_rows += metrics.active_constraints;
                sufficient = line.delta(alpha) + other <= decrease;
            }
            if (sufficient) {
                StageTimer cert_timer(problem.settings.profile);
                const bool regular = regularGeometry(model, next, problem.regularity);
                metrics.certificate_ms += cert_timer.elapsed();
                if (regular) {
                    accepted = true;
                    break;
                }
                ++metrics.regularity_backtracks;
            }
            ++metrics.backtracks;
        }

        if (!accepted) {
            return false;
        }

        // 同时提交全局变量和两个锚点，避免缓存不一致。

        values.swap(next);
        anchors = trial_anchors;
        for (int end = 0; end < 2; ++end) {
            model.anchor_parameters[end] = anchors[end].u;
        }
        ++metrics.steps;
        ++metrics.passes.back().steps;
        if (alpha == 1) {
            ++metrics.full_step_accepts;
        }
        metrics.minimum_step = std::min(metrics.minimum_step, alpha);
        metrics.step_sum += alpha;

        return true;
    }
};

/**
 * @brief 按递减障碍参数执行带状牛顿迭代。
 * @param[in,out] x 当前全局节点状态及最后接受的可行解（米）。
 * @param[in,out] metrics 本次生成的计数和毫秒计时。
 * @param deadline 跨阶段共用的截止时间。
 * @return 无返回值；停滞保留可行状态，超时或数值失败抛出异常。
 */
inline void Problem::optimize(Eigen::VectorXd& x, OptimizerMetrics& metrics,
                              const Deadline& deadline) const {
    metrics.construction_reuses += reused_construction;
    metrics.basis_cache_hits += basis_cache_hits;
    metrics.basis_cache_misses += basis_cache_misses;
    metrics.group_lookup_reuses += group_lookup_reuses;
    metrics.controls = model.basis.count;
    metrics.variables = x.size();
    metrics.constraints = geometry->count + cuts.size();
    metrics.merged_supports = geometry->merged;
    metrics.support_groups = geometry->groups.size();
    metrics.pruned_supports = geometry->count - geometry->retained;
    metrics.axis_supports = geometry->axes;
    metrics.pruning_ms += pruning_ms;
    metrics.active_constraints = geometry->retained + cuts.size();
    metrics.passes.push_back(
        {geometry->count, geometry->retained, geometry->retained, int(cuts.size()), 0, pruning_ms});
    metrics.hessian_nonzero = (model.basis.count * 21 + (model.basis.count - 1) * 36);

    // 障碍逐级减小，校正轮沿用上一轮接受的状态。

    GlobalNewton iteration(*this, x, metrics);
    constexpr std::array<double, 3> barriers{{.003, .0001, .00001}};
    for (size_t stage = 0; stage < barriers.size(); ++stage) {
        const double anchor_mu = barriers[stage], mu = anchor_mu / model.basis.count;
        const int limit = stage ? settings.corrector_iterations : settings.iterations;
        metrics.termination = "iteration_limit";
        for (int count = 0; count < limit; ++count) {
            deadline.check();
            iteration.assemble(mu, anchor_mu);
            if (!iteration.direction()) {
                metrics.termination = "newton_decrement";
                break;
            }
            StageTimer timer(settings.profile);
            const bool accepted = iteration.search(mu, anchor_mu);
            metrics.line_search_ms += timer.elapsed();
            if (!accepted) {
                metrics.termination = "line_search_stalled";
                break;
            }
        }
    }
}
} // namespace SweepCorridor::internal::h3
