// SPDX-License-Identifier: MIT
#pragma once
#include "joint_jets.hpp"

namespace SweepCorridor::internal::h3 {
// 固定截面后，扫掠体积对中心值和共享中心导数呈仿射关系。

struct CenterBlock {
    Model& model;
    const GeometryOptions& options;
    int first, last, span_begin, span_end, size;
    Geometry geometry;
    Eigen::VectorXd origin, linear, volume_gradient;
    BlockTridiagonal quadratic;
    double volume;

    struct NodeWeight {
        int node;
        double value, jet;
    };

    struct Support {
        Vec3 normal;
        double minus, plus;
    };

    struct Group {
        std::vector<NodeWeight> weights;
        std::vector<Support> rows;
    };

    struct Jacobian {
        cubic::Curve<8, Vec3> base;
        cubic::Curve<6, Vec3> normals;
        double width;
        Eigen::Matrix<double, 9, Eigen::Dynamic> change;
    };

    std::vector<Group> groups;
    std::vector<Jacobian> jacobians;

    /**
     * @brief 求中心导数增量对应的局部尺度。
     * @param node 有效的零基全局节点编号。
     * @return 正的无量纲倍率，节点权重须非零。
     */
    double scale(int node) const {
        return 3 / model.basis.weight(node);
    }

    /**
     * @brief 将控制点权重映射到块内的中心和缩放导数。
     * @param span 有效的零基片段编号。
     * @param b 四个世界控制点的插值权重。
     * @return 至多两个节点的局部权重，块外项省略。
     */
    std::vector<NodeWeight> weights(int span, const Eigen::Vector4d& b) const {
        const double h = model.basis.breaks[span + 1] - model.basis.breaks[span];
        std::vector<NodeWeight> result;
        const auto mapped = hermiteWeights(b, h);
        for (int side = 0; side < 2; ++side) {
            const int node = span + side;
            if (node >= first && node < last) {
                result.push_back({node - first, mapped[side], mapped[side + 2] * scale(node)});
            }
        }
        return result;
    }

    /**
     * @brief 将局部变量增量插值为中心位移。
     * @param weights 按节点升序排列的中心和导数权重。
     * @param d 已缩放的局部变量增量（米）。
     * @return 世界三维位移（米），空权重时为零。
     */
    static Vec3 direction(const std::vector<NodeWeight>& weights, const Eigen::VectorXd& d) {
        Vec3 value = Vec3::Zero();
        for (const auto& w : weights) {
            value += w.value * d.segment<3>(stateOffset(w.node)) +
                     w.jet * d.segment<3>(stateOffset(w.node) + centerJet);
        }
        return value;
    }

    /**
     * @brief 将三维中心梯度回传到块内相邻节点。
     * @param weights 按节点升序排列的中心和导数权重。
     * @param g 三维世界中心梯度。
     * @param[in,out] result 已分配的局部微分累加器。
     * @return 无返回值；输出维度须匹配中心块。
     */
    static void addGradient(const std::vector<NodeWeight>& weights, const Vec3& g,
                            Eigen::VectorXd& result) {
        for (const auto& w : weights) {
            result.segment<3>(stateOffset(w.node)) += w.value * g;
            result.segment<3>(stateOffset(w.node) + centerJet) += w.jet * g;
        }
    }

    /**
     * @brief 将中心曲率回传到对角及相邻节点块。
     * @param weights 按节点升序排列的中心和导数权重。
     * @param h 三维世界曲率矩阵。
     * @param[in,out] result 已分配的局部微分累加器。
     * @return 无返回值；按节点升序提供权重。
     */
    static void addHessian(const std::vector<NodeWeight>& weights, const Eigen::Matrix3d& h,
                           BlockTridiagonal& result) {
        for (size_t i = 0; i < weights.size(); ++i) {
            for (size_t j = 0; j <= i; ++j) {
                const auto& a = weights[i];
                const auto& b = weights[j];
                Block v;
                v.topLeftCorner<3, 3>() = a.value * b.value * h;
                v.topRightCorner<3, 3>() = a.value * b.jet * h;
                v.bottomLeftCorner<3, 3>() = a.jet * b.value * h;
                v.bottomRightCorner<3, 3>() = a.jet * b.jet * h;
                result.addBlock(a.node, b.node, v);
            }
        }
    }

    /**
     * @brief 缓存固定截面形状下的推进约束微分。
     * @param span 有效的零基片段编号。
     * @param curve 世界控制圆盘序列（米）。
     * @param width 正的归一化参数段宽。
     * @return 无返回值；仅适用于该块的原始几何。
     */
    void addJacobian(int span, const Curve<3, V9>& curve, double width) {
        Jacobian jc;
        jc.width = width;
        jc.base = cubic::jacobianCoefficients<3>(curve, &jc.normals);

        // 固定形状后，仅中心导数改变轴向系数。

        jc.change.setZero(9, size);
        for (int j = 0; j < 3; ++j) {
            const auto mapping = weights(span, Eigen::Vector4d::Unit(j + 1) - Eigen::Vector4d::Unit(j));
            for (int k = 0; k < 7; ++k) {
                const Vec3 n = 3 * cubic::binomial(2, j) * cubic::binomial(6, k) /
                               cubic::binomial(8, j + k) * jc.normals[k];
                for (const auto& a : mapping) {
                    jc.change.block<1, 3>(j + k, stateOffset(a.node)) += a.value * n.transpose();
                    jc.change.block<1, 3>(j + k, stateOffset(a.node) + centerJet) += a.jet * n.transpose();
                }
            }
        }
        jacobians.push_back(std::move(jc));
    }

    /**
     * @brief 构造固定截面形状的端部中心及导数优化块。
     * @param[in,out] m 保存已接受节点值与共享导数的世界模型。
     * @param begin 区间起始索引（含）。
     * @param end 右开区间末端索引。
     * @param o 已通过校验的几何及资源选项，长度以米计。
     * @param length 正的世界种子折线总弧长（米）。
     * @param energy_weight 端部有效弯曲权重。
     * @param constraints 当前网格完整的分组支撑约束。
     * @return 无返回值；非空节点区间须有覆盖所有相邻段的支撑。
     */
    CenterBlock(Model& m, int begin, int end, const GeometryOptions& o, double length, double energy_weight,
                const Problem::Constraints& constraints)
        : model(m), options(o), first(begin), last(end), span_begin(std::max(0, begin - 1)),
          span_end(std::min(end, m.basis.count - 1)), size(stateOffset(end - begin)),
          geometry(m.geometry()), origin(size), linear(Eigen::VectorXd::Zero(size)),
          volume_gradient(Eigen::VectorXd::Zero(size)), quadratic(size), volume(sweptVolume(m, m.x)) {
        for (int i = first; i < last; ++i) {
            origin.segment<3>(stateOffset(i - first)) = m.x.segment<3>(stateOffset(i));
            origin.segment<3>(stateOffset(i - first) + centerJet) = m.jets[i].head<3>() / scale(i);
        }

        // 合并各段体积、弯曲和正则性所需的固定系数。

        for (int span = span_begin; span < span_end; ++span) {
            const auto p = geometry.curve(span);
            const double h = m.basis.breaks[span + 1] - m.basis.breaks[span];
            for (const auto& point : volumeRule) {
                const auto basis = bernstein(point.position, h);
                const Mat32 axes = shape(applyWeights(p, basis.value));
                const Vec3 normal = axes.col(0).cross(axes.col(1));
                addGradient(weights(span, basis.first), std::acos(-1.) * h * point.weight * normal,
                            volume_gradient);
            }
            for (const auto& point : bendingRule) {
                const BendingKernel kernel(point, h, length,
                                           energy_weight * OptimizerSettings::center_energy);
                const auto a = weights(span, kernel.second);
                const double coefficient = kernel.curvature;
                const V9 acceleration = applyWeights(p, kernel.second);
                addGradient(a, kernel.gradient(acceleration, 1).head<3>(), linear);
                addHessian(a, coefficient * Eigen::Matrix3d::Identity(), quadratic);
            }
            addJacobian(span, p, h);
        }
        for (int i = first; i < last; ++i) {
            const double coefficient = 2 * OptimizerSettings::offset_weight * m.basis.weight(i);
            linear.segment<3>(stateOffset(i - first)) += coefficient * m.x.segment<3>(stateOffset(i));
            quadratic.diagonal[i - first].topLeftCorner<3, 3>().diagonal().array() += coefficient;
        }

        // 保留与中心块相交的完整支撑行。

        for (const auto& source : constraints.groups) {
            if (source.span < span_begin || source.span >= span_end) {
                continue;
            }
            Group g;
            g.weights = weights(source.span, source.bernstein);
            if (g.weights.empty()) {
                continue;
            }
            V9 y = V9::Zero();
            for (int j = 0; j < 4; ++j) {
                y += source.bernstein[j] * geometry.controls[4 * source.span + j];
            }
            for (const auto& p : source.supports) {
                const double r = p.bound - p.normal.dot(y.head<3>()),
                             s = (shape(y).transpose() * p.normal).norm();
                g.rows.push_back({p.normal, r - s, r + s});
            }
            groups.push_back(std::move(g));
        }
    }

    /**
     * @brief 从基准状态写回中心与共享中心导数。
     * @param d 已缩放的局部变量增量（米）。
     * @return 无返回值；试探失败须用已接受增量恢复。
     */
    void assign(const Eigen::VectorXd& d) {
        for (int i = first; i < last; ++i) {
            model.x.segment<3>(stateOffset(i)) =
                origin.segment<3>(stateOffset(i - first)) + d.segment<3>(stateOffset(i - first));
            model.jets[i].head<3>() = scale(i) * (origin.segment<3>(stateOffset(i - first) + centerJet) +
                                                  d.segment<3>(stateOffset(i - first) + centerJet));
        }
    }

    /**
     * @brief 计算中心块的弯曲、位移、支撑和负对数体积项。
     * @param d 已缩放的局部变量增量（米）。
     * @param mu 非负的约束障碍系数。
     * @param[out] gradient 目标对当前变量的梯度，空指针表示不计算。
     * @param[out] hessian 目标曲率矩阵，空指针表示不计算。
     * @param cap_loss 本次计算须扣除的端部体积项（立方米）。
     * @param weighted_gradient 可选的已扣除端部折算项的体积梯度。
     * @return 目标值，离开严格内点时返回正无穷；秩一体积曲率另加。
     */
    double objective(const Eigen::VectorXd& d, double mu, Eigen::VectorXd* gradient = nullptr,
                     BlockTridiagonal* hessian = nullptr, double cap_loss = 0,
                     const Eigen::VectorXd* weighted_gradient = nullptr) const {
        const double total = volume + volume_gradient.dot(d) - cap_loss;
        if (!(total > 0)) {
            return INFINITY;
        }
        const Eigen::VectorXd qd = quadratic.multiply(d);
        double cost = linear.dot(d) + .5 * d.dot(qd) - std::log(total / volume);
        if (gradient) {
            *gradient = linear + qd - (weighted_gradient ? *weighted_gradient : volume_gradient) / total;
        }
        // 体积贡献的秩一曲率在带状分解之后单独处理。

        if (hessian) {
            hessian->assign(quadratic);
        }
        for (int i = 0; i < size / stateSize; ++i) {
            const Vec3 center = origin.segment<3>(stateOffset(i)) + d.segment<3>(stateOffset(i));
            const double gap = options.max_offset * options.max_offset - center.squaredNorm();
            if (gap <= 0) {
                return INFINITY;
            }
            cost -= mu * std::log(gap);
            if (gradient) {
                gradient->segment<3>(stateOffset(i)) += 2 * mu / gap * center;
            }
            if (hessian) {
                const Vec3 q = center / gap;
                hessian->diagonal[i].topLeftCorner<3, 3>().diagonal().array() += 2 * mu / gap;
                hessian->diagonal[i].topLeftCorner<3, 3>().noalias() += 4 * mu * q * q.transpose();
            }
        }
        for (const auto& group : groups) {

            // 固定截面后，两个标量间隙共享同一中心位移。

            const Vec3 delta = direction(group.weights, d);
            Vec3 g = Vec3::Zero();
            Eigen::Matrix3d h = Eigen::Matrix3d::Zero();
            for (const auto& p : group.rows) {
                const double shift = p.normal.dot(delta), a = p.minus - shift, b = p.plus - shift;
                if (a <= 0 || b <= 0) {
                    return INFINITY;
                }
                cost -= mu * (std::log(a) + std::log(b));
                if (gradient) {
                    g += mu * (1 / a + 1 / b) * p.normal;
                }
                if (hessian) {
                    h.noalias() += mu * (1 / (a * a) + 1 / (b * b)) * p.normal * p.normal.transpose();
                }
            }
            if (gradient) {
                addGradient(group.weights, g, *gradient);
            }
            if (hessian) {
                addHessian(group.weights, h, *hessian);
            }
        }
        return cost;
    }

    /**
     * @brief 在试探模型上重定位端点并回传中心块微分。
     * @param[in,out] anchors 按参数升序排列的起终点锚点。
     * @param mu 非负的约束障碍系数。
     * @param[in,out] gradient 已分配的梯度累加器。
     * @param[in,out] hessian 已分配的曲率累加器，锚点项须同时请求梯度。
     * @return 锚点障碍值，定位或内含失败时为正无穷。
     */
    double anchorCost(std::array<Anchor, 2>& anchors, double mu, Eigen::VectorXd* gradient = nullptr,
                      BlockTridiagonal* hessian = nullptr) const {
        double cost = 0;
        for (int end = 0; end < 2; ++end) {
            auto& a = anchors[end];
            if (!locateAnchor(model, model.x, model.reference[end ? model.basis.count - 1 : 0], a, false)) {
                return INFINITY;
            }
            const double gap = 1 - a.z.squaredNorm();
            cost -= mu * std::log(gap);
            if (!gradient) {
                continue;
            }
            const double h = model.basis.breaks[a.span + 1] - model.basis.breaks[a.span],
                         t = (a.u - model.basis.breaks[a.span]) / h;
            const auto mapping = weights(a.span, bernstein(t, h).value);
            Eigen::Matrix3d inverse;
            inverse.col(0) = a.section.first + a.section.shape_first * a.z;
            inverse.rightCols<2>() = a.section.shape;
            const Eigen::Matrix<double, 2, 3> dz = -inverse.inverse().bottomRows<2>();
            const Vec3 g = 2 * mu / gap * dz.transpose() * a.z;
            addGradient(mapping, g, *gradient);
            if (hessian) {
                const Eigen::Matrix3d curvature =
                    2 * mu / gap * dz.transpose() * dz +
                    4 * mu / (gap * gap) * (dz.transpose() * a.z) * (a.z.transpose() * dz);
                addHessian(mapping, curvature, *hessian);
            }
        }
        return anchors[0].u < anchors[1].u ? cost : INFINITY;
    }

    /**
     * @brief 沿给定方向缓存二次目标和各锥障碍的线搜索系数。
     * @param d 已缩放的局部变量增量（米）。
     * @param step 与当前变量同尺度的搜索方向。
     * @param mu 非负的约束障碍系数。
     * @return 带可行步长上限的模型；起点必须严格可行。
     */
    LineModel prepareLine(const Eigen::VectorXd& d, const Eigen::VectorXd& step, double mu) const {
        LineModel line;
        line.linear = step.dot(linear + quadratic.multiply(d));
        line.quadratic = .5 * step.dot(quadratic.multiply(step));

        for (const auto& group : groups) {
            const Vec3 delta = direction(group.weights, d), change = direction(group.weights, step);
            for (const auto& p : group.rows) {
                const double shift = p.normal.dot(delta), s = p.normal.dot(change);
                for (double gap : {p.minus - shift, p.plus - shift}) {
                    line.append({0, -s, gap}, mu);
                }
            }
        }
        for (int i = 0; i < size / stateSize; ++i) {
            const Vec3 center = origin.segment<3>(stateOffset(i)) + d.segment<3>(stateOffset(i)),
                       v = step.segment<3>(stateOffset(i));
            line.append(ballBoundary(center, v, options.max_offset), mu);
        }
        line.finish();
        return line;
    }

    /**
     * @brief 按各段宽度检验候选中心块的连续正则性。
     * @param d 已缩放的局部变量增量（米）。
     * @param requirement 全局归一化参数下尚未乘段宽的正则性要求。
     * @return 所有受影响片段均取得证书时为真。
     */
    bool regular(const Eigen::VectorXd& d, cubic::JacobianRequirement requirement) const {
        for (const auto& jac : jacobians) {
            auto cone = jac.base;
            const Eigen::Matrix<double, 9, 1> change = jac.change * d;
            for (int i = 0; i < 9; ++i) {
                cone[i][0] += change[i];
            }
            const auto local = requirement.onSpan(jac.width);
            cubic::Certificate certificate;
            if (!cubic::certifyJacobianCone<8>(cone, certificate, local)) {
                return false;
            }
            if (local.min_axis_travel > 0 &&
                !cubic::centerProgressCertificate<3>(cone, jac.normals, local.min_axis_travel)) {
                return false;
            }
        }
        return true;
    }

    /**
     * @brief 投影中心块覆盖的端面方向。
     * @tparam Solve 牛顿系统逆算子类型。
     * @param d 已缩放的局部变量增量（米）。
     * @param[in,out] step 未投影方向及其受约束的修正值。
     * @param solve 对给定右端应用牛顿矩阵逆的回调。
     * @return 无返回值；无法投影时将方向清零。
     */
    template <class Solve>
    void constrainCaps(const Eigen::VectorXd& d, Eigen::VectorXd& step, Solve&& solve) const {
        std::array<int, 2> offsets{};
        std::array<Vec3, 2> normals;
        int count = 0;
        if (first == 0) {
            offsets[count] = 0;
            normals[count++] = inwardCapNormal(model, 0);
        }
        if (last == model.basis.count) {
            offsets[count] = size - stateSize;
            normals[count++] = inwardCapNormal(model, 1);
        }

        // 按全局端面法向评估块内的相对位移。

        const auto slack = [&](int i, const Eigen::VectorXd& movement) {
            const int k = offsets[i];
            return normals[i].dot(origin.segment<3>(k) + d.segment<3>(k) + movement.segment<3>(k));
        };
        if (!projectCapStep(count, offsets, normals, step, slack, solve)) {
            step.setZero();
        }
    }
};

/**
 * @brief 对一个中心块执行阻尼牛顿迭代并回退未认证步。
 * @param[in,out] patch 待更新的局部优化块。
 * @param[in,out] anchors 按参数升序排列的起终点锚点。
 * @param length 正的世界种子折线总弧长（米）。
 * @param settings 已校验的优化配置。
 * @param[in,out] metrics 本次生成的计数和毫秒计时。
 * @param deadline 跨阶段共用的截止时间。
 * @return 初始锚点不可用时为假；停滞保留已接受步，超时抛出异常。
 */
inline bool optimizeCenter(CenterBlock& patch, std::array<Anchor, 2>& anchors, double length,
                           const OptimizerSettings& settings, JetMetrics& metrics,
                           const Deadline& deadline) {
    auto& model = patch.model;
    const int n = model.basis.count;
    Eigen::VectorXd d = Eigen::VectorXd::Zero(patch.size), gradient, step, inverse_v;
    BlockTridiagonal hessian;
    const double mu = 1e-5 / n, anchor_mu = 1e-5, discount = 1 - settings.cap_volume_weight;
    auto initial = anchors;
    if (!std::isfinite(patch.anchorCost(initial, anchor_mu))) {
        return false;
    }
    anchors = initial;
    const double initial_cap = discount > 0 ? capVolume(model, model.x, anchors) : 0;
    double cap = initial_cap;
    for (int iteration = 0; iteration < settings.end_steps; ++iteration) {
        deadline.check();
        Eigen::VectorXd weighted_gradient = patch.volume_gradient;
        if (discount > 0) {
            cap = pullCapVolume(model, model.x, anchors, discount,
                                [&](int node, const CapGradient& derivative) {
                                    if (node < patch.first || node >= patch.last) {
                                        return;
                                    }
                                    const int offset = stateOffset(node - patch.first);
                                    weighted_gradient.segment<3>(offset) -= derivative.value.head<3>();
                                    weighted_gradient.segment<3>(offset + centerJet) -=
                                        patch.scale(node) * derivative.jet.head<3>();
                                });
        }
        const double cost = patch.objective(d, mu, &gradient, &hessian, discount * cap, &weighted_gradient);
        const double anchor = patch.anchorCost(anchors, anchor_mu, &gradient, &hessian);
        if (!std::isfinite(cost) || !std::isfinite(anchor)) {
            break;
        }
        if (!hessian.factor(1e-8)) {
            break;
        }

        // 带状系统分解后追加体积秩一项，再投影端面。

        const double total = patch.volume + patch.volume_gradient.dot(d) - discount * cap;
        const Eigen::VectorXd v = weighted_gradient / total;
        const VolumeSolve solve(hessian, v, inverse_v);
        solve(-gradient, step);
        patch.constrainCaps(d, step, solve);
        const double descent = gradient.dot(step);
        if (descent >= -1e-10) {
            break;
        }

        // 每次回溯重新反解锚点，拒绝时恢复最近可行状态。

        const auto line = patch.prepareLine(d, step, mu);
        const double dv = patch.volume_gradient.dot(step);
        bool accepted = false;
        for (double alpha = line.step; alpha >= 1e-10; alpha *= .5) {
            ++metrics.end_trials;
            const Eigen::VectorXd next = d + alpha * step;
            patch.assign(next);
            auto trial = anchors;
            const double anchor_next = patch.anchorCost(trial, anchor_mu);
            if (!std::isfinite(anchor_next)) {
                continue;
            }
            const double next_cap = discount > 0 ? capVolume(model, model.x, trial) : 0;
            const double gain = alpha * dv - discount * (next_cap - cap);
            if (!(gain > -total) || line.delta(alpha) - std::log1p(gain / total) + anchor_next - anchor >
                                        1e-4 * alpha * descent) {
                continue;
            }
            if (!patch.regular(next, settings.regularity(length))) {
                continue;
            }
            anchors = trial;
            cap = next_cap;
            d = next;
            accepted = true;
            ++metrics.end_steps;
            break;
        }
        patch.assign(d);
        if (!accepted) {
            break;
        }
    }
    metrics.end_volume_gain += patch.volume_gradient.dot(d) - discount * (cap - initial_cap);
    model.cacheQuadrature(patch.span_begin, patch.span_end);
    return true;
}

/**
 * @brief 顺序优化端部中心块，重叠的区间合并求解。
 * @param[in,out] model 保存已接受节点值与共享导数的世界模型。
 * @param options 已通过校验的几何及资源选项，长度以米计。
 * @param length 正的世界种子折线总弧长（米）。
 * @param settings 已校验的优化配置。
 * @param constraints 当前网格完整的分组支撑约束。
 * @param[in,out] metrics 本次生成的计数和毫秒计时。
 * @param deadline 跨阶段共用的截止时间。
 * @return 无返回值；只提交可行步，超时抛出异常。
 */
inline void optimizeEnds(Model& model, const GeometryOptions& options, double length,
                         const OptimizerSettings& settings, const Problem::Constraints& constraints,
                         JetMetrics& metrics, const Deadline& deadline) {
    StageTimer timer(settings.profile);
    const int n = model.basis.count, k = std::min(settings.end_nodes, n);

    struct Range {
        int begin, end;
    };

    std::vector<Range> blocks;
    if (n <= 2 * k) {
        blocks.push_back({0, n});
    } else {
        blocks.push_back({0, k});
        blocks.push_back({n - k, n});
    }
    std::array<Anchor, 2> anchors;
    for (int i = 0; i < 2; ++i) {
        anchors[i].u = model.anchor_parameters[i];
    }

    // 前一块的已接受更新也是后一块的初值。

    for (const auto& range : blocks) {
        deadline.check();
        CenterBlock patch(model, range.begin, range.end, options, length, settings.endBending(),
                          constraints);
        if (!optimizeCenter(patch, anchors, length, settings, metrics, deadline)) {
            break;
        }
        for (int index = 0; index < 2; ++index) {
            model.anchor_parameters[index] = anchors[index].u;
        }
    }
    metrics.end_ms += timer.elapsed();
}
} // namespace SweepCorridor::internal::h3
