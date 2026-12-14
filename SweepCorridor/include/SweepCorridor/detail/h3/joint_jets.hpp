// SPDX-License-Identifier: MIT
#pragma once
#include "jets.hpp"
#include "cap_volume.hpp"
#include "problem.hpp"

namespace SweepCorridor::internal::h3 {

/** 共享一阶导数对节点左右相邻片段的局部影响。 */
struct HermitePatch {
    int begin, end, node;
    double scale;
    std::array<cubic::Curve<3, V9>, 2> curves;

    /**
     * @brief 提取共享节点两侧的三次控制圆盘及导数权重。
     * @param m 节点与共享导数一致的世界几何模型。
     * @param g 与模型分段相同的世界几何。
     * @param i 有效的零基节点编号。
     * @return 无返回值；几何须与模型具有相同节点布局。
     */
    HermitePatch(const Model& m, const Geometry& g, int i)
        : begin(std::max(0, i - 1)), end(std::min(i + 1, m.basis.count - 1)), node(i),
          scale(3 / m.basis.weight(i)) {
        for (int span = begin; span < end; ++span) {
            curves[span - begin] = g.curve(span);
        }
    }
};

using NodalGroup = Group;

struct JointPatch {
    HermitePatch patch;
    const Model& model;
    const GeometryOptions& options;
    State value;
    V9 base_jet;
    Mat32 frame;
    Vec3 normal;
    Eigen::Vector2d tilt;

    struct Sample {
        V9 value;
        Vec3 tangent;
        double weight, node_basis, jet_basis, node_first, jet_first;
        int span;
        Eigen::Vector4d basis, first;
    };

    struct Group {
        V9 reference;
        int span;
        Eigen::Vector4d basis;
        double node_basis, jet_basis;
        const std::vector<cubic::Support>& supports;
    };

    struct EnergyRow {
        int span;
        Eigen::Vector4d second;
        double node, jet, weight;
    };

    V9 energy_weights;
    std::array<EnergyRow, 2 * bendingRule.size()> energy_rows;
    int energy_count = 0;
    std::array<Sample, 2 * volumeRule.size()> samples;
    int sample_count = 0;
    std::vector<Group> groups;
    JointVector energy_gradient = JointVector::Zero();
    JointMatrix energy_hessian = JointMatrix::Zero();
    double old_volume = 0;
    size_t support_count = 0;

    /**
     * @brief 预装配六维节点、两维倾斜与九维共享导数的联合问题。
     * @param m 节点与共享导数一致的世界几何模型。
     * @param geometry 与节点布局对应的世界分段几何（米）。
     * @param node 有效的零基全局节点编号。
     * @param length 正的世界种子折线总弧长（米）。
     * @param o 已通过校验的几何及资源选项，长度以米计。
     * @param factor 弯曲能量的有效阶段倍率。
     * @param shared 与当前网格对应的完整支撑组，含未剪枝行。
     * @param defer_refresh 仅扫描器可延后首次刷新，求值前必须调用 refresh。
     * @return 无返回值；支撑引用在整个扫描期间必须有效。
     */
    JointPatch(const Model& m, const Geometry& geometry, int node, double length, const GeometryOptions& o,
               double factor, const std::vector<const NodalGroup*>& shared, bool defer_refresh = false)
        : patch(m, geometry, node), model(m), options(o), value(m.x.segment<stateSize>(stateOffset(node))),
          frame(m.frames[node]), normal(m.referenceNormal(node)) {
        JointMap mapping = JointMap::Zero();
        mapping.leftCols<stateSize>() = m.jacobian(node);
        mapping.block<3, 1>(worldAxisU, stateSize) = normal;
        mapping.block<3, 1>(worldAxisV, stateSize + 1) = normal;
        energy_weights.head<3>().setConstant(OptimizerSettings::center_energy);
        energy_weights.tail<shapeSize>().setConstant(OptimizerSettings::shape_energy);
        for (int span = patch.begin; span < patch.end; ++span) {
            const double h = m.basis.breaks[span + 1] - m.basis.breaks[span];
            double nn = 0, jj = 0, nj = 0;
            for (const auto& point : bendingRule) {
                const BendingKernel kernel(point, h, length, factor);
                const auto& weights = kernel.nodal;
                const int side = node - span;
                const double nodal = weights[side], jet = weights[side + 2] * patch.scale;
                nn += kernel.hessian(nodal, nodal);
                jj += kernel.hessian(jet, jet);
                nj += kernel.hessian(nodal, jet);
                energy_rows[energy_count++] = {span, kernel.second, nodal, jet, kernel.curvature};
            }

            // 按局部标架拉回形状曲率，保留值与导数的交叉项。

            const JointMap weighted = energy_weights.asDiagonal() * mapping;
            energy_hessian.topLeftCorner<jointNodeSize, jointNodeSize>().noalias() +=
                nn * mapping.transpose() * weighted;
            energy_hessian.bottomRightCorner<worldSize, worldSize>().diagonal() += jj * energy_weights;
            energy_hessian.topRightCorner<jointNodeSize, worldSize>() += nj * weighted.transpose();
            energy_hessian.bottomLeftCorner<worldSize, jointNodeSize>() += nj * weighted;
            for (const auto& point : volumeRule) {
                auto& sample = samples[sample_count++];
                const auto basis = bernstein(point.position, h);
                const auto weights = hermiteWeights(basis.value, h), first = hermiteWeights(basis.first, h);
                const int side = node - span;
                sample.node_basis = weights[side];
                sample.node_first = first[side];
                sample.jet_basis = patch.scale * weights[side + 2];
                sample.jet_first = patch.scale * first[side + 2];
                sample.weight = std::acos(-1.) * h * point.weight;
                sample.span = span;
                sample.basis = basis.value;
                sample.first = basis.first;
            }
        }
        groups.reserve(shared.size());
        for (const auto* source : shared) {
            Group g{V9::Zero(), source->span, source->bernstein, 0, 0, source->supports};
            const auto weights =
                hermiteWeights(g.basis, m.basis.breaks[g.span + 1] - m.basis.breaks[g.span]);
            g.node_basis = weights[node - g.span];
            g.jet_basis = patch.scale * weights[node - g.span + 2];
            support_count += g.supports.size();
            // 释放导数后剪枝证明不再成立，必须保留所有已合并的支撑。

            groups.push_back(std::move(g));
        }
        const double offset = 2 * OptimizerSettings::offset_weight * m.basis.weight(node);
        energy_hessian.topLeftCorner<3, 3>().diagonal().array() += offset;
        if (!defer_refresh) {
            refresh(geometry);
        }
    }

    /**
     * @brief 用最新相邻状态刷新联合块的能量、体积及支撑偏置。
     * @param geometry 与节点布局对应的世界分段几何（米）。
     * @return 无返回值；节点布局和截面标架须保持不变。
     */
    void refresh(const Geometry& geometry) {
        value = model.x.segment<stateSize>(stateOffset(patch.node));
        base_jet = model.jets[patch.node];
        tilt.setZero();
        if (!model.tilts.empty()) {
            tilt = model.tilts[patch.node];
        }
        energy_gradient.setZero();
        auto evaluate = [&](int span, const Eigen::Vector4d& weights) -> V9 {
            V9 result = V9::Zero();
            for (int j = 0; j < 4; ++j) {
                result += weights[j] * geometry.controls[4 * span + j];
            }
            return result;
        };
        for (int span = patch.begin; span < patch.end; ++span) {
            patch.curves[span - patch.begin] = geometry.curve(span);
        }
        V9 gn = V9::Zero(), gj = V9::Zero();
        for (int index = 0; index < energy_count; ++index) {
            const auto& row = energy_rows[index];
            const V9 second = applyWeights(patch.curves[row.span - patch.begin], row.second);
            gn += row.weight * row.node * second;
            gj += row.weight * row.jet * second;
        }
        energy_gradient.head<jointNodeSize>() = pull(energy_weights.cwiseProduct(gn));
        energy_gradient.tail<worldSize>() = energy_weights.cwiseProduct(gj);
        energy_gradient.head<3>() +=
            2 * OptimizerSettings::offset_weight * model.basis.weight(patch.node) * value.head<3>();

        // 同步当前几何下的支撑与体积采样值。

        for (auto& g : groups) {
            g.reference = evaluate(g.span, g.basis);
        }
        for (int q = 0; q < sample_count; ++q) {
            auto& s = samples[q];
            s.value = evaluate(s.span, s.basis);
            s.tangent = evaluate(s.span, s.first).head<3>();
        }
        old_volume = volume(JointVector::Zero());
    }

    /**
     * @brief 将八维节点增量推送到世界几何通道，不混入共享导数。
     * @param delta 已缩放的局部变量增量（米）。
     * @return 九维控制圆盘增量（米），不含参考中心。
     */
    V9 nodeDirection(const JointVector& delta) const {
        const Mat32 axes = frame * radiusMatrix(delta.head<stateSize>()) +
                           normal * delta.segment<tiltSize>(stateSize).transpose();
        return pack(delta.head<3>(), axes);
    }

    /**
     * @brief 求自由端面带符号的未归一化间隙及其联合微分。
     * @param axes 当前两列实际截面向量（米）。
     * @param offset 相对种子端点的位移（米）。
     * @param[out] gradient 可选的八维节点梯度；仅在端点调用。
     * @return 非负表示位移处于允许侧，省略正的法向模长。
     */
    double capSlack(const Mat32& axes, const Vec3& offset, JointNode* gradient = nullptr) const {
        const double sign = patch.node ? 1. : -1.;
        const Vec3 area = axes.col(0).cross(axes.col(1));
        if (gradient) {
            Mat32 derivative;
            derivative.col(0) = axes.col(1).cross(offset);
            derivative.col(1) = offset.cross(axes.col(0));
            *gradient = sign * pull(pack(area, derivative));
        }
        return sign * area.dot(offset);
    }

    Mat32 trialAxes(const State& state, const JointVector& delta) const {
        const Eigen::Vector2d inclination = tilt + delta.segment<tiltSize>(stateSize);
        Mat32 axes = frame * radiusMatrix(state);
        axes.noalias() += normal * inclination.transpose();
        return axes;
    }

    /**
     * @brief 复核实际半轴和非线性端面，不以投影预测代替验界。
     * @param delta 相对本轮刷新点的累计联合增量（米）。
     * @return 半轴及受影响端面均合法时为真，正定障碍另由线模型检查。
     */
    bool validNode(const JointVector& delta) const {
        const State state = value + delta.head<stateSize>();
        const Mat32 axes = trialAxes(state, delta);
        const bool internal = patch.node > 0 && patch.node + 1 < model.basis.count;
        return validSemiAxes(axes, options) && (internal || capSlack(axes, state.head<3>()) >= 0);
    }

    /**
     * @brief 将世界几何梯度回传到局部标架。
     * @param gradient 九维世界几何梯度。
     * @return 八维节点梯度，含非对角项的两份贡献和两个法向投影。
     */
    JointNode pull(const V9& gradient) const {
        JointNode result;
        const auto first = gradient.segment<3>(worldAxisU);
        const auto second = gradient.tail<3>();
        result.head<3>() = gradient.head<3>();
        result[radiusXX] = frame.col(0).dot(first);
        result[radiusXY] = frame.col(1).dot(first) + frame.col(0).dot(second);
        result[radiusYY] = frame.col(1).dot(second);
        result.tail<tiltSize>() << normal.dot(first), normal.dot(second);
        return result;
    }

    /**
     * @brief 计算联合增量影响的相邻片段体积。
     * @param d 已缩放的局部变量增量（米）。
     * @param[out] gradient 目标对当前变量的梯度，空指针表示不计算。
     * @return 局部有向扫掠体积（立方米），不含端部折扣。
     */
    double volume(const JointVector& d, JointVector* gradient = nullptr) const {
        double result = 0;
        const V9 node = nodeDirection(d);
        const V9 jet = d.tail<worldSize>();
        V9 gn = V9::Zero(), gj = V9::Zero();
        for (int q = 0; q < sample_count; ++q) {
            const auto& s = samples[q];
            const V9 y = s.value + s.node_basis * node + s.jet_basis * jet;
            const auto m = shape(y);
            const Vec3 v = s.tangent + s.node_first * node.head<3>() + s.jet_first * jet.head<3>(),
                       n = m.col(0).cross(m.col(1));
            result += s.weight * n.dot(v);
            if (gradient) {
                Mat32 mg;
                mg.col(0) = m.col(1).cross(v);
                mg.col(1) = v.cross(m.col(0));
                const V9 g = pack(Vec3::Zero(), mg);
                gn += s.weight * s.node_basis * g;
                gn.head<3>() += s.weight * s.node_first * n;
                gj += s.weight * s.jet_basis * g;
                gj.head<3>() += s.weight * s.jet_first * n;
            }
        }
        if (gradient) {
            gradient->head<jointNodeSize>() = pull(gn);
            gradient->tail<worldSize>() = gj;
        }
        return result;
    }

    /**
     * @brief 装配联合块目标、梯度与正定近似曲率。
     * @tparam WithSupportValue 是否累加支撑对数值；关闭时仅使用可行性与微分。
     * @param d 已缩放的局部变量增量（米）。
     * @param global_volume 当前折算后的正扫掠体积（立方米）。
     * @param mu 非负的约束障碍系数。
     * @param[out] gradient 目标对当前变量的梯度，空指针表示不计算。
     * @param[out] hessian 目标曲率矩阵，空指针表示不计算。
     * @param[out] pressure 可选的障碍支撑压力统计。
     * @param cap_loss 本次计算须扣除的端部体积项（立方米）。
     * @param cap_gradient 可选的端部折算体积对联合变量的梯度。
     * @return 相对目标值；体积非正或约束越界返回正无穷。
     */
    template <bool WithSupportValue = true>
    double objective(const JointVector& d, double global_volume, double mu, JointVector* gradient = nullptr,
                     JointMatrix* hessian = nullptr, double* pressure = nullptr, double cap_loss = 0,
                     const JointVector* cap_gradient = nullptr) const {
        if (pressure) {
            *pressure = 0;
        }
        JointVector vg;
        const bool differentiate = gradient || hessian;
        const double total =
            global_volume + volume(d, differentiate ? &vg : nullptr) - old_volume - cap_loss;
        if (!(total > 0)) {
            return INFINITY;
        }
        if (differentiate && cap_gradient) {
            vg -= *cap_gradient;
        }
        double cost =
            energy_gradient.dot(d) + .5 * d.dot(energy_hessian * d) - std::log(total / global_volume);
        if (gradient) {
            *gradient = energy_gradient + energy_hessian * d - vg / total;
        }
        if (hessian) {
            *hessian = energy_hessian;
            hessian->noalias() += vg * vg.transpose() / (total * total);
        }

        // 截面正定与中心位移只约束节点值，不约束共享导数。

        const State x = value + d.head<stateSize>();
        BarrierJet radius;
        if (!radiusBarrier(x, options, OptimizerSettings::area_weight * model.basis.weight(patch.node), mu,
                           radius, true, differentiate, hessian)) {
            return INFINITY;
        }
        cost += radius.value;
        if (gradient) {
            gradient->segment<3>(radiusXX) += radius.gradient;
        }
        if (hessian) {
            hessian->block<3, 3>(radiusXX, radiusXX) += radius.hessian;
        }
        const double gap = options.max_offset * options.max_offset - x.head<3>().squaredNorm();
        if (gap <= 0) {
            return INFINITY;
        }
        cost -= mu * std::log(gap);
        if (gradient) {
            gradient->head<3>() += 2 * mu / gap * x.head<3>();
        }
        if (hessian) {
            const Vec3 q = x.head<3>() / gap;
            hessian->topLeftCorner<3, 3>().diagonal().array() += 2 * mu / gap;
            hessian->topLeftCorner<3, 3>().noalias() += 4 * mu * q * q.transpose();
        }

        // 在世界通道装配每组障碍，再回传到联合变量。

        const V9 node_delta = nodeDirection(d);
        for (const auto& group : groups) {
            const V9 y =
                group.reference + group.node_basis * node_delta + group.jet_basis * d.tail<worldSize>();
            V9 g = V9::Zero();
            M9 h = M9::Zero();
            if (!cubic::exactSupportJets<WithSupportValue>(group.supports, group.supports.size(), y, mu,
                                                           g, h, cost, pressure)) {
                return INFINITY;
            }
            if (gradient) {
                gradient->head<jointNodeSize>() += group.node_basis * pull(g);
                gradient->tail<worldSize>() += group.jet_basis * g;
            }
            // 两组增量分别乘节点基和导数基；为零的基不产生对应的对角块和交叉块。

            if (hessian) {
                if (group.node_basis == 0) {
                    hessian->bottomRightCorner<9, 9>() += group.jet_basis * group.jet_basis * h;
                    continue;
                }
                JointMap hj;
                hj.leftCols<3>() = h.leftCols<3>();
                hj.col(radiusXX) = h.block<9, 3>(0, worldAxisU) * frame.col(0);
                hj.col(radiusXY) =
                    h.block<9, 3>(0, worldAxisU) * frame.col(1) + h.rightCols<3>() * frame.col(0);
                hj.col(radiusYY) = h.rightCols<3>() * frame.col(1);
                hj.col(stateSize) = h.block<worldSize, spatialSize>(0, worldAxisU) * normal;
                hj.col(stateSize + 1) = h.rightCols<spatialSize>() * normal;
                Eigen::Matrix<double, jointNodeSize, jointNodeSize> nn;
                for (int col = 0; col < jointNodeSize; ++col) {
                    nn.col(col) = pull(hj.col(col));
                }
                hessian->topLeftCorner<jointNodeSize, jointNodeSize>() +=
                    group.node_basis * group.node_basis * nn;
                if (group.jet_basis == 0) {
                    continue;
                }
                hessian->topRightCorner<jointNodeSize, worldSize>() +=
                    group.node_basis * group.jet_basis * hj.transpose();
                hessian->bottomLeftCorner<worldSize, jointNodeSize>() +=
                    group.node_basis * group.jet_basis * hj;
                hessian->bottomRightCorner<9, 9>() += group.jet_basis * group.jet_basis * h;
            }
        }
        return cost;
    }

    /**
     * @brief 按联合增量重建相邻段的世界几何。
     * @param span 有效的零基片段编号。
     * @param d 已缩放的局部变量增量（米）。
     * @return 四个控制圆盘（米），不修改原模型。
     */
    cubic::Curve<3, V9> curve(int span, const JointVector& d) const {
        auto p = patch.curves[span - patch.begin];
        const State state = value + d.head<stateSize>();
        const V9 node = pack(model.reference[patch.node] + state.head<3>(), trialAxes(state, d));
        const V9 derivative = base_jet + patch.scale * d.tail<worldSize>();
        const double width = (model.basis.breaks[span + 1] - model.basis.breaks[span]) / 3;
        if (span == patch.node) {
            p[0] = node;
            p[1] = node + width * derivative;
        } else {
            p[2] = node - width * derivative;
            p[3] = node;
        }
        return p;
    }

    struct Line {
        LineModel barrier;
        Vec3 volume = Vec3::Zero();
        double total = 0;

        /**
         * @brief 计算联合方向上包含端部折扣的负对数体积变化量。
         * @param alpha 非负的无量纲试探步长。
         * @param cap_loss 本次计算须扣除的端部体积项（立方米）。
         * @return 相对当前目标的增量；非正体积或越界时为正无穷。
         */
        double volumeDelta(double alpha, double cap_loss) const {
            const double dv = alpha * (volume[0] + alpha * (volume[1] + alpha * volume[2])) - cap_loss;
            return dv > -total ? -std::log1p(dv / total) : INFINITY;
        }

        /** @brief 对数障碍和折算体积的精确目标增量，越界时返回正无穷。 */
        double delta(double alpha, double cap_loss = 0) const {
            return barrier.delta(alpha) + volumeDelta(alpha, cap_loss);
        }

        /** @brief 上界不足以确认 Armijo 条件时，回到同一试探点的精确对数差。 */
        bool sufficient(double alpha, double cap_loss, double target) const {
            const double change = volumeDelta(alpha, cap_loss);
            return std::isfinite(change) && (barrier.upperBound(alpha) + change <= target ||
                                             barrier.delta(alpha) + change <= target);
        }
    };

    /**
     * @brief 沿给定方向缓存二次目标和各锥障碍的线搜索系数。
     * @param d 已缩放的局部变量增量（米）。
     * @param step 与当前变量同尺度的搜索方向。
     * @param global_volume 当前折算后的正扫掠体积（立方米）。
     * @param mu 非负的约束障碍系数。
     * @param storage 移入上一轮的工作区，原有步长和系数均作废。
     * @return 带可行步长上限的模型；起点必须严格可行。
     */
    Line prepareLine(const JointVector& d, const JointVector& step, double global_volume, double mu,
                     LineModel storage = {}) const {
        Line line{std::move(storage)};
        line.barrier.reset(support_count, 1);
        line.volume.setZero();
        double current_volume = 0;
        line.barrier.linear = step.dot(energy_gradient + energy_hessian * d);
        line.barrier.quadratic = .5 * step.dot(energy_hessian * step);
        line.barrier.appendNode(value + d.head<stateSize>(), step.head<stateSize>(), options,
                                OptimizerSettings::area_weight * model.basis.weight(patch.node), mu);
        const V9 node = nodeDirection(d);
        const V9 dn = nodeDirection(step);
        for (const auto& g : groups) {
            const V9 y = g.reference + g.node_basis * node + g.jet_basis * d.tail<worldSize>();
            const V9 dy = g.node_basis * dn + g.jet_basis * step.tail<worldSize>();
            for (const auto& p : g.supports) {
                const Vec3 v = p.project(y), delta = p.projectDirection(dy);
                line.barrier.append(coneBoundary(v, delta), mu);
            }
        }
        for (int q = 0; q < sample_count; ++q) {
            const auto& s = samples[q];

            // 展开体积沿联合方向的一至三次系数。

            const Mat32 m = shape(s.value + s.node_basis * node + s.jet_basis * d.tail<worldSize>()),
                        dm = shape(s.node_basis * dn + s.jet_basis * step.tail<worldSize>());
            const Vec3 tangent = s.tangent + s.node_first * node.head<3>() +
                                 s.jet_first * d.segment<3>(jointNodeSize),
                       dt = s.node_first * dn.head<3>() + s.jet_first * step.segment<3>(jointNodeSize);
            const Vec3 normal = m.col(0).cross(m.col(1)),
                       first = dm.col(0).cross(m.col(1)) + m.col(0).cross(dm.col(1)),
                       second = dm.col(0).cross(dm.col(1));
            current_volume += s.weight * normal.dot(tangent);
            line.volume += s.weight * Vec3(normal.dot(dt) + first.dot(tangent),
                                           first.dot(dt) + second.dot(tangent), second.dot(dt));
        }
        line.total = global_volume + current_volume - old_volume;
        line.barrier.finish();
        return line;
    }
};

/**
 * @brief 均衡并分解联合牛顿矩阵，必要时投影单个端面。
 * @param patch 已刷新且模型保留最近接受状态的联合块。
 * @param gradient 联合目标的十七维梯度。
 * @param hessian 联合变量的对称近似曲率。
 * @param[out] step 成功时得到的十七维联合搜索方向。
 * @return 分解和投影均成功时为真；失败时不得使用输出。
 */
inline bool jointDirection(const JointPatch& patch, const JointVector& gradient, const JointMatrix& hessian,
                           JointVector& step) {
    constexpr double diagonalFloor = 1e-20;
    constexpr double regularization = 1e-8;
    const JointVector scale = hessian.diagonal().cwiseMax(diagonalFloor).cwiseSqrt().cwiseInverse();
    JointMatrix balanced = scale.asDiagonal() * hessian * scale.asDiagonal();
    balanced.diagonal().array() += regularization;
    Eigen::LLT<JointMatrix> factor(balanced);
    if (factor.info() != Eigen::Success) {
        return false;
    }
    auto solve = [&](const JointVector& rhs) -> JointVector {
        return scale.cwiseProduct(factor.solve(scale.cwiseProduct(rhs)));
    };
    step = solve(-gradient);

    // 端面随截面转动。用同一分解在牛顿度量下投影到线性化半空间。

    const auto& model = patch.model;
    const int node = patch.patch.node;
    if (node == 0 || node + 1 == model.basis.count) {
        JointNode derivative;
        const double slack = patch.capSlack(model.sectionAxes(model.x, node),
                                            model.x.segment<3>(stateOffset(node)), &derivative);
        JointVector slope = JointVector::Zero();
        slope.head<jointNodeSize>() = derivative;
        const double predicted = slack + slope.dot(step);
        if (predicted < 0) {
            const JointVector correction = solve(slope);
            const double denominator = slope.dot(correction);
            if (!(denominator > 0)) {
                return false;
            }
            step -= predicted / denominator * correction;
        }
    }

    return true;
}

struct JointSweep {
    Model& model;
    Geometry& geometry;
    std::array<Anchor, 2>& anchors;
    double volume, cap, discount, mu;
    const OptimizerSettings& settings;
    cubic::JacobianRequirement requirement;
    JetMetrics& metrics;
    JointFeedback* feedback;
    JointPatch::Line line{};

    /**
     * @brief 按段宽检查联合候选覆盖的相邻片段。
     * @param patch 当前节点的联合优化块。
     * @param next 候选的节点值及缩放导数增量（米）。
     * @return 所有片段均满足当前正则性要求时为真。
     */
    bool regular(const JointPatch& patch, const JointVector& next) const {
        for (int span = patch.patch.begin; span < patch.patch.end; ++span) {
            cubic::Certificate certificate;
            const double width = model.basis.breaks[span + 1] - model.basis.breaks[span];
            if (!cubic::jacobianCertificate<3>(patch.curve(span, next), certificate,
                                               requirement.onSpan(width))) {
                return false;
            }
        }
        return true;
    }

    /**
     * @brief 判断相邻片段是否与需要折算的端部区间相交。
     * @param stencil 按当前全局段号给出的节点影响范围，右端不含。
     * @return 启用折扣且影响范围触及任一端部时为真。
     */
    bool affectsCap(const HermitePatch& stencil) const {
        return discount > 0 && (stencil.begin <= anchors[0].span || stencil.end > anchors[1].span);
    }

    /**
     * @brief 回溯联合方向，检查锚点、充分下降和全圆盘正则性。
     * @param patch 当前节点的联合优化块。
     * @param[in,out] movement 相对块初始状态的已接受联合增量（米）。
     * @param step 与当前变量同尺度的搜索方向。
     * @param decrease 当前梯度与方向的内积，须小于零。
     * @param cap_loss 本次计算须扣除的端部体积项（立方米）。
     * @param[in,out] fraction 本次节点访问内的初始步长占比，取值在零与一之间。
     * @return 已提交可行增量时为真；失败恢复原状态。
     */
    bool searchNode(const JointPatch& patch, JointVector& movement, const JointVector& step,
                    double decrease, double cap_loss, double& fraction) {
        const int node = patch.patch.node;
        const bool touches_anchor =
            (anchors[0].span >= patch.patch.begin && anchors[0].span < patch.patch.end) ||
            (anchors[1].span >= patch.patch.begin && anchors[1].span < patch.patch.end);
        const bool affects_cap = affectsCap(patch.patch);
        auto assign = [&](const JointVector& state) {
            model.jets[node] = patch.base_jet + patch.patch.scale * state.tail<worldSize>();
            model.x.segment<stateSize>(stateOffset(node)) = patch.value + state.head<stateSize>();
            model.tilts[node] = patch.tilt + state.segment<tiltSize>(stateSize);
        };
        // 端部试探必须重定位锚点，回退时同步恢复模型。

        line = patch.prepareLine(movement, step, volume, mu, std::move(line.barrier));
        line.total -= cap_loss;
        constexpr double minimumStep = 1e-10;
        constexpr double contraction = .5;
        const double predicted = line.barrier.step * fraction;
        const double initial_step =
            predicted < minimumStep && line.barrier.step >= minimumStep ? line.barrier.step : predicted;
        for (double alpha = initial_step; alpha >= minimumStep; alpha *= contraction) {
            const JointVector next = movement + alpha * step;
            metrics.joint_backtracks += alpha < initial_step;
            if (!patch.validNode(next)) {
                continue;
            }
            auto trial = anchors;
            double next_cap = cap;
            if (touches_anchor || affects_cap) {
                assign(next);
                if (touches_anchor && !std::isfinite(anchorObjective(model, model.x, trial, 1.))) {
                    assign(movement);
                    continue;
                }
                if (affects_cap) {
                    next_cap = capVolume(model, model.x, trial);
                }
            }
            const double cap_change = discount * (next_cap - cap);
            const double target = 1e-4 * alpha * decrease;
            if (!line.sufficient(alpha, cap_change, target) || !regular(patch, next)) {
                if (touches_anchor || affects_cap) {
                    assign(movement);
                }
                continue;
            }
            if (!touches_anchor && !affects_cap) {
                assign(next);
            }
            anchors = trial;
            cap = next_cap;
            movement = next;
            // 下一次从前一成功深度少一次二分处试探，仍以新锥界截断。

            fraction = std::min(1., alpha / (contraction * line.barrier.step));
            return true;
        }
        return false;
    }

    /**
     * @brief 刷新并优化当前联合节点，更新受影响的片段缓存。
     * @param[in,out] patch 待更新的局部优化块。
     * @return 无返回值；分解失败或线搜索停滞时保留最近可行状态。
     */
    void visit(JointPatch& patch) {
        const int node = patch.patch.node;
        StageTimer phase(settings.profile);
        patch.refresh(geometry);
        metrics.joint_refresh_ms += phase.elapsed();
        JointVector movement = JointVector::Zero();
        double fraction = 1;
        bool changed = false;
        const double initial_cap = cap;
        for (int iteration = 0; iteration < settings.joint_jet_steps; ++iteration) {
            JointVector gradient;
            JointMatrix hessian;
            phase.restart();
            double pressure = 0;
            JointVector cap_gradient = JointVector::Zero();
            if (affectsCap(patch.patch)) {
                cap = pullCapVolume(
                    model, model.x, anchors, discount, [&](int affected, const CapGradient& derivative) {
                        if (affected != node) {
                            return;
                        }
                        cap_gradient.head<jointNodeSize>() += patch.pull(derivative.value);
                        cap_gradient.tail<worldSize>() += patch.patch.scale * derivative.jet;
                    });
            }
            const double cap_loss = discount * (cap - initial_cap);
            const double cost = patch.objective<false>(movement, volume, mu, &gradient, &hessian,
                                                        feedback ? &pressure : nullptr, cap_loss,
                                                        &cap_gradient);
            if (!std::isfinite(cost)) {
                break;
            }
            if (feedback) {
                feedback->nodes[node].pressure = pressure;
            }
            metrics.joint_assembly_ms += phase.elapsed();
            phase.restart();

            JointVector step;
            if (!jointDirection(patch, gradient, hessian, step)) {
                break;
            }
            const double decrease = gradient.dot(step);
            if (decrease >= -1e-10) {
                break;
            }
            metrics.joint_solve_ms += phase.elapsed();
            phase.restart();
            const bool accepted = searchNode(patch, movement, step, decrease, cap_loss, fraction);
            changed |= accepted;
            metrics.joint_line_ms += phase.elapsed();
            metrics.joint_steps += accepted;
            if (!accepted) {
                break;
            }
        }

        // 只在节点确有移动时更新体积与相邻控制圆盘。

        if (changed) {
            const double gain = patch.volume(movement) - patch.old_volume - discount * (cap - initial_cap);
            if (feedback) {
                feedback->nodes[node].gain += std::max(0., gain) / volume;
            }
            volume += gain;
            for (int span = patch.patch.begin; span < patch.patch.end; ++span) {
                const auto p = patch.curve(span, movement);
                std::copy(p.begin(), p.end(), geometry.controls.begin() + 4 * span);
            }
        }
    }
};

/**
 * @brief 在选定节点间交替正反向扫描联合块。
 * @param[in,out] m 保存已接受节点值与共享导数的世界模型。
 * @param length 正的世界种子折线总弧长（米）。
 * @param options 已通过校验的几何及资源选项，长度以米计。
 * @param settings 已校验的优化配置。
 * @param[in,out] metrics 本次生成的计数和毫秒计时。
 * @param deadline 跨阶段共用的截止时间。
 * @param shared 与当前网格对应的完整支撑组，含未剪枝行。
 * @param selected_nodes 可选的逐节点选择掩码，空指针表示全选。
 * @param[in,out] feedback 联合扫描的节点收益、压力与折算体积反馈。
 * @return 完成扫描时为真；初始锚点无效时返回假，不改模型也不产生反馈。
 */
inline bool optimizeJointJets(Model& m, double length, const GeometryOptions& options,
                              const OptimizerSettings& settings, JetMetrics& metrics,
                              const Deadline& deadline, const Problem::Constraints& shared,
                              const std::vector<unsigned char>* selected_nodes = nullptr,
                              JointFeedback* feedback = nullptr) {
    StageTimer timer(settings.profile);
    auto geometry = m.geometry();
    double volume = sweptVolume(m, m.x);
    std::array<Anchor, 2> anchors;
    for (int end = 0; end < 2; ++end) {
        anchors[end].u = m.anchor_parameters[end];
    }
    if (!std::isfinite(anchorObjective(m, m.x, anchors, 1.))) {
        return false;
    }
    if (m.tilts.empty()) {
        m.tilts.assign(m.basis.count, Eigen::Vector2d::Zero());
    }
    const double discount = 1 - settings.cap_volume_weight;
    double cap = discount > 0 ? capVolume(m, m.x, anchors) : 0;
    volume -= discount * cap;
    const double mu = 1e-5 / m.basis.count;
    std::vector<JointPatch> patches;
    patches.reserve(m.basis.count);
    if (feedback) {
        feedback->nodes.resize(m.basis.count);
    }
    StageTimer phase(settings.profile);

    // 按节点索引完整支撑，正反向扫描共用构造结果。

    std::vector<std::vector<const NodalGroup*>> node_groups(m.basis.count);
    for (const auto& g : shared.groups) {
        for (int k = 0; k < g.count; ++k) {
            node_groups[g.first / stateSize + k].push_back(&g);
        }
    }
    for (int node = 0; node < m.basis.count; ++node) {
        if (selected_nodes && !(*selected_nodes)[node]) {
            continue;
        }
        patches.emplace_back(m, geometry, node, length, options, settings.jointBending(),
                             node_groups[node], true);
    }
    metrics.joint_setup_ms += phase.elapsed();
    for (const auto& p : patches) {
        metrics.joint_groups += p.groups.size();
        metrics.joint_supports += p.support_count;
    }

    // 各轮交替扫描，避免始终偏向同一端。

    JointSweep state{
        m,       geometry, anchors, volume, cap, discount, mu, settings, settings.regularity(length),
        metrics, feedback};
    for (int sweep = 0; sweep < settings.joint_sweeps; ++sweep) {
        for (size_t index = 0; index < patches.size(); ++index) {
            deadline.check();
            const size_t id = sweep % 2 ? patches.size() - 1 - index : index;
            state.visit(patches[id]);
        }
    }
    for (int end = 0; end < 2; ++end) {
        m.anchor_parameters[end] = anchors[end].u;
    }
    if (feedback) {
        feedback->volume = state.volume;
    }
    m.cacheQuadrature();
    metrics.milliseconds += timer.elapsed();
    return true;
}
} // namespace SweepCorridor::internal::h3
