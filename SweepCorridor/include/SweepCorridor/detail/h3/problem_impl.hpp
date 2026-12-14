// SPDX-License-Identifier: MIT
#pragma once
#include "problem.hpp"

namespace SweepCorridor::internal::h3 {
/**
 * @brief 选择单节点直接装配或双节点世界回传，支持仅检查严格可行性。
 * @param group 已裁剪且单节点行已预处理的支撑组。
 * @param x 按节点排列的六维状态（米）。
 * @param mu 非负的对数障碍系数。
 * @param[in,out] g 可选的全局梯度累加器，计算曲率时必须提供。
 * @param[in,out] h 可选的块三对角曲率累加器。
 * @param[in,out] cost 当前目标值，关闭计值时不变。
 * @param evaluate_cost 是否累加对数项的值。
 * @return 所有保留行严格可行时为真，否则丢弃本轮累加量。
 */
inline bool accumulateGroup(const Group& group, const Eigen::VectorXd& x, double mu, Eigen::VectorXd* g,
                            BlockTridiagonal* h, double& cost, bool evaluate_cost) {
    const bool derivatives = g, curvature = h;
    if (curvature && group.count == 1) {
        const bool feasible = evaluate_cost ? group.singleJets<true>(x, mu, *g, *h, cost)
                                            : group.singleJets<false>(x, mu, *g, *h, cost);
        if (!feasible) {
            return false;
        }
        return true;
    }

    // 双节点曲率在世界坐标中累加，最后只回传一次。

    const V9 y = group.geometry(x);
    V9 gy;
    Eigen::Matrix<double, 9, 9> hy;
    if (derivatives) {
        gy.setZero();
    }
    if (curvature) {
        hy.setZero();
        const bool feasible =
            evaluate_cost
                ? cubic::exactSupportJets<true>(group.supports, group.retained, y, mu, gy, hy, cost)
                : cubic::exactSupportJets<false>(group.supports, group.retained, y, mu, gy, hy, cost);
        if (!feasible) {
            return false;
        }
        group.accumulate(gy, hy, *g, *h);
        return true;
    }

    // 不需要曲率时仅检查各行松弛和可选的一阶项。

    for (size_t id = 0; id < group.retained; ++id) {
        const auto& support = group.supports[id];
        const Vec3 v = support.project(y);
        const double slack = v[0] * v[0] - v.tail<2>().squaredNorm();
        if (v[0] <= 0 || slack <= 0) {
            return false;
        }
        if (evaluate_cost) {
            cost -= mu * std::log(slack);
        }
        if (derivatives) {
            support.addGradient((2 * mu / slack) * v, gy);
        }
    }
    if (derivatives) {
        group.accumulateGradient(gy, *g);
    }
    return true;
}

/**
 * @brief 计算全局二次能量和内点障碍，不含体积与锚点。
 * @param x 按节点连续存放的六维状态（米）。
 * @param mu 非负的约束障碍系数。
 * @param[out] g 可选的全局节点梯度，空指针表示不输出。
 * @param[out] h 可选的全局块三对角曲率，空指针表示不输出。
 * @param evaluate_cost 是否计算目标值，关闭时仍检查严格可行性。
 * @return 目标值，关闭计值时为零；约束不可行时为正无穷。
 */
inline double Problem::objective(const Eigen::VectorXd& x, double mu, Eigen::VectorXd* g,
                                 BlockTridiagonal* h, bool evaluate_cost) const {
    Eigen::VectorXd scratch;
    if (h && !g) {
        g = &scratch;
    }
    const bool derivatives = g, curvature = h;
    const auto qx = quadratic.multiply(x);
    double cost = evaluate_cost ? .5 * x.dot(qx) + linear.dot(x) : 0;
    if (derivatives) {
        *g = qx + linear;
    }
    if (curvature) {
        // 复用上轮分配的均衡和分解缓冲。

        h->assign(quadratic);
    }
    for (int i = 0; i < model.basis.count; ++i) {
        BarrierJet radius;
        if (!radiusBarrier(x.segment<stateSize>(stateOffset(i)), options,
                           settings.area_weight * model.basis.weight(i), mu, radius, evaluate_cost,
                           derivatives, curvature)) {
            return INFINITY;
        }
        cost += radius.value;
        if (derivatives) {
            g->segment<3>(stateOffset(i) + radiusXX) += radius.gradient;
        }
        if (curvature) {
            h->diagonal[i].bottomRightCorner<3, 3>() += radius.hessian;
        }
        const Vec3 d = x.segment<3>(stateOffset(i));
        const double gap = options.max_offset * options.max_offset - d.squaredNorm();
        if (gap <= 0) {
            return INFINITY;
        }
        if (evaluate_cost) {
            cost -= mu * std::log(gap);
        }
        if (derivatives) {
            g->segment<3>(stateOffset(i)) += 2 * mu / gap * d;
            if (curvature) {
                const Vec3 q = d / gap;
                const Eigen::Matrix3d v =
                    2 * mu / gap * Eigen::Matrix3d::Identity() + 4 * mu * q * q.transpose();
                h->diagonal[i].topLeftCorner<3, 3>() += v;
            }
        }
    }

    // 冻结导数时，只使用经过冗余证明的有效前缀。

    for (const auto& group : geometry->groups) {
        if (!accumulateGroup(group, x, mu, g, h, cost, evaluate_cost)) {
            return INFINITY;
        }
    }
    // 障碍递减后仍保留纵向推进正则，防止节点间距塌缩。

    const double cut_mu = mu + settings.progress_weight / model.basis.count;
    for (const auto& c : cuts) {
        const Vec3 v = c.value(x);
        const double slack = v[0] * v[0] - v.tail<2>().squaredNorm();
        if (v[0] <= 0 || slack <= 0) {
            return INFINITY;
        }
        if (evaluate_cost) {
            cost -= cut_mu * std::log(slack);
        }
        if (curvature) {
            c.accumulate(v, cut_mu, slack, *g, *h);
        } else if (derivatives) {
            const Vec3 signed_v(-v[0], v[1], v[2]);
            g->segment<pairSize>(stateOffset(c.node)).noalias() +=
                (2 * cut_mu / slack) * c.map.transpose() * signed_v;
        }
    }
    return cost;
}

/**
 * @brief 沿给定方向缓存二次目标和各锥障碍的线搜索系数。
 * @param x 按节点连续存放的六维状态（米）。
 * @param direction 与节点状态同维的搜索方向（米）。
 * @param mu 非负的约束障碍系数。
 * @param line 可移入的前一轮工作区，旧方向上的全部系数均作废。
 * @return 带可行步长上限的模型；起点必须严格可行。
 */
inline LineModel Problem::prepareLine(const Eigen::VectorXd& x, const Eigen::VectorXd& direction,
                                      double mu, LineModel line) const {
    line.reset(geometry->retained + cuts.size(), model.basis.count);
    line.linear = direction.dot(quadratic.multiply(x) + linear);
    line.quadratic = .5 * direction.dot(quadratic.multiply(direction));
    for (int node = 0; node < model.basis.count; ++node) {
        line.appendNode(x.segment<stateSize>(stateOffset(node)),
                        direction.segment<stateSize>(stateOffset(node)), options,
                        settings.area_weight * model.basis.weight(node), mu);
    }
    for (const auto& group : geometry->groups) {
        const V9 y = group.geometry(x);
        const V9 d = group.direction(direction);
        for (size_t j = 0; j < group.retained; ++j) {
            const auto& p = group.supports[j];
            const Vec3 v = p.project(y);
            line.append(coneBoundary(v, p.projectDirection(d)), mu);
        }
    }
    for (const auto& c : cuts) {
        const Vec3 v = c.value(x), d = c.map * direction.segment<pairSize>(stateOffset(c.node));
        line.append(coneBoundary(v, d), mu + settings.progress_weight / model.basis.count);
    }
    line.finish();
    return line;
}

} // namespace SweepCorridor::internal::h3
