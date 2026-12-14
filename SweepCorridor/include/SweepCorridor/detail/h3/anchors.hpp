// SPDX-License-Identifier: MIT
#pragma once
#include "model.hpp"

namespace SweepCorridor::internal::h3 {
// 锚点平面反解只依赖左右两个节点，无需引入稠密约束块。

struct Anchor {
    double u = 0, plane = 0;
    int span = 0;
    Eigen::Vector2d z = Eigen::Vector2d::Zero();
    Eigen::Vector2d weights;
    Section section;
    Eigen::Matrix<double, 2, 12> derivative;
};

/**
 * @brief 以平面残差反解种子端点的归一化参数和圆盘坐标。
 * @param model 节点与共享导数一致的世界几何模型。
 * @param x 按节点连续存放的六维状态（米）。
 * @param point 有限世界坐标点（米）。
 * @param[in,out] anchor 归一化参数初猜及反解得到的锚点信息。
 * @param derivatives 是否同时计算对相邻节点的隐式导数。
 * @return 根收敛且严格在圆盘内为真；失败时丢弃试算数据。
 */
inline bool locateAnchor(const Model& model, const Eigen::VectorXd& x, const Vec3& point, Anchor& anchor,
                         bool derivatives) {
    double u = std::clamp(anchor.u, 0., 1.), fu = 0;
    Vec3 n, nd, delta;
    for (int iteration = 0; iteration < 20; ++iteration) {
        anchor.section = model.section(x, u, anchor.span, anchor.weights);
        const auto& s = anchor.section;
        n = s.shape.col(0).cross(s.shape.col(1));
        nd = s.shape_first.col(0).cross(s.shape.col(1)) + s.shape.col(0).cross(s.shape_first.col(1));
        delta = point - s.center;
        const double f = n.dot(delta);
        fu = nd.dot(delta) - n.dot(s.first);
        anchor.plane = f / n.norm();
        anchor.u = u;
        if (std::abs(anchor.plane) <= 1e-12) {
            break;
        }
        if (std::abs(fu) < 1e-15) {
            return false;
        }
        const double next = std::clamp(u - f / fu, 0., 1.);
        if (next == u) {
            return false;
        }
        u = next;
    }
    if (std::abs(anchor.plane) > 1e-8 || std::abs(fu) < 1e-15) {
        return false;
    }
    const auto& s = anchor.section;
    const auto& m = s.shape;
    const auto& md = s.shape_first;

    // 先解平面内坐标，再对根方程作隐式微分。

    const Eigen::Matrix2d gram = m.transpose() * m;
    if (gram.determinant() <= 1e-24) {
        return false;
    }
    const Eigen::Matrix2d inverse = gram.inverse();
    anchor.z = inverse * m.transpose() * delta;
    if (!derivatives) {
        return anchor.z.squaredNorm() < 1;
    }
    const Eigen::Vector2d zu = inverse * (md.transpose() * delta - m.transpose() * s.first -
                                          (md.transpose() * m + m.transpose() * md) * anchor.z);
    for (int k = 0; k < 2; ++k) {
        const Map j = model.jacobian(anchor.span + k) * anchor.weights[k];
        for (int d = 0; d < stateSize; ++d) {
            const Vec3 dc = j.col(d).head<3>();
            const Mat32 dm = shape(j.col(d));
            const Vec3 dn = dm.col(0).cross(m.col(1)) + m.col(0).cross(dm.col(1));
            const double du = -(dn.dot(delta) - n.dot(dc)) / fu;
            anchor.derivative.col(stateOffset(k) + d) =
                inverse * (dm.transpose() * delta - m.transpose() * dc -
                           (dm.transpose() * m + m.transpose() * dm) * anchor.z) +
                zu * du;
        }
    }
    return anchor.z.squaredNorm() < 1;
}

/**
 * @brief 累加两个可移动锚点的内含障碍及正半定近似曲率。
 * @param model 节点与共享导数一致的世界几何模型。
 * @param x 按节点连续存放的六维状态（米）。
 * @param[in,out] anchors 按参数升序排列的起终点锚点。
 * @param mu 非负的约束障碍系数。
 * @param[in,out] gradient 已分配的梯度累加器。
 * @param[in,out] hessian 已分配的曲率累加器，锚点项须同时请求梯度。
 * @return 无量纲障碍值；求根失败或参数逆序返回正无穷。
 */
inline double anchorObjective(const Model& model, const Eigen::VectorXd& x, std::array<Anchor, 2>& anchors,
                              double mu, Eigen::VectorXd* gradient = nullptr,
                              BlockTridiagonal* hessian = nullptr) {
    double cost = 0;
    for (int end = 0; end < 2; ++end) {
        auto& a = anchors[end];
        if (!locateAnchor(model, x, model.reference[end ? model.basis.count - 1 : 0], a,
                          gradient != nullptr)) {
            return INFINITY;
        }
        const double slack = 1 - a.z.squaredNorm();
        cost -= mu * std::log(slack);
        if (!gradient) {
            continue;
        }
        const Eigen::Matrix<double, 12, 1> d = 2 * a.derivative.transpose() * a.z;
        gradient->segment<pairSize>(stateOffset(a.span)) += mu / slack * d;
        if (!hessian) {
            continue;
        }
        // 仅曲率使用正半定近似，梯度和线搜索仍使用移动的根。

        const Eigen::Matrix<double, 12, 12> h = 2 * mu / slack * a.derivative.transpose() * a.derivative +
                                                mu / (slack * slack) * d * d.transpose();
        for (int j = 0; j < pairSize; ++j) {
            for (int k = 0; k <= j; ++k) {
                hessian->add(stateOffset(a.span) + j, stateOffset(a.span) + k, h(j, k));
            }
        }
    }
    return anchors[0].u < anchors[1].u ? cost : INFINITY;
}

/**
 * @brief 由实际截面计算端面位移约束的法向；仅无倾斜时可约去正定因子。
 * @param model 节点与共享导数一致的世界几何模型。
 * @param end 零表示起点，一表示终点。
 * @return 世界坐标下指向允许位移侧的单位向量。
 */
inline Vec3 inwardCapNormal(const Model& model, int end) {
    const int node = end ? model.basis.count - 1 : 0;
    const double sign = end ? 1. : -1.;
    if (model.tilts.empty()) {
        return sign * model.referenceNormal(node);
    }
    const Mat32 axes = model.sectionAxes(model.x, node);
    return sign * axes.col(0).cross(axes.col(1)).normalized();
}

/**
 * @brief 在牛顿度量下枚举至多两个端面的活动集。
 * @tparam Slack 间隙回调类型。
 * @tparam Solve 牛顿系统逆算子类型。
 * @param count 有效端面数，取零至二。
 * @param offsets 端面中心在变量中的标量偏移。
 * @param normals 对应端面的世界单位法向。
 * @param[in,out] step 未投影方向及其受约束的修正值。
 * @param slack 根据端面编号和候选步返回仿射间隙的回调。
 * @param solve 对给定右端应用牛顿矩阵逆的回调。
 * @return 存在满足全部线性约束的投影时为真；否则保留原方向。
 */
template <class Slack, class Solve>
inline bool projectCapStep(int count, const std::array<int, 2>& offsets, const std::array<Vec3, 2>& normals,
                           Eigen::VectorXd& step, Slack&& slack, Solve&& solve) {
    Eigen::Vector2d rhs = Eigen::Vector2d::Zero();
    int violated = 0;
    for (int i = 0; i < count; ++i) {
        rhs[i] = slack(i, step);
        if (rhs[i] < 0) {
            violated |= 1 << i;
        }
    }
    if (!violated) {
        return true;
    }

    // 只对活动端面求逆方向，不重复分解牛顿矩阵。

    std::array<Eigen::VectorXd, 2> inverse;
    const auto attempt = [&](int mask) {
        Eigen::Matrix2d schur = Eigen::Matrix2d::Identity();
        Eigen::Vector2d b = Eigen::Vector2d::Zero();
        for (int j = 0; j < count; ++j) {
            if (!(mask & (1 << j))) {
                continue;
            }
            if (!inverse[j].size()) {
                Eigen::VectorXd normal = Eigen::VectorXd::Zero(step.size());
                normal.segment<3>(offsets[j]) = normals[j];
                solve(normal, inverse[j]);
            }
            b[j] = rhs[j];
            for (int i = 0; i < count; ++i) {
                if (mask & (1 << i)) {
                    schur(i, j) = normals[i].dot(inverse[j].segment<3>(offsets[i]));
                }
            }
        }
        const Eigen::Vector2d multipliers = schur.ldlt().solve(b);
        if (!multipliers.allFinite() || multipliers.maxCoeff() > 1e-10) {
            return false;
        }
        Eigen::VectorXd candidate = step;
        for (int i = 0; i < count; ++i) {
            if (mask & (1 << i)) {
                candidate -= multipliers[i] * inverse[i];
            }
        }
        for (int i = 0; i < count; ++i) {
            if (slack(i, candidate) < -1e-9) {
                return false;
            }
        }
        step = std::move(candidate);
        return true;
    };

    // 优先使用被违反的端面，再尝试其余活动集。

    if (attempt(violated)) {
        return true;
    }
    for (int mask : {3, 1, 2}) {
        if (mask < (1 << count) && mask != violated && attempt(mask)) {
            return true;
        }
    }
    return false;
}

/**
 * @brief 计算保持端面半空间约束的步长上限。
 * @param model 节点与共享导数一致的世界几何模型。
 * @param x 按节点连续存放的六维状态（米）。
 * @param step 与当前变量同尺度的搜索方向。
 * @return 不超过一的非负步长，方向不可行时为零。
 */
inline double capStep(const Model& model, const Eigen::VectorXd& x, const Eigen::VectorXd& step) {
    double alpha = 1;
    for (int end = 0; end < 2; ++end) {
        const int offset = end ? int(x.size()) - stateSize : 0;
        const Vec3 n = inwardCapNormal(model, end);
        const double slack = n.dot(x.segment<3>(offset)), d = n.dot(step.segment<3>(offset));
        if (d < -1e-12) {
            alpha = std::min(alpha, std::max(0., slack) / -d);
        }
    }
    return alpha;
}
} // namespace SweepCorridor::internal::h3
