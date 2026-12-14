// SPDX-License-Identifier: MIT
#pragma once
#include "GeometryData.hpp"
#include "SupportPlane.hpp"
#include <limits>

namespace SweepCorridor::internal::cubic {
struct Certificate {
    bool support = true, jacobian = true;
    int support_failed = 0, jacobian_failed = 0, support_leaves = 0, jacobian_leaves = 0;
    int support_depth = 0, jacobian_depth = 0;
    double support_residual = -INFINITY, cone_relative_margin = INFINITY;

    /**
     * @brief 汇总连续支撑和正则性证书的结论。
     * @return 两类检查均通过时为真，不代表已复查原始障碍。
     */
    bool safe() const {
        return support && jacobian;
    }
};

inline double supportResidual(const V9& disk, const Vec3& normal, double bound) {
    return (normal.dot(disk.head<3>()) - bound) + (shape(disk).transpose() * normal).norm();
}

/**
 * @brief 由控制圆盘凸包估计半空间最大违反量。
 * @tparam D 原始几何或所传系数曲线的次数，须与控制点数匹配。
 * @param p 世界控制圆盘序列（米）。
 * @param normal 世界支撑平面外法向。
 * @param bound 世界支撑平面的上界，单位法向下为米。
 * @return 有符号上界（单位法向下为米），非正表示满足支撑。
 */
template <int D> inline double supportBound(const Curve<D, V9>& p, const Vec3& normal, double bound) {
    double violation = -INFINITY;
    for (const auto& v : p) {
        const double residual = supportResidual(v, normal, bound);
        if (!std::isfinite(residual)) {
            return INFINITY;
        }
        violation = std::max(violation, residual);
    }
    return violation;
}

/**
 * @brief 对限制后的曲线递归证明全圆盘支撑。
 * @tparam D 原始几何或所传系数曲线的次数，须与控制点数匹配。
 * @param p 世界控制圆盘序列（米）。
 * @param n 世界支撑平面的单位外法向。
 * @param b 世界半空间偏置（米）。
 * @param budget 不小于当前深度的最大细分深度。
 * @param[in,out] r 累计证书的最坏裕量、叶数与递归深度。
 * @param depth 当前细分深度，从零开始。
 * @return 所有叶均满足容差才为真；深度耗尽而未证实时为假。
 */
template <int D>
inline bool supportCertificate(const Curve<D, V9>& p, const Vec3& n, double b, int budget, Certificate& r,
                               int depth = 0) {
    const double violation = supportBound<D>(p, n, b);
    r.support_depth = std::max(r.support_depth, depth);
    if (!std::isfinite(violation) || violation <= 1e-9 || depth == budget) {
        ++r.support_leaves;
        r.support_residual = std::max(r.support_residual, violation);
        return violation <= 1e-9;
    }
    // 端点越界无法通过内部细分修复。

    if (supportResidual(p.front(), n, b) > 1e-9 || supportResidual(p.back(), n, b) > 1e-9) {
        ++r.support_leaves;
        r.support_residual = std::max(r.support_residual, violation);
        return false;
    }
    const auto halves = split<D>(p);
    const bool a = supportCertificate<D>(halves.first, n, b, budget, r, depth + 1);
    const bool c = supportCertificate<D>(halves.second, n, b, budget, r, depth + 1);
    return a && c;
}

/**
 * @brief 用伯恩斯坦乘积构造局部参数下的雅可比锥多项式。
 * @tparam D 原始几何或所传系数曲线的次数，须与控制点数匹配。
 * @param p 世界控制圆盘序列（米）。
 * @param[out] section_normals 可选的未归一化截面法向控制系数（平方米）。
 * @return 轴向及两个倾斜分量的控制系数（立方米）。
 */
template <int D>
inline Curve<3 * D - 1, Vec3> jacobianCoefficients(const Curve<D, V9>& p,
                                                   Curve<2 * D, Vec3>* section_normals = nullptr) {
    static constexpr auto weights = [] {
        struct Products {
            std::array<std::array<double, D + 1>, D + 1> normal{};
            std::array<std::array<double, 2 * D + 1>, D> cone{};
        } product;
        for (int j = 0; j <= D; ++j) {
            for (int k = 0; k <= D; ++k) {
                product.normal[j][k] = binomial(D, j) * binomial(D, k) / binomial(2 * D, j + k);
            }
        }
        for (int j = 0; j < D; ++j) {
            for (int k = 0; k <= 2 * D; ++k) {
                product.cone[j][k] =
                    D * binomial(D - 1, j) * binomial(2 * D, k) / binomial(3 * D - 1, j + k);
            }
        }
        return product;
    }();

    // 先计算截面法向多项式，再与三通道导数做乘积。

    Curve<2 * D, Vec3> storage;
    auto& normals = section_normals ? *section_normals : storage;
    Curve<3 * D - 1, Vec3> cone;
    for (auto& v : normals) {
        v.setZero();
    }
    for (auto& v : cone) {
        v.setZero();
    }
    for (int j = 0; j <= D; ++j) {
        for (int k = 0; k <= D; ++k) {
            normals[j + k] += weights.normal[j][k] *
                              p[j].template segment<3>(3).cross(p[k].template tail<3>());
        }
    }
    for (int j = 0; j < D; ++j) {
        const V9 difference = p[j + 1] - p[j];
        const Mat32 axes = shape(difference);
        for (int k = 0; k <= 2 * D; ++k) {
            const Vec3 n = weights.cone[j][k] * normals[k];
            cone[j + k][0] += difference.head<3>().dot(n);
            cone[j + k].template tail<2>() += axes.transpose() * n;
        }
    }
    return cone;
}

/**
 * @brief 按统一尺度递归证明雅可比锥的严格内含性。
 * @tparam D 原始几何或所传系数曲线的次数，须与控制点数匹配。
 * @param p 雅可比锥的伯恩斯坦系数（立方米）。
 * @param epsilon 严格内点的正绝对裕量（立方米）。
 * @param scale 非退化锥的正归一化尺度（立方米）。
 * @param[in,out] r 累计证书的最坏裕量、叶数与递归深度。
 * @param depth 当前细分深度，从零开始。
 * @return 整段可证时为真；端点越界或深度耗尽返回假。
 */
template <int D>
inline bool coneCertificate(const Curve<D, Vec3>& p, double epsilon, double scale, Certificate& r,
                            int depth = 0) {
    double gap = INFINITY;
    for (const auto& v : p) {
        gap = std::min(gap, v[0] - v.template tail<2>().norm());
    }
    r.jacobian_depth = std::max(r.jacobian_depth, depth);
    if (gap > epsilon) {
        ++r.jacobian_leaves;
        r.cone_relative_margin = std::min(r.cone_relative_margin, gap / scale);
        return true;
    }
    if (depth == 12 || p.front()[0] - p.front().template tail<2>().norm() <= epsilon ||
        p.back()[0] - p.back().template tail<2>().norm() <= epsilon) {
        ++r.jacobian_leaves;
        r.cone_relative_margin = std::min(r.cone_relative_margin, gap / scale);
        return false;
    }
    const auto halves = split<D>(p);
    const bool a = coneCertificate<D>(halves.first, epsilon, scale, r, depth + 1);
    const bool b = coneCertificate<D>(halves.second, epsilon, scale, r, depth + 1);
    return a && b;
}

/** 逐点模式按各 Bernstein 系数约束整张截面相对中心轴的裕量。 */
struct JacobianRequirement {
    double margin;
    bool pointwise;
    double min_axis_travel;

    /**
     * @brief 配置相对裕量模式和额外法向推进下界。
     * @param relative 相对雅可比下界，无量纲。
     * @param disk_relative 是否按每个截面的中心雅可比归一化。
     * @param travel 非负法向推进阈值（米每单位参数），零表示不附加限制。
     * @return 无返回值；相对裕量应在零与一之间。
     */
    JacobianRequirement(double relative = 1e-9, bool disk_relative = false, double travel = 0)
        : margin(relative), pointwise(disk_relative), min_axis_travel(travel) {
    }

    /**
     * @brief 将全局参数上的法向速度要求换算至局部段参数。
     * @param width 正的归一化参数段宽。
     * @return 仅推进下界乘以段宽的新副本，不得重复缩放。
     */
    JacobianRequirement onSpan(double width) const {
        return {margin, pointwise, min_axis_travel * width};
    }
};

/**
 * @brief 递归验证每个截面相对其中心雅可比的裕量。
 * @tparam D 原始几何或所传系数曲线的次数，须与控制点数匹配。
 * @param cone 当前段的雅可比锥控制系数（立方米）。
 * @param epsilon 严格内点的正绝对裕量（立方米）。
 * @param margin 相对雅可比下界，无量纲。
 * @param[in,out] r 累计证书的最坏裕量、叶数与递归深度。
 * @param depth 当前细分深度，从零开始。
 * @return 全部叶节点严格可证时为真；无法证明时为假。
 */
template <int D>
inline bool diskConeCertificate(const Curve<D, Vec3>& cone, double epsilon, double margin, Certificate& r,
                                int depth = 0) {
    double max_ratio2 = 0;
    bool interior = true;
    auto valid = [&](double axis, double tilt2) {
        const double allowed = std::min(axis - epsilon, (1 - margin) * axis);
        return allowed > 0 && tilt2 < allowed * allowed;
    };
    for (const auto& v : cone) {
        const double tilt2 = v.template tail<2>().squaredNorm();
        interior = valid(v[0], tilt2) && interior;
        max_ratio2 = std::max(max_ratio2, v[0] > 0 ? tilt2 / (v[0] * v[0]) : INFINITY);
    }
    r.jacobian_depth = std::max(r.jacobian_depth, depth);
    if (interior || depth == 12 || !valid(cone.front()[0], cone.front().template tail<2>().squaredNorm()) ||
        !valid(cone.back()[0], cone.back().template tail<2>().squaredNorm())) {
        ++r.jacobian_leaves;
        r.cone_relative_margin = std::min(r.cone_relative_margin, 1 - std::sqrt(max_ratio2));
        return interior;
    }

    // 系数界不足时二分；两侧均参与最坏裕量统计。

    const auto halves = split<D>(cone);
    const bool left = diskConeCertificate<D>(halves.first, epsilon, margin, r, depth + 1);
    const bool right = diskConeCertificate<D>(halves.second, epsilon, margin, r, depth + 1);
    return left && right;
}

/**
 * @brief 确定数值尺度并按指定相对模式验证雅可比锥。
 * @tparam D 原始几何或所传系数曲线的次数，须与控制点数匹配。
 * @param cone 当前段的雅可比锥控制系数（立方米）。
 * @param[in,out] r 累计证书的最坏裕量、叶数与递归深度。
 * @param requirement 已换算至当前局部段参数的正则性要求。
 * @return 非退化且满足整段裕量时为真。
 */
template <int D>
inline bool certifyJacobianCone(const Curve<D, Vec3>& cone, Certificate& r,
                                JacobianRequirement requirement) {
    double scale2 = 0;
    for (const auto& v : cone) {
        scale2 = std::max(scale2, v.squaredNorm());
    }
    const double scale = std::sqrt(scale2);
    if (!(scale > 1e-18) || !std::isfinite(scale)) {
        return false;
    }
    if (requirement.pointwise) {
        return diskConeCertificate<D>(cone, std::max(1e-18, 1e-9 * scale), requirement.margin, r);
    }
    return coneCertificate<D>(cone, std::max(1e-18, scale * requirement.margin), scale, r);
}

/**
 * @brief 比较中心雅可比下界与法向面积上界，按需同步二分。
 * @tparam D 原始几何或所传系数曲线的次数，须与控制点数匹配。
 * @param cone 当前段的雅可比锥控制系数（立方米）。
 * @param normals 与锥同区间的截面法向多项式（平方米）。
 * @param travel 非负法向推进阈值（米每单位参数），零表示不附加限制。
 * @param depth 当前细分深度，从零开始。
 * @return 全段单位法向推进严格超过要求时为真，未证实时为假。
 */
template <int D>
inline bool centerProgressCertificate(const Curve<3 * D - 1, Vec3>& cone, const Curve<2 * D, Vec3>& normals,
                                      double travel, int depth = 0) {
    double min_axis = INFINITY, max_area2 = 0;
    for (const auto& q : cone) {
        min_axis = std::min(min_axis, q[0]);
    }
    for (const auto& n : normals) {
        max_area2 = std::max(max_area2, n.squaredNorm());
    }

    // 通过平方比较消除单位法向归一化中的开方。

    const double scale2 = travel * travel;
    if (min_axis > 0 && min_axis * min_axis > scale2 * max_area2) {
        return true;
    }
    auto valid = [&](const Vec3& q, const Vec3& n) {
        return q[0] > 0 && q[0] * q[0] > scale2 * n.squaredNorm();
    };
    if (depth == 12 || !valid(cone.front(), normals.front()) || !valid(cone.back(), normals.back())) {
        return false;
    }
    const auto q = split<3 * D - 1>(cone), n = split<2 * D>(normals);
    return centerProgressCertificate<D>(q.first, n.first, travel, depth + 1) &&
           centerProgressCertificate<D>(q.second, n.second, travel, depth + 1);
}

/**
 * @brief 验证一个局部参数片段的雅可比与可选法向推进。
 * @tparam D 原始几何或所传系数曲线的次数，须与控制点数匹配。
 * @param p 世界控制圆盘序列（米）。
 * @param[in,out] r 累计证书的最坏裕量、叶数与递归深度。
 * @param requirement 已换算至当前局部段参数的正则性要求。
 * @return 锥裕量和启用的推进下界均可证时为真。
 */
template <int D>
inline bool jacobianCertificate(const Curve<D, V9>& p, Certificate& r,
                                JacobianRequirement requirement = {}) {
    Curve<2 * D, Vec3> normals;
    const auto cone = jacobianCoefficients<D>(p, requirement.min_axis_travel > 0 ? &normals : nullptr);
    return certifyJacobianCone<3 * D - 1>(cone, r, requirement) &&
           (requirement.min_axis_travel <= 0 ||
            centerProgressCertificate<D>(cone, normals, requirement.min_axis_travel));
}

/**
 * @brief 逐条核验给定支撑并逐段核验全圆盘正则性。
 * @param g 与节点布局对应的世界分段几何（米）。
 * @param cover 按段排序且覆盖相应几何的世界支撑平面。
 * @param support_depth 非负的支撑证书细分深度上限。
 * @param requirement 全局归一化参数下尚未乘段宽的正则性要求。
 * @return 含最坏裕量和失败计数的证书，不验证障碍覆盖完整性。
 */
inline Certificate certify(const Geometry& g, const std::vector<detail::SupportPlane>& cover,
                           int support_depth = 9, JacobianRequirement requirement = {}) {
    Certificate out;
    Curve<3, V9> restricted;
    const detail::SupportPlane* previous = nullptr;
    for (const auto& c : cover) {
        if (c.span < 0 || static_cast<std::size_t>(c.span) >= g.pieces() || !c.normal.allFinite() ||
            !std::isfinite(c.bound) || !(0 <= c.begin && c.begin <= c.end && c.end <= 1)) {
            out.support = false;
            ++out.support_failed;
            out.support_residual = INFINITY;
            return out;
        }
        // 同一子区间的平面共享控制圆盘，仍逐面、逐叶核验并累计裕量。

        if (!previous || c.span != previous->span || c.begin != previous->begin || c.end != previous->end) {
            restricted = restrictCurve<3>(g.curve(c.span), c.begin, c.end);
            previous = &c;
        }
        const bool ok = supportCertificate<3>(restricted, c.normal, c.bound, support_depth, out);
        out.support_failed += !ok;
    }

    // 按实际参数宽度换算推进要求，每段只缩放一次。

    for (int i = 0; i < int(g.pieces()); ++i) {
        const bool ok =
            jacobianCertificate<3>(g.curve(i), out, requirement.onSpan(g.breaks[i + 1] - g.breaks[i]));
        out.jacobian_failed += !ok;
    }
    out.support = out.support_failed == 0;
    out.jacobian = out.jacobian_failed == 0;
    return out;
}
} // namespace SweepCorridor::internal::cubic
