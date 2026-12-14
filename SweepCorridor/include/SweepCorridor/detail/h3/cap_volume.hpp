// SPDX-License-Identifier: MIT
#pragma once
#include "anchors.hpp"

namespace SweepCorridor::internal::h3 {

using CapControls = Curve<3, V9>;

/**
 * @brief 回传单个端部体积积分点的世界微分。
 * @param[in,out] gradient 四个控制圆盘的体积梯度累加器。
 * @param m 世界截面的两列形状向量（米）。
 * @param tangent 世界中心对局部段参数的一阶导数（米）。
 * @param normal 截面两轴的叉积（平方米）。
 * @param basis 局部参数下的插值和微分权重。
 * @param weight 包含积分区间缩放的非负权重。
 * @return 无返回值；按控制点顺序累加，不清空原值。
 */
inline void addCapSample(CapControls& gradient, const Mat32& m, const Vec3& tangent, const Vec3& normal,
                         const CubicWeights& basis, double weight) {
    Mat32 dm;
    dm.col(0) = m.col(1).cross(tangent);
    dm.col(1) = tangent.cross(m.col(0));
    const V9 shape_gradient = pack(Vec3::Zero(), dm);
    for (int j = 0; j < 4; ++j) {
        gradient[j] += weight * basis.value[j] * shape_gradient;
        gradient[j].head<3>() += weight * basis.first[j] * normal;
    }
}

/**
 * @brief 在非空局部区间上用五点积分计算有向体积。
 * @tparam differentiate 是否同时积分控制圆盘梯度。
 * @param p 世界控制圆盘序列（米）。
 * @param a 局部积分下限，位于单位区间。
 * @param b 局部积分上限，不小于下限且不超过一。
 * @param[in,out] gradient 四个控制圆盘的体积梯度累加器。
 * @return 该段的扫掠积分（立方米），不去除重叠。
 */
template <bool differentiate>
inline double integrateCap(const CapControls& p, double a, double b, CapControls& gradient) {
    const double pi = std::acos(-1.);
    double volume = 0;
    for (const auto& point : volumeRule) {
        const double t = a + (b - a) * point.position, weight = pi * (b - a) * point.weight;
        const auto basis = bernstein(t, 1);
        const Mat32 m = shape(applyWeights(p, basis.value));
        const Vec3 tangent = applyWeights(p, basis.first).head<3>();
        const Vec3 normal = m.col(0).cross(m.col(1));
        volume += weight * normal.dot(tangent);
        if constexpr (differentiate) {
            addCapSample(gradient, m, tangent, normal, basis, weight);
        }
    }

    return volume;
}

/**
 * @brief 对两个锚点以外的扫掠体积积分并处理移动积分限。
 * @tparam Gradient 控制圆盘梯度回调类型，空指针类型关闭微分。
 * @param model 节点与共享导数一致的世界几何模型。
 * @param x 按节点连续存放的六维状态（米）。
 * @param anchors 与模型状态对应的有序锚点，须已成功反解。
 * @param add 可选回调，按段接收四个控制圆盘的体积梯度。
 * @return 两端有向体积之和（立方米）；锚点须有非零法向推进。
 */
template <class Gradient = std::nullptr_t>
inline double capVolume(const Model& model, const Eigen::VectorXd& x, const std::array<Anchor, 2>& anchors,
                        Gradient add = nullptr) {
    constexpr bool differentiate = !std::is_same_v<Gradient, std::nullptr_t>;
    const double pi = std::acos(-1.);
    double volume = 0;
    for (int end = 0; end < 2; ++end) {
        const auto& anchor = anchors[end];
        const int first = end ? anchor.span : 0;
        const int last = end ? model.basis.count - 2 : anchor.span;

        // 只访问锚点外侧和被锚点切开的片段。

        for (int span = first; span <= last; ++span) {
            const double h = model.basis.breaks[span + 1] - model.basis.breaks[span];
            const double cut = std::clamp((anchor.u - model.basis.breaks[span]) / h, 0., 1.);
            const double a = end && span == anchor.span ? cut : 0.;
            const double b = !end && span == anchor.span ? cut : 1.;
            cubic::Curve<3, V9> gradient;
            if constexpr (differentiate) {
                for (auto& g : gradient) {
                    g.setZero();
                }
            }
            if (b > a) {
                volume += integrateCap<differentiate>(model.curve(x, span), a, b, gradient);
            }
            if constexpr (differentiate) {
                // 即使端部体积为零，移动积分限仍有隐式导数。

                if (span == anchor.span) {
                    const Section& s = anchor.section;
                    const Vec3 normal = s.shape.col(0).cross(s.shape.col(1));
                    const double longitudinal = normal.dot(s.first + s.shape_first * anchor.z);
                    const double factor = (end ? pi : -pi) * normal.dot(s.first) / longitudinal;
                    const V9 boundary = factor * pack(normal, normal * anchor.z.transpose());
                    const auto basis = bernstein(cut, 1).value;
                    for (int j = 0; j < 4; ++j) {
                        gradient[j] += basis[j] * boundary;
                    }
                }
                add(span, gradient);
            }
        }
    }
    return volume;
}

struct CapGradient {
    V9 value, jet;
};

/**
 * @brief 将端部控制圆盘微分统一回传为节点值与共享导数微分。
 * @tparam Accumulate 节点梯度累加回调类型。
 * @param model 节点与共享导数一致的世界几何模型。
 * @param values 按节点连续存放的六维状态（米）。
 * @param anchors 与模型状态对应的有序锚点，须已成功反解。
 * @param factor 仅作用于回传微分的折算系数。
 * @param accumulate 按节点累加已缩放的值和导数梯度的回调。
 * @return 未折算的两端体积（立方米）；倍率只作用于回调。
 */
template <class Accumulate>
inline double pullCapVolume(const Model& model, const Eigen::VectorXd& values,
                            const std::array<Anchor, 2>& anchors, double factor, Accumulate&& accumulate) {
    return capVolume(model, values, anchors, [&](int span, const Curve<3, V9>& control) {
        const double scale = factor * (model.basis.breaks[span + 1] - model.basis.breaks[span]) / 3;
        accumulate(span, CapGradient{factor * (control[0] + control[1]), scale * control[1]});
        accumulate(span + 1, CapGradient{factor * (control[2] + control[3]), -scale * control[2]});
    });
}
} // namespace SweepCorridor::internal::h3
