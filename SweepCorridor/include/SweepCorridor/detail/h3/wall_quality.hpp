// SPDX-License-Identifier: MIT
#pragma once
#include "jets.hpp"

namespace SweepCorridor::internal::h3 {
struct CoreQuality {
    double volume = 0, bending = 0;
};

/**
 * @brief 在两锚点之间积分体积及侧壁主曲率平方和。
 * @param model 节点与共享导数一致的世界几何模型。
 * @param deadline 跨阶段共用的截止时间。
 * @return 核心体积（立方米）和无量纲弯曲积分；退化时弯曲为正无穷。
 */
inline CoreQuality coreQuality(const Model& model, const Deadline& deadline) {
    static const std::array<Eigen::Vector2d, 16> circle = [] {
        std::array<Eigen::Vector2d, 16> points;
        for (size_t i = 0; i < points.size(); ++i) {
            const double angle = 2 * std::acos(-1.) * i / points.size();
            points[i] = {std::cos(angle), std::sin(angle)};
        }
        return points;
    }();
    CoreQuality result;
    for (int i = 0; i < model.basis.count - 1; ++i) {
        deadline.check();
        const double lo = model.basis.breaks[i], h = model.basis.breaks[i + 1] - lo;
        const double a = std::max(0., (model.anchor_parameters[0] - lo) / h);
        const double b = std::min(1., (model.anchor_parameters[1] - lo) / h);
        if (b <= a) {
            continue;
        }
        const auto curve = model.curve(model.x, i);
        for (const auto& point : volumeRule) {
            const auto s = cubic::evaluate<3>(curve, a + (b - a) * point.position, 1.);
            const double weight = std::acos(-1.) * (b - a) * point.weight;
            result.volume += weight * s.shape.col(0).cross(s.shape.col(1)).dot(s.first);

            // 沿圆周采样基本形式，积分两个主曲率的平方和。

            for (const auto& z : circle) {
                const Eigen::Vector2d dz(-z.y(), z.x());
                const Vec3 u = s.first + s.shape_first * z, t = s.shape * dz, normal = u.cross(t);
                const double area2 = normal.squaredNorm(), area = std::sqrt(area2);
                if (!(area > 0)) {
                    return {0, INFINITY};
                }
                const Vec3 n = normal / area;
                const double e = n.dot(s.second + s.shape_second * z), f = n.dot(s.shape_first * dz),
                             g = -n.dot(s.shape * z);
                const double trace = (e * t.squaredNorm() - 2 * f * u.dot(t) + g * u.squaredNorm()) / area2;
                const double k2 = trace * trace - 2 * (e * g - f * f) / area2;
                result.bending += 2 * weight * area * std::max(0., k2) / circle.size();
            }
        }
    }
    return result;
}

/**
 * @brief 在副本上平滑共享导数并比较核心侧壁质量。
 * @param[in,out] model 保存已接受节点值与共享导数的世界模型。
 * @param cover 按段排序且覆盖相应几何的世界支撑平面。
 * @param length 正的世界种子折线总弧长（米）。
 * @param settings 已校验的优化配置。
 * @param[in,out] metrics 本次生成的计数和毫秒计时。
 * @param deadline 跨阶段共用的截止时间。
 * @return 无返回值；仅弯曲下降且体积损失合规时替换原模型。
 */
inline void smoothCore(Model& model, const std::vector<SupportPlane>& cover, double length,
                       const OptimizerSettings& settings, JetMetrics& metrics, const Deadline& deadline) {
    Model candidate = model;
    JetMetrics trial_metrics;
    updateJets(candidate, cover, trial_metrics, deadline, settings.profile, settings.regularity(length));
    if (!trial_metrics.accepted) {
        return;
    }

    // 只比较锚点之间的核心，避免自由延伸段影响决策。

    const auto before = coreQuality(model, deadline), after = coreQuality(candidate, deadline);
    if (after.volume >= (1 - settings.smoothing_volume_tolerance) * before.volume &&
        after.bending < before.bending) {
        model = std::move(candidate);
        metrics.core_smoothed = true;
    }
}
} // namespace SweepCorridor::internal::h3
