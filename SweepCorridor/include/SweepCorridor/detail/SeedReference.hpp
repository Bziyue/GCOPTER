#pragma once
#include "CubicBasis.hpp"
#include "GeometryImpl.hpp"
#include "ObstacleIndex.hpp"
#include "SupportPrimitives.hpp"

namespace SweepCorridor::internal::cubic {

/** 仅为 Hermite 节点提供初始值和一阶导数，不参与走廊优化。 */
struct SeedReference {
    CubicBasis basis;
    std::vector<Vec3> reference;
    std::vector<Mat32> frames;
    Eigen::VectorXd radii;

    explicit SeedReference(const std::vector<double>& breaks)
        : basis(breaks), reference(basis.count), frames(basis.count),
          radii(Eigen::VectorXd::Zero(6 * basis.count)) {}

    /** 按弧长采样种子，平滑切向量并平行移动截面标架。 */
    static SeedReference fromSeed(const std::vector<Vec3>& seed, double spacing,
                                  double radius, double smoothing,
                                  std::vector<double> breaks = {}) {
        std::vector<double> arc(seed.size(), 0);
        std::vector<Vec3> moment(seed.size(), Vec3::Zero());
        for (size_t index = 1; index < seed.size(); ++index) {
            const Vec3 edge = seed[index] - seed[index - 1];
            arc[index] = arc[index - 1] + edge.norm();
            moment[index] = moment[index - 1] + .5 * (arc[index] + arc[index - 1]) * edge;
        }
        const double length = arc.back();
        if (breaks.empty()) {
            const int segments = std::max(1, int(std::ceil(length / spacing)));
            for (int index = 0; index <= segments; ++index)
                breaks.push_back(double(index) / segments);
        }
        SeedReference out(breaks);
        auto segment = [&](double distance) {
            const auto right = std::upper_bound(arc.begin(), arc.end(), distance);
            return std::clamp(int(right - arc.begin()) - 1, 0, int(seed.size()) - 2);
        };
        auto integral = [&](double distance) {
            distance = std::clamp(distance, 0., length);
            const int edge = segment(distance);
            const Vec3 displacement = (distance - arc[edge]) / (arc[edge + 1] - arc[edge]) *
                                      (seed[edge + 1] - seed[edge]);
            return std::make_pair(Vec3(seed[edge] - seed[0] + displacement),
                                  Vec3(moment[edge] + .5 * (distance + arc[edge]) * displacement));
        };

        Vec3 previous = Vec3::Zero();
        Vec3 axis = Vec3::Zero();
        for (int node = 0; node < out.basis.count; ++node) {
            const double distance = length * out.basis.greville(node);
            const int edge = segment(distance);
            out.reference[node] = seed[edge] + (distance - arc[edge]) / (arc[edge + 1] - arc[edge]) *
                                  (seed[edge + 1] - seed[edge]);
            Vec3 tangent = (seed[edge + 1] - seed[edge]).normalized();
            if (smoothing > 0) {
                const auto left = integral(distance - smoothing);
                const auto center = integral(distance);
                const auto right = integral(distance + smoothing);
                const Vec3 average = (1 - distance / smoothing) * (center.first - left.first) +
                                     (center.second - left.second) / smoothing +
                                     (1 + distance / smoothing) * (right.first - center.first) -
                                     (right.second - center.second) / smoothing;
                if (average.dot(tangent) > .15 * average.norm())
                    tangent = average.normalized();
            }
            if (!node) {
                axis = tangent.unitOrthogonal();
            } else {
                axis = Eigen::Quaterniond::FromTwoVectors(previous, tangent) * axis;
                axis -= tangent * tangent.dot(axis);
                axis.normalize();
            }
            out.frames[node].col(0) = axis;
            out.frames[node].col(1) = tangent.cross(axis);
            previous = tangent;
            out.radii[6 * node + 3] = out.radii[6 * node + 5] = radius;
        }
        return out;
    }

    /** 依次累加非零提取系数，保持参考曲线的浮点求值顺序。 */
    Geometry geometry() const {
        std::vector<V9> values(basis.count);
        for (int node = 0; node < basis.count; ++node)
            values[node] = pack(reference[node] + radii.segment<3>(6 * node),
                                frames[node] * matrix(radii, node));
        Geometry result;
        result.breaks = basis.breaks;
        result.controls.resize(4 * basis.spans.size());
        constexpr int begin[4] = {0, 1, 1, 1};
        constexpr int end[4] = {3, 3, 3, 4};
        for (size_t index = 0; index < basis.spans.size(); ++index) {
            const auto& span = basis.spans[index];
            for (int row = 0; row < 4; ++row) {
                auto& control = result.controls[4 * index + row];
                control.setZero();
                for (int col = begin[row]; col < end[row]; ++col)
                    control += span.extraction(row, col) * values[span.ids[col]];
            }
        }
        return result;
    }
};

/** 用世界边界和邻近原始障碍物的净空设置初始截面半径。 */
inline void clearanceInitialization(SeedReference& model, const ObstacleIndex& index,
                                    const Bounds& bounds, const GeometryOptions& options,
                                    double fraction) {
    const double pad = options.robot_radius + options.safety_margin + options.certificate_margin;
    std::vector<int> ids;
    for (int node = 0; node < model.basis.count; ++node) {
        const auto& center = model.reference[node];
        double radius = std::min({options.local_range, .9 * options.max_radius,
                                  (center - bounds.lower).minCoeff() - pad,
                                  (bounds.upper - center).minCoeff() - pad});
        const double reach = radius + pad;
        index.query(center - Vec3::Constant(reach), center + Vec3::Constant(reach), ids);
        for (int id : ids)
            radius = std::min(radius, index.pointDistance(id, center) - pad);
        model.radii[6 * node + 3] = model.radii[6 * node + 5] =
            std::max(options.min_radius * 1.1, fraction * radius);
    }
}
}
