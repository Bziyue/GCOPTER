#pragma once

#include <SweepCorridor/SmoothUnion.hpp>
#include <Eigen/Geometry>
#include <geometry_msgs/msg/point.hpp>
#include <visualization_msgs/msg/marker.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

namespace gcopter::direct::smooth_mesh {

using SweepCorridor::SmoothUnionCorridor;
using SweepCorridor::Vec3;
using Grid = Eigen::Vector3i;
using Marker = visualization_msgs::msg::Marker;

/** @brief 稀疏格点的空间哈希；相邻单元共用同一套整数坐标。 */
struct GridHash {
    std::size_t operator()(const Grid& index) const {
        return (index.x() * 73856093u) ^ (index.y() * 19349663u) ^ (index.z() * 83492791u);
    }
};

/** @brief 格点场值及以该点为下角的立方体处理标记。 */
struct Sample {
    Grid index;
    Vec3 point;
    double value;
    bool visited = false;
};

/**
 * @brief 在变号边上插值。曲率大时沿边做有括区间保护的牛顿修正，不跨出四面体。
 * @param inside 非正端点。
 * @param outside 正端点。
 */
inline Vec3 interpolate(const SmoothUnionCorridor& corridor, const Sample& inside,
                        const Sample& outside) {
    const Vec3 delta = outside.point - inside.point;
    double fraction = -inside.value / (outside.value - inside.value);
    double lower = 0;
    double upper = 1;
    for (int iteration = 0; iteration < 4; ++iteration) {
        const Vec3 point = inside.point + fraction * delta;
        const auto jet = corridor.query(point);
        if (std::abs(jet.value) < 0.002) {
            return point;
        }
        if (jet.value > 0) {
            upper = fraction;
        } else {
            lower = fraction;
        }
        const double slope = jet.gradient.dot(delta);
        const double next = slope > 0 ? fraction - jet.value / slope : lower;
        fraction = lower < next && next < upper ? next : (lower + upper) * 0.5;
    }
    return inside.point + fraction * delta;
}

/** @brief 用面心的解析外向梯度统一绕序，跳过恰好落在零值格点上的退化面。 */
inline void appendTriangle(const SmoothUnionCorridor& corridor, Marker& mesh,
                           const Vec3& first, Vec3 second, Vec3 third) {
    const Vec3 normal = (second - first).cross(third - first);
    if (normal.squaredNorm() == 0) {
        return;
    }
    const Vec3 center = (first + second + third) / 3.0;
    if (normal.dot(corridor.query(center).gradient) < 0) {
        std::swap(second, third);
    }
    for (const Vec3& vertex : {first, second, third}) {
        auto& point = mesh.points.emplace_back();
        point.x = vertex.x();
        point.y = vertex.y();
        point.z = vertex.z();
    }
}

/**
 * @brief 仅在主单元局部框外扩一格的并集上提取 Φ=0；辅助单元与所属主单元共框。
 * @param corridor 只读的 W 走廊，空走廊返回空点表。
 * @return 世界坐标三角面，调用方负责填写消息头。
 */
inline Marker extract(const SmoothUnionCorridor& corridor) {
    Marker mesh;
    mesh.ns = "smooth_union_surface";
    mesh.type = Marker::TRIANGLE_LIST;
    mesh.action = Marker::ADD;
    mesh.pose.orientation.w = 1;
    mesh.scale.x = 1;
    mesh.scale.y = 1;
    mesh.scale.z = 1;
    mesh.color.r = 0.10f;
    mesh.color.g = 0.66f;
    mesh.color.b = 0.48f;
    mesh.color.a = 0.42f;

    const auto bounds = corridor.bounds();
    const double step = std::max(0.28, (bounds.upper - bounds.lower).maxCoeff() / 256.0);
    const std::array<Grid, 8> offsets{{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0},
                                       {0, 0, 1}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1}}};
    constexpr int tetrahedra[6][4] = {{0, 1, 3, 7}, {0, 3, 2, 7}, {0, 2, 6, 7},
                                      {0, 6, 4, 7}, {0, 4, 5, 7}, {0, 5, 1, 7}};
    std::unordered_map<Grid, Sample, GridHash> samples;
    std::unordered_map<Grid, Vec3, GridHash> crossings;
    const auto sample = [&](const Grid& index) -> Sample& {
        auto [entry, inserted] = samples.try_emplace(index);
        if (inserted) {
            const Vec3 point = bounds.lower + step * index.cast<double>();
            const double value = corridor.query(point).value;
            if (!std::isfinite(value)) {
                throw std::runtime_error("non-finite smooth union field");
            }
            entry->second = {index, point, value};
        }
        return entry->second;
    };

    /** @brief 六个四面体沿同一体对角线切分，边的两倍中点唯一标识共享交点。 */
    const auto cut = [&](const Sample* inside, const Sample* outside) -> const Vec3& {
        auto [entry, inserted] = crossings.try_emplace(inside->index + outside->index);
        if (inserted) {
            entry->second = interpolate(corridor, *inside, *outside);
        }
        return entry->second;
    };
    const auto march = [&](const Grid& base) {
        auto& origin = sample(base);
        if (origin.visited) {
            return;
        }
        origin.visited = true;
        std::array<const Sample*, 8> corners;
        corners[0] = &origin;
        bool mixed = false;
        for (std::size_t index = 1; index < corners.size(); ++index) {
            corners[index] = &sample(base + offsets[index]);
            mixed |= (corners[index]->value <= 0) != (origin.value <= 0);
        }
        if (!mixed) {
            return;
        }
        for (const auto& tetrahedron : tetrahedra) {
            const Sample* inside[4];
            const Sample* outside[4];
            int negative = 0;
            int positive = 0;
            for (int index : tetrahedron) {
                if (corners[index]->value <= 0) {
                    inside[negative++] = corners[index];
                } else {
                    outside[positive++] = corners[index];
                }
            }
            if (negative == 0 || positive == 0) {
                continue;
            }
            const auto& first = cut(inside[0], outside[0]);
            if (negative == 1) {
                appendTriangle(corridor, mesh, first, cut(inside[0], outside[1]), cut(inside[0], outside[2]));
            } else if (positive == 1) {
                appendTriangle(corridor, mesh, first, cut(inside[1], outside[0]), cut(inside[2], outside[0]));
            } else {
                const auto& opposite = cut(inside[1], outside[1]);
                appendTriangle(corridor, mesh, first, opposite, cut(inside[0], outside[1]));
                appendTriangle(corridor, mesh, first, opposite, cut(inside[1], outside[0]));
            }
        }
    };

    for (std::size_t index = 0; index < corridor.primaryCellCount(); ++index) {
        const auto& cell = corridor.cells()[index];
        const Grid lower = ((cell.lower - bounds.lower) / step).array().floor().cast<int>() - 1;
        const Grid upper = ((cell.upper - bounds.lower) / step).array().ceil().cast<int>() + 1;
        for (int iz = lower.z(); iz < upper.z(); ++iz) {
            for (int iy = lower.y(); iy < upper.y(); ++iy) {
                for (int ix = lower.x(); ix < upper.x(); ++ix) {
                    march({ix, iy, iz});
                }
            }
        }
    }
    return mesh;
}

} // namespace gcopter::direct::smooth_mesh
