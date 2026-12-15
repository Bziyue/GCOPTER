#pragma once

#include <SweepCorridor/SmoothUnion.hpp>
#include <Eigen/Geometry>
#include <geometry_msgs/msg/point.hpp>
#include <visualization_msgs/msg/marker.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace gcopter::direct::smooth_mesh {

using SweepCorridor::SmoothUnionCorridor;
using SweepCorridor::Vec3;
using Grid = Eigen::Vector3i;
using Marker = visualization_msgs::msg::Marker;
using Clock = std::chrono::steady_clock;

/** @brief 单次提取的硬上限，所有降采样尝试共用同一时限。 */
struct Budget {
    std::size_t max_samples = 1800000;
    std::size_t max_crossings = 240000;
    std::size_t max_triangles = 480000;
    double timeout_ms = 2000;

    /**
     * @brief 检查包含预检和重试的累计耗时。
     * @param start 首次提取开始时刻。
     * @return 无返回值；时限无效或耗尽时中断提取。
     */
    void check(Clock::time_point start) const {
        const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start);
        if (!std::isfinite(timeout_ms) || elapsed.count() >= timeout_ms) {
            throw std::runtime_error("smooth union mesh timeout");
        }
    }
};

/** @brief 可通过增大步长重试的容量异常，超时和非有限场值不重试。 */
struct CapacityExceeded : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/** @brief 格点闭区间，亦为待遍历立方体下角的左闭右开区间。 */
struct GridBox {
    Grid lower;
    Grid upper;
};

/**
 * @brief 在分配采样表之前，去掉已覆盖的局部框并用除法预检格点乘积及累计数量。
 * @param corridor 非空走廊。
 * @param origin 全局网格原点（米）。
 * @param step 正的网格步长（米）。
 * @param budget 提取资源上限。
 * @param start 首次提取开始时刻。
 * @param[out] boxes 本轮需要遍历的局部框。
 * @return 格点数量上界；超出容量或两倍中点索引范围时返回零。
 */
inline std::size_t planGrid(const SmoothUnionCorridor& corridor, const Vec3& origin, double step,
                            const Budget& budget, Clock::time_point start, std::vector<GridBox>& boxes) {
    boxes.clear();
    std::size_t total = 0;
    constexpr int index_limit = std::numeric_limits<int>::max() / 2 - 1;
    for (std::size_t index = 0; index < corridor.primaryCellCount(); ++index) {
        budget.check(start);
        const auto& cell = corridor.cells()[index];
        const Vec3 high = ((cell.upper - origin) / step).array().ceil();
        if (!(high.array() <= index_limit).all()) {
            return 0;
        }
        const Grid lower = ((cell.lower - origin) / step).array().floor().cast<int>() - 1;
        const Grid upper = high.cast<int>().array() + 1;
        if (std::any_of(boxes.begin(), boxes.end(), [&](const GridBox& box) {
                return (box.lower.array() <= lower.array()).all() && (box.upper.array() >= upper.array()).all();
            })) {
            continue;
        }
        std::size_t count = 1;
        for (int axis = 0; axis < lower.size(); ++axis) {
            const auto width = static_cast<std::size_t>(upper[axis] - lower[axis] + 1);
            if (count > (budget.max_samples - total) / width) {
                return 0;
            }
            count *= width;
        }
        total += count;
        boxes.push_back({lower, upper});
    }
    return total;
}

/** @brief 稀疏格点的空间哈希；相邻单元共用同一套整数坐标。 */
struct GridHash {
    std::size_t operator()(const Grid& index) const {
        return (index.x() * 73856093u) ^ (index.y() * 19349663u) ^ (index.z() * 83492791u);
    }
};

/** @brief 仅在变号立方体内恢复世界坐标。 */
struct Sample {
    Grid index;
    Vec3 point;
    double value;
};

/**
 * @brief 共享格点。四面体的边从较小端点出发只有七种非零偏移。
 * 归一化场为 1-Lipschitz。绝对值下界超过一步时只传递同号且扣除一步的下界，
 * 变号立方体内插值前再补算真实值，不能用下界代替交点计算所需的端点值。
 */
struct Lattice {
    double value = std::numeric_limits<double>::quiet_NaN();
    std::array<std::uint32_t, 7> cuts{};
    bool visited = false;
    bool estimated = false;
};

/**
 * @brief 在变号边上插值。曲率大时沿边做有括区间保护的牛顿修正，不跨出四面体。
 * @param corridor 待求零点的走廊。
 * @param inside 非正端点。
 * @param outside 正端点。
 * @return 边上的零点近似（米）。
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
        if (std::abs(jet.value) < 0.0006) {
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

/**
 * @brief 按穿过首交点的变号边定向，两片共享对角线的三角形使用同一内外方向。
 * @param outward 从四面体内部格点指向外部格点的向量。
 * @param[in,out] mesh 待写入的三角面消息。
 * @param limit 允许写入的三角形总数。
 * @param first 变号边上的首交点。
 * @param second 第二个交点。
 * @param third 第三个交点。
 * @return 无返回值；跳过退化面，超限时中断本轮提取。
 */
inline void appendTriangle(const Vec3& outward, Marker& mesh, std::size_t limit,
                           const Vec3& first, Vec3 second, Vec3 third) {
    const Vec3 normal = (second - first).cross(third - first);
    if (normal.squaredNorm() == 0) {
        return;
    }
    if (mesh.points.size() / 3 >= limit) {
        throw CapacityExceeded("smooth union triangle budget exceeded");
    }
    if (normal.dot(outward) < 0) {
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
 * @brief 在预检通过的局部框并集上提取等值面，重叠部分只处理一次。
 * @param corridor 只读的 W 走廊。
 * @param origin 全局网格原点（米）。
 * @param step 本轮网格步长（米）。
 * @param boxes 本轮主单元的网格范围。
 * @param estimate 预检得到的格点数上界。
 * @param budget 提取资源上限。
 * @param start 首次提取开始时刻。
 * @return 世界坐标三角面；超限时抛出异常，不返回部分网格。
 */
inline Marker extractGrid(const SmoothUnionCorridor& corridor, const Vec3& origin, double step,
                          const std::vector<GridBox>& boxes, std::size_t estimate,
                          const Budget& budget, Clock::time_point start) {
    Marker mesh;
    mesh.ns = "smooth_union_surface";
    mesh.type = Marker::TRIANGLE_LIST;
    mesh.action = Marker::ADD;
    mesh.pose.orientation.w = 1;
    mesh.scale.x = 1;
    mesh.scale.y = 1;
    mesh.scale.z = 1;
    mesh.color.r = 0.14f;
    mesh.color.g = 0.76f;
    mesh.color.b = 0.52f;
    mesh.color.a = 0.40f;

    const std::array<Grid, 8> offsets{{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0},
                                       {0, 0, 1}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1}}};
    constexpr int tetrahedra[6][4] = {{0, 1, 3, 7}, {0, 3, 2, 7}, {0, 2, 6, 7},
                                      {0, 6, 4, 7}, {0, 4, 5, 7}, {0, 5, 1, 7}};
    Grid low = boxes.empty() ? Grid::Zero() : boxes.front().lower;
    Grid high = boxes.empty() ? Grid::Zero() : boxes.front().upper;
    for (const auto& box : boxes) {
        low = low.cwiseMin(box.lower);
        high = high.cwiseMax(box.upper);
    }
    const std::size_t dense_limit = std::min({budget.max_samples, std::vector<Lattice>().max_size(),
                                              std::size_t{4000000}});
    std::size_t extent = boxes.empty() ? 0 : 1;
    std::array<std::size_t, 3> stride{};
    for (int axis = 0; extent > 0 && axis < high.size(); ++axis) {
        stride[axis] = extent;
        const std::int64_t span = static_cast<std::int64_t>(high[axis]) - static_cast<std::int64_t>(low[axis]) + 1;
        if (span <= 0 || static_cast<std::uint64_t>(span) > dense_limit) {
            extent = 0;
            break;
        }
        const auto width = static_cast<std::size_t>(span);
        if (extent > dense_limit / width) {
            extent = 0;
            break;
        }
        extent *= width;
    }
    std::vector<Lattice> dense(extent);
    std::unordered_map<Grid, Lattice, GridHash> sparse;
    std::deque<Vec3> crossings;
    mesh.points.reserve(3 * std::min({estimate / 2, budget.max_triangles, std::size_t{240000}}));
    const auto lookup = [&](const Grid& index) -> Lattice& {
        if (extent == 0) {
            return sparse[index];
        }
        const auto x = static_cast<std::size_t>(index.x() - low.x());
        const auto y = static_cast<std::size_t>(index.y() - low.y());
        const auto z = static_cast<std::size_t>(index.z() - low.z());
        return dense[x + stride[1] * y + stride[2] * z];
    };
    const int max_index = std::max(low.cwiseAbs().maxCoeff(), high.cwiseAbs().maxCoeff());
    const double guard = 64 * std::numeric_limits<double>::epsilon() *
                         (1 + origin.cwiseAbs().maxCoeff() + step * max_index);
    const double advance = step + guard;
    const auto evaluate = [&](const Vec3& point) {
        const double value = corridor.query(point).value;
        if (!std::isfinite(value)) {
            throw std::runtime_error("non-finite smooth union field");
        }
        return value;
    };
    const auto sample = [&](const Grid& index, double previous) -> Lattice& {
        auto& entry = lookup(index);
        if (std::isnan(entry.value)) {
            if (std::abs(previous) > advance) {
                entry.estimated = true;
                entry.value = previous - std::copysign(advance, previous);
            } else {
                entry.value = evaluate(origin + step * index.cast<double>());
            }
        }
        return entry;
    };
    const auto cut = [&](const Sample* inside, const Sample* outside) -> const Vec3& {
        const Grid delta = (inside->index - outside->index).cwiseAbs();
        const auto slot = delta.x() + 2 * delta.y() + 4 * delta.z() - 1;
        auto& id = lookup(inside->index.cwiseMin(outside->index)).cuts[slot];
        if (id == 0) {
            if (crossings.size() >= budget.max_crossings ||
                crossings.size() >= std::numeric_limits<std::uint32_t>::max()) {
                throw CapacityExceeded("smooth union crossing budget exceeded");
            }
            crossings.push_back(interpolate(corridor, *inside, *outside));
            id = static_cast<std::uint32_t>(crossings.size());
        }
        return crossings[id - 1];
    };
    std::size_t work = 0;
    const auto march = [&](const Grid& base) {
        if ((++work & 255u) == 0) {
            budget.check(start);
        }
        auto& lower = sample(base, 0);
        if (lower.visited) {
            return;
        }
        lower.visited = true;
        std::array<double, 8> values;
        values[0] = lower.value;
        bool mixed = false;
        for (std::size_t index = 1; index < values.size(); ++index) {
            values[index] = sample(base + offsets[index], values[index & (index - 1)]).value;
            mixed |= (values[index] <= 0) != (lower.value <= 0);
        }
        if (!mixed) {
            return;
        }
        std::array<Sample, 8> corners;
        for (std::size_t index = 0; index < corners.size(); ++index) {
            const Grid key = base + offsets[index];
            auto& entry = lookup(key);
            const Vec3 point = origin + step * key.cast<double>();
            if (entry.estimated) {
                entry.value = evaluate(point);
                entry.estimated = false;
            }
            corners[index] = {key, point, entry.value};
        }
        for (const auto& tetrahedron : tetrahedra) {
            const Sample* inside[4];
            const Sample* outside[4];
            int negative = 0;
            int positive = 0;
            for (int index : tetrahedron) {
                if (corners[index].value <= 0) {
                    inside[negative++] = &corners[index];
                } else {
                    outside[positive++] = &corners[index];
                }
            }
            if (negative == 0 || positive == 0) {
                continue;
            }
            const auto& first = cut(inside[0], outside[0]);
            const Vec3 outward = outside[0]->point - inside[0]->point;
            const auto append = [&](const Vec3& second, const Vec3& third) {
                appendTriangle(outward, mesh, budget.max_triangles, first, second, third);
            };
            if (negative == 1) {
                append(cut(inside[0], outside[1]), cut(inside[0], outside[2]));
            } else if (positive == 1) {
                append(cut(inside[1], outside[0]), cut(inside[2], outside[0]));
            } else {
                const auto& opposite = cut(inside[1], outside[1]);
                append(opposite, cut(inside[0], outside[1]));
                append(opposite, cut(inside[1], outside[0]));
            }
        }
    };

    for (const auto& [lower, upper] : boxes) {
        for (int iz = lower.z(); iz < upper.z(); ++iz) {
            for (int iy = lower.y(); iy < upper.y(); ++iy) {
                for (int ix = lower.x(); ix < upper.x(); ++ix) {
                    march({ix, iy, iz});
                }
            }
        }
    }
    mesh.colors.assign(mesh.points.size(), mesh.color);
    return mesh;
}

/**
 * @brief 按总面数的立方根调节三维采样工作量，再用最薄主框限制步长。
 * @param corridor 只读的 W 走廊，空走廊返回空点表。
 * @param budget 单次提取的格点、交点、三角形和时间上限。
 * @return 世界坐标三角面；预算不足或超时时抛出运行时异常。
 */
inline Marker extract(const SmoothUnionCorridor& corridor, const Budget& budget = {}) {
    const auto start = Clock::now();
    const auto bounds = corridor.bounds();
    double width = std::numeric_limits<double>::infinity();
    for (std::size_t index = 0; index < corridor.primaryCellCount(); ++index) {
        const auto& cell = corridor.cells()[index];
        width = std::min(width, (cell.upper - cell.lower).minCoeff());
    }
    const double nominal = std::clamp(0.02 * std::cbrt(corridor.totalFaces()), 0.175, 0.25);
    double step = std::min(nominal, width / 4);
    std::vector<GridBox> boxes;
    const auto tryOrigin = [&](const Vec3& origin, double current_step) -> Marker {
        const auto estimate = planGrid(corridor, origin, current_step, budget, start, boxes);
        if (estimate == 0 && !corridor.empty()) {
            return {};
        }
        auto mesh = extractGrid(corridor, origin, current_step, boxes, estimate, budget, start);
        budget.check(start);
        return mesh;
    };
    while (step > 0 && std::isfinite(step)) {
        const auto estimate = planGrid(corridor, bounds.lower, step, budget, start, boxes);
        if (estimate > 0 || corridor.empty()) {
            try {
                auto mesh = extractGrid(corridor, bounds.lower, step, boxes, estimate, budget, start);
                budget.check(start);
                if (!mesh.points.empty() || corridor.empty()) {
                    return mesh;
                }
                auto aligned = tryOrigin(corridor.cells().front().first, step);
                if (!aligned.points.empty()) {
                    return aligned;
                }
            } catch (const CapacityExceeded&) {
                if (step >= width / 2) {
                    throw;
                }
            }
        }
        if (step >= width / 2) {
            break;
        }
        const double growth = estimate == 0 ? 1.125 : 1.5;
        step = std::min(step * growth, width / 2);
    }
    throw std::runtime_error("insufficient smooth union grid budget");
}

} // namespace gcopter::direct::smooth_mesh
