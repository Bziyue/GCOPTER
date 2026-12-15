#pragma once

#include <SmoothUnion/SmoothUnion.hpp>
#include <Eigen/Geometry>
#include <geometry_msgs/msg/point.hpp>
#include <visualization_msgs/msg/marker.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <future>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace gcopter::direct::smooth_mesh {

using SmoothUnion::Corridor;
using SmoothUnion::Vec3;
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
inline std::size_t planGrid(const Corridor& corridor, const Vec3& origin, double step,
                            const Budget& budget, Clock::time_point start, std::vector<GridBox>& boxes) {
    boxes.clear();
    std::size_t total = 0;
    constexpr int index_limit = std::numeric_limits<int>::max() / 2 - 1;
    for (std::size_t index = 0; index < corridor.primaryCellCount(); ++index) {
        budget.check(start);
        const auto& cell = corridor.cells()[index];
        const Vec3 low = ((cell.lower - origin) / step).array().floor();
        const Vec3 high = ((cell.upper - origin) / step).array().ceil();
        if (!(high.array() <= index_limit).all() || !(low.array() >= -index_limit).all()) {
            return 0;
        }
        const Grid lower = low.cast<int>().array() - 1;
        const Grid upper = high.cast<int>().array() + 1;
        if (std::any_of(boxes.begin(), boxes.end(), [&](const GridBox& box) {
                return (box.lower.array() <= lower.array()).all() && (box.upper.array() >= upper.array()).all();
            })) {
            continue;
        }
        std::size_t count = 1;
        for (int axis = 0; axis < lower.size(); ++axis) {
            const auto width = static_cast<std::size_t>(static_cast<std::int64_t>(upper[axis]) - lower[axis] + 1);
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
    Vec3 gradient;
};

/**
 * @brief 共享格点。四面体的边从较小端点出发只有七种非零偏移。
 * 凸体内外界确定的符号仅以正负一步占位，不向邻居传播。归一化场为 1-Lipschitz，
 * 绝对值下界超过一步才传递同号且扣除一步的下界。变号立方体内补算真实值及梯度。
 */
struct Lattice {
    double value = std::numeric_limits<double>::quiet_NaN();
    std::array<std::uint32_t, 7> cuts{};
    bool visited = false;
    bool estimated = false;
    Vec3 gradient;
};

/**
 * @brief 近单调边用端点微分做三次 Hermite 插值；高曲率或非单调边用带括区间的真实场牛顿修正。
 * @param corridor 待求零点的走廊。
 * @param inside 非正端点。
 * @param outside 正端点。
 * @return 边上的零点近似（米）。
 */
inline Vec3 interpolate(const Corridor& corridor, const Sample& inside,
                        const Sample& outside) {
    const Vec3 delta = outside.point - inside.point;
    const double rise = outside.value - inside.value;
    double fraction = -inside.value / rise;
    const double left = inside.gradient.dot(delta);
    const double right = outside.gradient.dot(delta);
    // 两端斜率接近割线时三次插值严格单调。限制三次项，避免在窄缝处用远端斜率外推。
    const double cubic = left + right - 2 * rise;
    if (std::abs(cubic) < 0.003 && std::max(std::abs(left - rise), std::abs(right - rise)) < 0.5 * rise) {
        const double quadratic = rise - left - cubic;
        for (int iteration = 0; iteration < 3; ++iteration) {
            const double value = inside.value + fraction * (left + fraction * (quadratic + fraction * cubic));
            const double slope = left + fraction * (2 * quadratic + 3 * fraction * cubic);
            fraction = std::clamp(fraction - value / slope, 0.0, 1.0);
        }
    }
    // Hermite 仅给出初值。每个返回点（包括最后一次迭代）都必须满足真实场残差。
    double lower = 0;
    double upper = 1;
    for (int iteration = 0; iteration < 64; ++iteration) {
        const Vec3 point = inside.point + fraction * delta;
        const auto jet = corridor.query(point);
        if (!std::isfinite(jet.value)) {
            throw std::runtime_error("non-finite smooth union field");
        }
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
        fraction = iteration < 4 && lower < next && next < upper ? next : (lower + upper) * 0.5;
    }
    throw std::runtime_error("smooth union edge root failed residual check");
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
 * @brief 逐行相交凸体半空间，标出不必查询解析场的稠密格点。
 * @param corridor 非空走廊，外界为认证凸体并集，内界由封顶和融合的最坏损失给出。
 * @param origin 网格原点（米）。
 * @param step 正步长（米）。
 * @param low 稠密表最小下标。
 * @param high 稠密表最大下标。
 * @param stride 稠密表三个方向的跨度。
 * @param guard 世界坐标运算的保护量（米）。
 * @param budget 提取上限。
 * @param start 本次提取起点。
 * @return 每点符号，零表示待精查，非零仅供判号，不能用于插值。
 */
inline std::vector<std::int8_t> classify(const Corridor& corridor, const Vec3& origin, double step,
                                         const Grid& low, const Grid& high,
                                         const std::array<std::size_t, 3>& stride, double guard,
                                         const Budget& budget, Clock::time_point start) {
    std::vector<std::int8_t> signs(stride[2] * (high.z() - low.z() + 1), 1);
    std::vector<SmoothUnion::Face> planes;
    std::size_t work = 0;
    for (const auto& cell : corridor.cells()) {
        budget.check(start);
        planes.clear();
        for (std::size_t i = 6; i < cell.faceCount(); ++i) {
            planes.push_back(cell.face(i));
        }
        const double margin = 2 * (corridor.blendWidth() + cell.face_width) / 3 + corridor.inset() + guard;
        const double inset = margin + 0.4 * cell.cap_width;
        const Grid begin = ((cell.lower - origin) / step).array().floor().cast<int>().matrix().cwiseMax(low);
        const Grid end = ((cell.upper - origin) / step).array().ceil().cast<int>().matrix().cwiseMin(high);
        for (int iz = begin.z(); iz <= end.z(); ++iz) {
            const double z = origin.z() + step * iz;
            for (int iy = begin.y(); iy <= end.y(); ++iy) {
                if ((++work & 255u) == 0) {
                    budget.check(start);
                }
                const double y = origin.y() + step * iy;
                double left = cell.lower.x() - guard;
                double right = cell.upper.x() + guard;
                double inner_left = cell.lower.x() + inset;
                double inner_right = cell.upper.x() - inset;
                if (y < cell.lower.y() + inset || y > cell.upper.y() - inset ||
                    z < cell.lower.z() + inset || z > cell.upper.z() - inset) {
                    inner_right = -std::numeric_limits<double>::infinity();
                }
                for (const auto& plane : planes) {
                    const double a = plane.normal.x();
                    const double b = plane.bound - plane.normal.y() * y - plane.normal.z() * z;
                    if (a > 0) {
                        right = std::min(right, (b + guard) / a);
                        inner_right = std::min(inner_right, (b - margin) / a);
                    } else if (a < 0) {
                        left = std::max(left, (b + guard) / a);
                        inner_left = std::max(inner_left, (b - margin) / a);
                    } else if (b < -guard) {
                        right = -std::numeric_limits<double>::infinity();
                    } else if (b < margin) {
                        inner_right = -std::numeric_limits<double>::infinity();
                    }
                    if (left > right) {
                        break;
                    }
                }
                if (left > right) {
                    continue;
                }
                const auto row = stride[2] * (iz - low.z()) + stride[1] * (iy - low.y());
                const int first = std::max(begin.x(), static_cast<int>(std::floor((left - origin.x()) / step)));
                const int last = std::min(end.x(), static_cast<int>(std::ceil((right - origin.x()) / step)));
                for (int ix = first; ix <= last; ++ix) {
                    const double x = origin.x() + step * ix;
                    auto& sign = signs[row + static_cast<std::size_t>(ix - low.x())];
                    if (x >= inner_left && x <= inner_right) {
                        sign = -1;
                    } else if (sign > 0) {
                        sign = 0;
                    }
                }
            }
        }
    }
    return signs;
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
inline Marker extractGrid(const Corridor& corridor, const Vec3& origin, double step,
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
    // 格点引用在稠密表和稀疏表重哈希后均有效。先记录共享边，再并行复核各交点。
    struct Corner {
        Grid index;
        const Lattice* entry;
    };
    struct Edge {
        Corner inside;
        Corner outside;
    };
    std::vector<Edge> edges;
    std::vector<std::array<std::uint32_t, 3>> triangles;
    edges.reserve(std::min({estimate / 4, budget.max_crossings, std::size_t{170000}}));
    triangles.reserve(std::min({estimate / 2, budget.max_triangles, std::size_t{340000}}));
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
    std::vector<std::int8_t> signs;
    if (extent > 0 && guard < 1e-9 && guard < 0.01 * step) {
        signs = classify(corridor, origin, step, low, high, stride, 8 * guard, budget, start);
    }
    const auto evaluate = [&](Lattice& entry, const Vec3& point) {
        const auto jet = corridor.query(point);
        if (!std::isfinite(jet.value)) {
            throw std::runtime_error("non-finite smooth union field");
        }
        entry.value = jet.value;
        entry.gradient = jet.gradient;
        entry.estimated = false;
    };
    const auto sample = [&](const Grid& index, double previous) -> Lattice& {
        auto& entry = lookup(index);
        if (std::isnan(entry.value)) {
            const int sign = signs.empty() ? 0 : signs[&entry - dense.data()];
            if (sign != 0) {
                entry.estimated = true;
                entry.value = sign * step;
            } else if (std::abs(previous) > advance) {
                entry.estimated = true;
                entry.value = previous - std::copysign(advance, previous);
            } else {
                evaluate(entry, origin + step * index.cast<double>());
            }
        }
        return entry;
    };
    const auto cut = [&](const Corner* inside, const Corner* outside) {
        const Grid delta = (inside->index - outside->index).cwiseAbs();
        const auto slot = delta.x() + 2 * delta.y() + 4 * delta.z() - 1;
        auto& id = lookup(inside->index.cwiseMin(outside->index)).cuts[slot];
        if (id == 0) {
            if (edges.size() >= budget.max_crossings ||
                edges.size() >= std::numeric_limits<std::uint32_t>::max()) {
                throw CapacityExceeded("smooth union crossing budget exceeded");
            }
            edges.push_back({*inside, *outside});
            id = static_cast<std::uint32_t>(edges.size());
        }
        return id - 1;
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
        std::array<Corner, 8> corners;
        for (std::size_t index = 0; index < corners.size(); ++index) {
            const Grid key = base + offsets[index];
            auto& entry = lookup(key);
            if (entry.estimated) {
                evaluate(entry, origin + step * key.cast<double>());
            }
            corners[index] = {key, &entry};
        }
        for (const auto& tetrahedron : tetrahedra) {
            const Corner* inside[4];
            const Corner* outside[4];
            int negative = 0;
            int positive = 0;
            for (int index : tetrahedron) {
                if (corners[index].entry->value <= 0) {
                    inside[negative++] = &corners[index];
                } else {
                    outside[positive++] = &corners[index];
                }
            }
            if (negative == 0 || positive == 0) {
                continue;
            }
            const auto first = cut(inside[0], outside[0]);
            const auto append = [&](std::uint32_t second, std::uint32_t third) {
                if (triangles.size() >= budget.max_triangles) {
                    throw CapacityExceeded("smooth union triangle budget exceeded");
                }
                triangles.push_back({first, second, third});
            };
            if (negative == 1) {
                append(cut(inside[0], outside[1]), cut(inside[0], outside[2]));
            } else if (positive == 1) {
                append(cut(inside[1], outside[0]), cut(inside[2], outside[0]));
            } else {
                const auto opposite = cut(inside[1], outside[1]);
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
    std::vector<Vec3> crossings(edges.size());
    const auto solve = [&](std::size_t begin, std::size_t end) {
        const auto endpoint = [&](const Corner& corner) {
            return Sample{corner.index, origin + step * corner.index.cast<double>(),
                          corner.entry->value, corner.entry->gradient};
        };
        for (std::size_t i = begin; i < end; ++i) {
            if ((i & 255u) == 0) {
                budget.check(start);
            }
            const auto& edge = edges[i];
            crossings[i] = interpolate(corridor, endpoint(edge.inside), endpoint(edge.outside));
        }
    };
    if (edges.size() >= 8192) {
        const auto batch = edges.size() / 3;
        auto first = std::async(std::launch::async, solve, 0, batch);
        auto second = std::async(std::launch::async, solve, batch, 2 * batch);
        solve(2 * batch, edges.size());
        first.get();
        second.get();
    } else {
        solve(0, edges.size());
    }
    mesh.points.reserve(3 * triangles.size());
    for (const auto& [first, second, third] : triangles) {
        if ((++work & 1023u) == 0) {
            budget.check(start);
        }
        const auto& edge = edges[first];
        const Vec3 outward = (edge.outside.index - edge.inside.index).cast<double>();
        appendTriangle(outward, mesh, budget.max_triangles, crossings[first], crossings[second], crossings[third]);
    }
    mesh.colors.assign(mesh.points.size(), mesh.color);
    return mesh;
}

/**
 * @brief 检查每个主段中点所在网格立方体是否至少有一个内部格点。
 * @param corridor 待采样的非空走廊。
 * @param origin 已通过网格范围预检的原点。
 * @param step 网格步长（米）。
 * @param budget 提取上限。
 * @param start 首次提取起点。
 * @param[out] missed 首个未覆盖的主段中点，用于整张网格重新对齐。
 * @return 每段都有内部样本时为真。
 */
inline bool covered(const Corridor& corridor, const Vec3& origin, double step, const Budget& budget,
                    Clock::time_point start, Vec3& missed) {
    for (std::size_t i = 0; i < corridor.primaryCellCount(); ++i) {
        budget.check(start);
        const auto& cell = corridor.cells()[i];
        const Vec3 middle = cell.first + 0.5 * (cell.last - cell.first);
        const Vec3 base = ((middle - origin) / step).array().floor();
        bool inside = false;
        for (int corner = 0; corner < 8; ++corner) {
            const Grid offset{corner & 1, (corner >> 1) & 1, corner >> 2};
            const Vec3 point = origin + step * (base + offset.cast<double>());
            if (corridor.repairField(static_cast<int>(i), point).value < 0) {
                inside = true;
                break;
            }
        }
        if (!inside) {
            missed = middle;
            return false;
        }
    }
    return true;
}

/**
 * @brief 按总面数的立方根调节三维采样工作量，再用最薄主框限制步长。
 * @param corridor 只读的 W 走廊，空走廊返回空点表。
 * @param budget 单次提取的格点、交点、三角形和时间上限。
 * @return 世界坐标三角面；预算不足或超时时抛出运行时异常。
 */
inline Marker extract(const Corridor& corridor, const Budget& budget = {}) {
    const auto start = Clock::now();
    const auto bounds = corridor.bounds();
    double width = std::numeric_limits<double>::infinity();
    for (std::size_t index = 0; index < corridor.primaryCellCount(); ++index) {
        const auto& cell = corridor.cells()[index];
        width = std::min(width, (cell.upper - cell.lower).minCoeff());
    }
    const double nominal = std::clamp(0.0185 * std::cbrt(corridor.totalFaces()), 0.16, 0.23);
    double step = std::min(nominal, width / 4);
    std::vector<GridBox> boxes;
    while (step > 0 && std::isfinite(step)) {
        const double planned_step = step;
        Vec3 origin = bounds.lower;
        auto estimate = planGrid(corridor, origin, step, budget, start, boxes);
        if (estimate > 0 || corridor.empty()) {
            // 保持各段共用同一格网，避免局部补面在拼接处产生裂缝。
            Vec3 missed;
            if (!covered(corridor, origin, step, budget, start, missed)) {
                origin = missed;
                estimate = planGrid(corridor, origin, step, budget, start, boxes);
                while (estimate > 0 && !covered(corridor, origin, step, budget, start, missed)) {
                    step *= 0.5;
                    if (!(step > 0)) {
                        throw std::runtime_error("smooth union grid step underflow");
                    }
                    estimate = planGrid(corridor, origin, step, budget, start, boxes);
                }
                if (estimate == 0) {
                    throw std::runtime_error("insufficient grid budget for narrow smooth union segments");
                }
            }
            try {
                auto mesh = extractGrid(corridor, origin, step, boxes, estimate, budget, start);
                budget.check(start);
                if (!mesh.points.empty() || corridor.empty()) {
                    return mesh;
                }
                throw std::runtime_error("missing smooth union surface");
            } catch (const CapacityExceeded&) {
                if (step < planned_step || step >= width / 2) {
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
