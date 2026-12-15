#pragma once

#include "Inflation.hpp"
#include <utility>

namespace SmoothUnion::detail {

/**
 * @brief 校验输入、合并连续重复点并预检原始实体对闭线段的碰撞。
 * @param scene 参数有效的构造场景，时限从公开入口开始计算。
 * @param seed 世界种子折线（米）。
 * @param bounds 世界轴对齐边界（米）。
 * @return 至少两个相异连续点；非法输入、碰撞、净空不足或超时则中断。
 */
inline std::vector<Vec3> preflight(const Scene& scene, const std::vector<Vec3>& seed, const Bounds& bounds) {
    if (!bounds.lower.allFinite() || !bounds.upper.allFinite() ||
        (bounds.lower.array() >= bounds.upper.array()).any() || !(bounds.upper - bounds.lower).allFinite()) {
        throw Failure{Status::InvalidInput, "invalid world bounds"};
    }
    constexpr double duplicate_distance = 1e-10;
    std::vector<Vec3> path;
    for (const auto& point : seed) {
        scene.deadline.check();
        if (!point.allFinite()) {
            throw Failure{Status::InvalidInput, "non-finite seed"};
        }
        if (path.empty() || (point - path.back()).norm() > duplicate_distance) {
            path.push_back(point);
        }
    }
    if (path.size() < 2) {
        throw Failure{Status::InvalidInput, "seed has no nonzero edge"};
    }

    // 先按机体和安全距离判断碰撞，证书所需附加净空在裁面时单独检查。

    const auto sum = upperSum(scene.options.robot_radius, scene.options.safety_margin);
    const auto rounded = static_cast<double>(sum);
    const double padding = rounded < sum ? std::nextafter(rounded, infinity) : rounded;
    for (std::size_t index = 1; index < path.size(); ++index) {
        scene.deadline.check();
        if (!std::isfinite((path[index] - path[index - 1]).squaredNorm())) {
            throw Failure{Status::InvalidInput, "seed length overflow"};
        }
        const bool free = scene.map.segmentFree(path[index - 1], path[index], padding, &scene.deadline);
        scene.deadline.check();
        if (!free) {
            throw Failure{Status::SeedCollision, "seed intersects an inflated obstacle"};
        }
    }
    return path;
}

/**
 * @brief 在弧长上限内尝试合并方向相近的短边，实际可行性须逐顶点复核。
 * @param path 经预检的种子折线。
 * @param index 第一条边的终点序号。
 * @param scene 生成参数与时限。
 * @return 待试的保护段终点序号，长边或折返时不合并。
 */
inline std::size_t spanEnd(const std::vector<Vec3>& path, std::size_t index, const Scene& scene) {
    const Vec3 direction = path[index] - path[index - 1];
    double length = direction.norm();
    const Vec3 tangent = direction / length;
    const double limit = std::min(scene.options.local_progress, 3.3 * length);
    while (length < limit && index + 1 < path.size()) {
        scene.deadline.check();
        const Vec3 next = path[index + 1] - path[index];
        const double step = next.norm();
        if (step > limit - length || next.dot(tangent) < 0.8 * step) {
            break;
        }
        length += step;
        ++index;
    }
    return index;
}

/**
 * @brief 按推进上限拆分原种子边，每段在扣除净空的世界框中独立构造主单元。
 * @param scene 有效场景及本次预算。
 * @param path 通过预检的非退化世界折线（米）。
 * @param bounds 有效世界边界（米）。
 * @param[out] cache 供同框视点复用的候选前缀，超出缓存预算时重新查询。
 * @return 按路径排列的主单元；容量、净空、数值或时限不满足时中断。
 */
inline std::vector<Draft> primaryCells(const Scene& scene, const std::vector<Vec3>& path,
                                       const Bounds& bounds, std::vector<Candidates>& cache) {
    const double nominal = scene.options.local_range;
    const double rounding = std::clamp(nominal - 1.0, 0.0, 2.0);
    const Vec3 range = Vec3::Constant(nominal + 0.7 * rounding);
    Bounds inset;
    for (int axis = 0; axis < bounds.lower.size(); ++axis) {
        inset.lower[axis] = std::nextafter(static_cast<double>(bounds.lower[axis] + scene.padding), infinity);
        inset.upper[axis] = std::nextafter(static_cast<double>(bounds.upper[axis] - scene.padding), -infinity);
    }
    const double progress = scene.options.local_progress;
    std::vector<Draft> cells;
    Workspace work;
    std::size_t available = 8 * 1024 * 1024;
    for (std::size_t index = 1; index < path.size(); ++index) {
        scene.deadline.check();
        const Vec3& start = path[index - 1];
        std::size_t end = spanEnd(path, index, scene);
        const Vec3 edge = path[index] - start;
        const double count = std::max(1.0, std::ceil(edge.norm() / progress));
        if (count > static_cast<double>(scene.options.max_cells - cells.size())) {
            throw Failure{Status::Capacity, "primary cell capacity exceeded"};
        }

        const auto segments = static_cast<std::size_t>(count);
        Vec3 first = start;
        for (std::size_t part = 1; part <= segments; ++part) {
            scene.deadline.check();
            Draft cell;
            cell.is_primary = true;
            cell.first = first;
            cell.last = path[end];
            if (part < segments) {
                cell.last = start + (part / count) * edge;
            }
            if ((cell.last - first).squaredNorm() == 0) {
                throw Failure{Status::NumericalFailure, "progress below coordinate precision"};
            }
            const Vec3 lower = first.cwiseMin(cell.last);
            const Vec3 upper = first.cwiseMax(cell.last);
            cell.lower = (lower - range).cwiseMax(inset.lower);
            cell.upper = (upper + range).cwiseMin(inset.upper);
            if ((cell.lower.array() >= lower.array()).any() || (cell.upper.array() <= upper.array()).any()) {
                throw Failure{Status::InsufficientClearance, "seed outside inset world"};
            }
            const double room = (lower - cell.lower).cwiseMin(cell.upper - upper).minCoeff();
            cell.cap_width = std::min({3.0, 0.85 * nominal, room});
            auto input = candidates(scene, cell);
            try {
                inflate(scene, input, cell, work);
                for (std::size_t vertex = index - 1; end > index && vertex <= end; ++vertex) {
                    scene.deadline.check();
                    for (std::size_t side = 0; side < cell.faces.size(); ++side) {
                        scene.deadline.obstacle();
                        const double slack = -safeSignedDistance(cell.faces[side], path[vertex]) - capMargin(cell, side);
                        if (!(slack > 0.115)) {
                            throw Failure{Status::InsufficientClearance, "seed leaves merged cell"};
                        }
                        cell.protected_slack = std::min(cell.protected_slack, slack);
                    }
                }
            } catch (const Failure& failure) {
                if (end == index || (failure.status != Status::InsufficientClearance &&
                                     failure.status != Status::Capacity)) {
                    throw;
                }
                end = index + (end - index) / 2;
                --part;
                continue;
            }
            const auto bytes = 2 * sizeof(Candidates) + input.capacity() * sizeof(Candidate);
            if (scene.options.explore_rays > 0 && cache.size() == cells.size() && bytes <= available) {
                available -= bytes;
                cache.push_back(std::move(input));
            }
            first = cell.last;
            cells.push_back(std::move(cell));
        }
        index = end;
    }
    return cells;
}

/**
 * @brief 计算保护段中点横截面的离散最短穿心弦。
 * @param cell 有界主单元，保护段长度为正且严格在框内。
 * @param deadline 生成时限。
 * @return 八个均布无向方向的最短弦长（米），用于估计局部宽度。
 */
inline double diameter(const Draft& cell, Deadline& deadline) {
    constexpr int directions = 8;
    const Vec3 center = (cell.first + cell.last) / 2;
    const Vec3 tangent = (cell.last - cell.first).normalized();
    const Vec3 side = tangent.unitOrthogonal();
    double narrow = infinity;
    for (int index = 0; index < directions; ++index) {
        const Vec3 normal = Eigen::AngleAxisd(index * pi / directions, tangent) * side;
        const double chord = reach(cell, center, normal, 0, deadline) + reach(cell, center, -normal, 0, deadline);
        narrow = std::min(narrow, chord);
    }
    return narrow;
}

/**
 * @brief 利用仿射面的端点极值计算整个保护段的最小余量。
 * @param cell 有完整面集的世界单元，允许保护段退化为视点。
 * @param deadline 生成时限。
 * @return 面余量（米），非正表示不能严格包含保护段。
 */
inline double clearance(const Draft& cell, Deadline& deadline) {
    double slack = cell.protected_slack;
    for (std::size_t index = 0; index < cell.faces.size(); ++index) {
        deadline.obstacle();
        const auto& face = cell.faces[index];
        const double worst = std::max(safeSignedDistance(face, cell.first), safeSignedDistance(face, cell.last));
        slack = std::min(slack, -worst - capMargin(cell, index));
    }
    return slack;
}

/**
 * @brief 用保护段余量和当前并集带宽双重限制面平滑损失。
 * @param slack 正的保护段余量（米）。
 * @param blend 当前并集带宽（米）。
 * @param faces 含六个框面在内的总面数。
 * @return 单元的紧支撑面带宽（米）。
 */
inline double faceWidth(double slack, double blend, std::size_t faces) {
    constexpr double slack_ratio = 0.87;
    const double width = faces > 20 ? 0.09 : std::clamp(6 * blend, 0.32, 0.39);
    return std::min(slack_ratio * slack, width);
}

/**
 * @brief 由主单元弦长中位数初始化融合尺度，按构造顺序收紧并保护整条种子。
 * @param[in,out] cells 非空主单元列表，写入各自的面带宽。
 * @param deadline 本次生成时限。
 * @return 最终并集带宽（米）；无严格内核或超时则中断。
 */
inline double tuneWidths(std::vector<Draft>& cells, Deadline& deadline) {
    constexpr double diameter_offset = 0.95;
    constexpr double diameter_scale = 0.06;
    constexpr double minimum_blend = 0.09;
    constexpr double maximum_blend = 0.11;
    constexpr double slack_ratio = 0.55;
    std::vector<double> widths;
    for (const auto& cell : cells) {
        deadline.check();
        widths.push_back(diameter(cell, deadline));
    }
    const auto median = widths.begin() + widths.size() / 2;
    std::nth_element(widths.begin(), median, widths.end());
    double blend = std::clamp(diameter_scale * (*median - diameter_offset), minimum_blend, maximum_blend);
    const auto dense = std::count_if(cells.begin(), cells.end(), [&](const auto& cell) {
        deadline.obstacle();
        return cell.faces.size() > 20;
    });
    if (static_cast<std::size_t>(dense) > cells.size() / 2) {
        blend = std::min(blend, 0.06);
    }

    // 后续只减小并集损失，不回写前面已经选定的面带宽。

    for (auto& cell : cells) {
        const double slack = clearance(cell, deadline);
        blend = std::min(blend, slack_ratio * slack);
        cell.face_width = faceWidth(slack, blend, cell.faces.size());
        if (!(cell.face_width > 0 && slack > coreMargin(cell, blend))) {
            throw Failure{Status::InsufficientClearance, "protected segment has no strict core"};
        }
    }
    return blend;
}

/**
 * @brief 用离散方向估计辅助单元的新增覆盖，采样不作为障碍证书。
 * @param cell 已完成裁面的视点单元。
 * @param cells 全部主单元和已保留的辅助单元。
 * @param deadline 本次生成时限。
 * @return 离散方向中至少有一点明显扩展已知覆盖时为真。
 */
inline bool extends(const Draft& cell, const std::vector<Draft>& cells, Deadline& deadline) {
    const double tolerance = std::min(cell.face_width / 4, 0.075);
    for (int index = 0; index < 27; ++index) {
        if (index == 13) {
            continue;
        }
        const Vec3 direction(index % 3 - 1, index / 3 % 3 - 1, index / 9 - 1);
        const double length = reach(cell, cell.first, direction, 0, deadline);
        const Vec3 point = cell.first + 0.98 * length * direction;
        const auto covers = [&](const auto& other) {
            deadline.obstacle();
            if (other.lowerBound(point) > tolerance) {
                return false;
            }
            return std::all_of(other.faces.begin() + box_faces, other.faces.end(), [&](const auto& face) {
                deadline.obstacle();
                return face.signedDistance(point) <= tolerance;
            });
        };
        if (std::none_of(cells.rbegin(), cells.rend(), covers)) {
            return true;
        }
    }
    return false;
}

/**
 * @brief 估计视点到已知硬半空间交并集的缺口，用于排序，不参与安全认证。
 * @param cells 当前已裁剪的全部单元。
 * @param point 候选视点（米）。
 * @param cutoff 无法超过当前最优评分时的提前退出阈值。
 * @param deadline 构造时限。
 * @return 各单元最大面距离的最小值（截断到一米），低于阈值时可提前返回。
 */
inline double coverageGap(const std::vector<Draft>& cells, const Vec3& point,
                          double cutoff, Deadline& deadline) {
    double gap = 1;
    for (const auto& cell : cells) {
        deadline.obstacle();
        double lower = cell.lowerBound(point);
        if (lower >= gap) {
            continue;
        }
        for (std::size_t side = box_faces; side < cell.faces.size() && lower < gap; ++side) {
            deadline.obstacle();
            lower = std::max(lower, cell.faces[side].signedDistance(point));
        }
        gap = std::min(gap, lower);
        if (gap <= cutoff) {
            break;
        }
    }
    return gap;
}

/**
 * @brief 从真实自由空间反查被斜分离面切去的视点，以保护弦连接主单元严格内核。
 * @param scene 原始实体索引、探索参数和时限。
 * @param[in,out] cells 已认证的单元，成功时末尾追加一个同框辅助单元。
 * @param index 主单元编号。
 * @param side 横截面的单位基向量。
 * @param phase 采样相位，单位为一个方向间隔。
 * @param blend 并集窄带宽（米）。
 * @param input 同框完整候选包。
 * @param[in,out] work 裁面临时缓冲。
 * @return 无返回值，净空或面容量不足时跳过可选视点，超时仍中断构造。
 */
inline void bridgeGap(const Scene& scene, std::vector<Draft>& cells, std::size_t index,
                      const Vec3& side, double phase, double blend, const Candidates& input, Workspace& work) {
    constexpr int directions = 10;
    constexpr double minimum_score = 0.04;
    const auto& parent = cells[index];
    const Vec3 edge = parent.last - parent.first;
    const Vec3 vertical = edge.normalized().cross(side);
    const double radius = std::min(3.0, scene.options.local_range);
    const double padding = static_cast<double>(scene.padding);
    double best = minimum_score;
    Draft cell;
    cell.lower = parent.lower;
    cell.upper = parent.upper;
    cell.cap_width = parent.cap_width;

    // 只接受直视可达的目标，优先补全同时具有覆盖缺口和实体净空的位置。

    for (double fraction : {0.5, 0.0, 1.0}) {
        const Vec3 anchor = parent.first + fraction * edge;
        for (int ray = 0; ray < directions; ++ray) {
            scene.deadline.check();
            const double angle = 2 * pi * (ray + phase) / directions;
            const Vec3 direction = std::cos(angle) * side + std::sin(angle) * vertical;
            for (double scale : {1.0, 0.66}) {
                scene.deadline.check();
                const Vec3 point = anchor + radius * scale * direction;
                const double room = -parent.lowerBound(point);
                if (room < 0.18) {
                    continue;
                }
                const double gap = coverageGap(cells, point, best, scene.deadline);
                if (gap <= best) {
                    continue;
                }
                const double free = scene.map.clearanceAbove(point, padding + 1, padding + best / gap,
                                                             &scene.deadline) - padding;
                scene.deadline.check();
                const double score = gap * std::min({room, free, 1.0});
                if (score > best) {
                    const bool clear = scene.map.segmentFree(anchor, point, padding + 0.005, &scene.deadline);
                    scene.deadline.check();
                    if (clear) {
                        best = score;
                        cell.first = anchor;
                        cell.last = point;
                    }
                }
            }
        }
    }
    if (best <= minimum_score) {
        return;
    }

    // 缩短保护弦以免近端障碍再次造成斜切。两端都在新内核内，近端还须在主内核内。

    const Vec3 delta = cell.last - cell.first;
    const double margin = coreMargin(parent, blend);
    const double limit = std::min(0.95, reach(parent, cell.first, delta, margin, scene.deadline));
    cell.first += 0.94 * limit * delta;
    for (std::size_t side_index = 0; side_index < parent.faces.size(); ++side_index) {
        scene.deadline.obstacle();
        const double slack = -safeSignedDistance(parent.faces[side_index], cell.first);
        if (!(slack > margin + capMargin(parent, side_index))) {
            return;
        }
    }
    try {
        inflate(scene, input, cell, work);
    } catch (const Failure& failure) {
        if (failure.status != Status::InsufficientClearance && failure.status != Status::Capacity) {
            throw;
        }
        return;
    }
    const double slack = clearance(cell, scene.deadline);
    cell.face_width = faceWidth(slack, blend, cell.faces.size());
    const double required = coreMargin(cell, blend);
    if (!(slack > required)) {
        return;
    }
    for (std::size_t side_index = 0; side_index < cell.faces.size(); ++side_index) {
        scene.deadline.obstacle();
        const double face_required = required + capMargin(cell, side_index);
        if (!(-safeSignedDistance(cell.faces[side_index], cell.first) > face_required &&
              -safeSignedDistance(cell.faces[side_index], cell.last) > face_required)) {
            return;
        }
    }
    cell.first = cell.last;
    cells.push_back(std::move(cell));
}

/**
 * @brief 在主单元内核沿交错横向射线及长段轴向射线逐个构造辅助单元。
 * @param scene 有效地图和正的横向射线数。
 * @param[in,out] cells 已确定带宽的主单元和此前的辅助单元，向末尾追加新凸体。
 * @param index 从零开始的主单元序号。
 * @param remaining 尚未探索的后续主单元数，用于优先保障常规射线容量。
 * @param blend 最终并集带宽（米）。
 * @param input 与主单元同框的原始候选。
 * @param[in,out] work 供各视点复用的独占工作区。
 * @return 无返回值；短射线跳过，容量、时限或分离失败时中断。
 */
inline void exploreCell(const Scene& scene, std::vector<Draft>& cells, std::size_t index,
                        std::size_t remaining, double blend, const Candidates& input, Workspace& work) {
    constexpr double vertical_tolerance = 0.01;
    constexpr double axial_length = 3.0;
    constexpr double phase_shift = 0.25;
    constexpr double eye_margin = 0.005;
    constexpr double minimum_reach = 0.44;
    constexpr double maximum_reach = 10.0;
    constexpr double eye_fraction = 0.86;
    constexpr double bridge_margin = 0.001;
    const Vec3 edge = cells[index].last - cells[index].first;
    const Vec3 tangent = edge.normalized();
    Vec3 side = Vec3::UnitZ().cross(tangent);
    if (side.norm() < vertical_tolerance) {
        side = tangent.unitOrthogonal();
    }
    side.normalize();
    const Vec3 center = (cells[index].first + cells[index].last) / 2;
    const double margin = 2 * blend / 3 + eye_margin;
    const int rays = scene.options.explore_rays;
    const bool extended = edge.norm() > axial_length;
    const int count = rays + (extended ? 2 : 0);
    // 视点至少预留毫米级余量，普通尺度的舍入误差远小于该余量。
    const bool precise = cells[index].lower.cwiseAbs().maxCoeff() > high_coord_threshold ||
                         cells[index].upper.cwiseAbs().maxCoeff() > high_coord_threshold;

    // 切换相邻横向采样的相位；长段额外向前后两端观察。

    for (int ray = 0; ray < count; ++ray) {
        scene.deadline.check();
        Vec3 direction;
        if (ray < rays) {
            const double angle = (ray + phase_shift * (index % 2)) * 2 * pi / rays;
            direction = std::cos(angle) * side + std::sin(angle) * tangent.cross(side);
        } else {
            direction = (ray == rays ? 1.0 : -1.0) * tangent;
        }
        const Vec3 origin = ray < rays && extended ? center + (ray % 2 ? 0.22 : -0.22) * edge : center;
        const double distance = std::min(maximum_reach, reach(cells[index], origin, direction, margin, scene.deadline));
        if (distance < minimum_reach) {
            continue;
        }

        // 同框只查一次宽相；逐个视点重新裁面，不跨扩容保留主单元引用。

        Draft cell;
        cell.first = origin + eye_fraction * distance * direction;
        Jets faces;
        const auto& parent = cells[index];
        const auto cap = capField(parent, cell.first, parent.lowerBound(cell.first), faces);
        if (cellField(parent, cell.first, cap, faces, precise, &scene.deadline).value >= -margin) {
            cell.first = origin + 0.64 * distance * direction;
            const auto inner = capField(parent, cell.first, parent.lowerBound(cell.first), faces);
            if (cellField(parent, cell.first, inner, faces, precise, &scene.deadline).value >= -margin) {
                continue;
            }
        }
        cell.last = cell.first;
        cell.lower = cells[index].lower;
        cell.upper = cells[index].upper;
        cell.cap_width = cells[index].cap_width;
        inflate(scene, input, cell, work);
        const auto eye = capField(cell, cell.first, cell.lowerBound(cell.first), faces);
        cell.face_width = faceWidth(infinity, blend, cell.faces.size());
        const double value = cellField(cell, cell.first, eye, faces, precise, &scene.deadline).value;
        if (value >= -2 * blend / 3 - bridge_margin) {
            const double slack = clearance(cell, scene.deadline);
            cell.face_width = faceWidth(slack, blend, cell.faces.size());
            if (slack <= coreMargin(cell, blend) + bridge_margin) {
                continue;
            }
        }
        if (!input.empty() && !extends(cell, cells, scene.deadline)) {
            continue;
        }
        if (cells.size() >= scene.options.max_cells) {
            throw Failure{Status::Capacity, "auxiliary cell capacity exceeded"};
        }
        cells.push_back(std::move(cell));
        if (input.empty()) {
            break;
        }
    }

    // 每组至多补两条保护弦。预留后续每段的全部横向、轴向射线，除法避免容量乘积溢出。

    if (input.empty() || scene.options.local_range <= minimum_reach) {
        return;
    }
    for (double phase : {0.0, 0.5}) {
        const auto slots = scene.options.max_cells - cells.size();
        if (slots == 0 || remaining > (slots - 1) / static_cast<std::size_t>(rays + 2)) {
            break;
        }
        bridgeGap(scene, cells, index, side, phase, blend, input, work);
    }
}

/**
 * @brief 从每个视点重新裁面，附加与对应主单元具有严格内核交叠的辅助单元。
 * @param scene 借用的世界地图、生成参数和预算。
 * @param blend 已确定的全局带宽（米）。
 * @param[in,out] cells 初始仅含主单元，成功时末尾追加同框辅助单元。
 * @param cache 已保留的主单元候选前缀。
 * @return 每个主单元对应的辅助区间右开端点；容量、超时或裁面失败时中断。
 */
inline std::vector<std::size_t> explore(const Scene& scene, double blend, std::vector<Draft>& cells,
                                        const std::vector<Candidates>& cache) {
    const std::size_t primary = cells.size();
    std::vector<std::size_t> ends(primary, primary);
    if (scene.options.explore_rays == 0) {
        return ends;
    }
    Workspace work;
    for (std::size_t index = 0; index < primary; ++index) {
        if (index < cache.size()) {
            exploreCell(scene, cells, index, primary - index - 1, blend, cache[index], work);
        } else {
            exploreCell(scene, cells, index, primary - index - 1, blend, candidates(scene, cells[index]), work);
        }
        ends[index] = cells.size();
    }
    return ends;
}

} // namespace SmoothUnion::detail

namespace SmoothUnion {

/** @brief 从种子折线和原始障碍生成严格内接并集场，实例仅持有参数副本。 */
class Generator {
    Options options_;

    /**
     * @brief 窄带或大坐标下，用发布所用的带宽和索引复核种子与各保护弦的凸内核。
     * @param[in] corridor 已完成索引的只读走廊。
     * @param[in] path 世界系种子点（米）。
     * @param[in,out] deadline 本次生成的毫秒时限。
     * @return 无返回值，点未严格内接或超时则中断生成。
     */
    static void verifyProtection(const Corridor& corridor, const std::vector<Vec3>& path,
                                 detail::Deadline& deadline) {
        if (!corridor.large_coords_) {
            return;
        }
        // 最终场与恢复场均在树遍历和面扫描内部轮询同一时限。

        int hint = -1;
        for (const auto& point : path) {
            deadline.check();
            if (!(corridor.queryImpl(point, hint, &deadline).value < 0)) {
                throw detail::Failure{Status::VerificationFailed, "seed leaves final field"};
            }
        }

        // 同一个恢复场的严格负子水平集为凸集，故只需复核两个端点。

        for (std::size_t index = 0; index < corridor.primaryCellCount(); ++index) {
            deadline.check();
            const auto& cell = corridor.cells()[index];
            const int witness = static_cast<int>(index);
            if (!(corridor.repairImpl(witness, cell.first, &deadline).value < 0 &&
                  corridor.repairImpl(witness, cell.last, &deadline).value < 0)) {
                throw detail::Failure{Status::VerificationFailed, "chord leaves final core"};
            }
        }
    }

    /**
     * @brief 按最终主辅单元前缀汇总几何规模。
     * @param[in] corridor 已完成索引的走廊。
     * @param[in,out] deadline 本次生成的毫秒时限。
     * @return 不含耗时的统计，超时中断生成。
     */
    static Metrics summarize(const Corridor& corridor, detail::Deadline& deadline) {
        Metrics metrics;
        metrics.main_cells = corridor.primaryCellCount();
        metrics.auxiliary_cells = corridor.cellCount() - metrics.main_cells;
        metrics.blend_width = corridor.blendWidth();
        for (const auto& cell : corridor.cells()) {
            deadline.obstacle();
            metrics.total_faces += cell.faceCount();
            metrics.max_cell_faces = std::max(metrics.max_cell_faces, cell.faceCount());
        }
        return metrics;
    }

public:
    /**
     * @brief 保存生成配置，不持有路径、地图或查询缓存。
     * @param options 以米和毫秒为单位的配置，默认使用 W 参数。
     * @return 无返回值；非法配置在 generate 中报告。
     */
    explicit Generator(Options options = {}) : options_(options) {
    }

    /**
     * @brief 预检种子、构造主辅认证凸体并保留主单元保护弦。
     * @param[in] seed 世界折线（米），去重后至少含一条非零边。
     * @param[in] map 只读原始实体体素、点或球索引，与种子同坐标系。
     * @param[in] bounds 有限且严格有序的世界边界（米）。
     * @return 成功时含完整只读走廊；失败时含状态、诊断和耗时，不发布部分几何。
     */
    Result generate(const std::vector<Vec3>& seed, const ObstacleMap& map, const Bounds& bounds) const {
        namespace construction = detail;
        const auto start = detail::Clock::now();
        construction::Deadline deadline(options_.budget_ms, start);
        Result result;
        try {
            if (!options_.isValid()) {
                throw construction::Failure{Status::InvalidInput, "invalid smooth union options"};
            }
            constexpr double rounding_guard = 1e-7;
            const long double padding = construction::upperSum(construction::requiredPadding(options_), rounding_guard);
            const construction::Scene scene{map, options_, deadline, padding};
            const auto path = construction::preflight(scene, seed, bounds);

            // 所有构造阶段均使用调用内对象，最后一次时限检查后再发布。

            Corridor corridor;
            std::vector<construction::Candidates> cache;
            auto drafts = construction::primaryCells(scene, path, bounds, cache);
            corridor.blend_ = construction::tuneWidths(drafts, deadline);
            corridor.primary_count_ = drafts.size();
            corridor.auxiliary_ends_ = construction::explore(scene, corridor.blend_, drafts, cache);
            corridor.indexCells(drafts, deadline);
            verifyProtection(corridor, path, deadline);

            // 预算包含统计和高精度复核，通过后一次性发布。

            const auto metrics = summarize(corridor, deadline);
            deadline.check();
            result.metrics = metrics;
            result.corridor = std::move(corridor);
            result.status = Status::Success;
        } catch (const detail::DeadlineExceeded&) {
            result.status = Status::Timeout;
            result.message = "smooth union generation deadline exceeded";
        } catch (const construction::Failure& failure) {
            result.status = failure.status;
            result.message = failure.message;
        }
        result.metrics.total_ms = detail::elapsedMs(start);
        return result;
    }
};

} // namespace SmoothUnion
