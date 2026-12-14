#pragma once

#include "Guide.hpp"
#include <utility>

namespace SweepCorridor::internal::smooth_union {

/**
 * @brief 校验输入、合并连续重复点并预检原始实体对闭线段的碰撞。
 * @param scene 参数有效的构造场景，时限从公开入口开始计算。
 * @param seed 世界种子折线（米）。
 * @param bounds 世界轴对齐边界（米）。
 * @return 至少两个相异连续点；非法输入、碰撞、净空不足或超时则中断。
 */
inline std::vector<Vec3> preflight(const Scene& scene, const std::vector<Vec3>& seed,
                                    const Bounds& bounds) {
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

    const double padding = scene.options.robot_radius + scene.options.safety_margin;
    for (std::size_t index = 1; index < path.size(); ++index) {
        scene.deadline.check();
        if (!std::isfinite((path[index] - path[index - 1]).squaredNorm())) {
            throw Failure{Status::InvalidInput, "seed length overflow"};
        }
        const bool free = scene.map.segmentFree(path[index - 1], path[index], padding);
        scene.deadline.check();
        if (!free) {
            throw Failure{Status::SeedCollision, "seed intersects an inflated obstacle"};
        }
    }
    return path;
}

/**
 * @brief 按推进上限拆分原种子边，每段在扣除净空的世界框中独立构造主单元。
 * @param scene 有效场景及本次预算。
 * @param path 通过预检的非退化世界折线（米）。
 * @param bounds 有效世界边界（米）。
 * @return 按路径排列的主单元；容量、净空、数值或时限不满足时中断。
 */
inline std::vector<SmoothUnionCell> primaryCells(const Scene& scene, const std::vector<Vec3>& path,
                                                  const Bounds& bounds) {
    const Vec3 range = Vec3::Constant(scene.options.local_range);
    Bounds inset;
    for (int axis = 0; axis < bounds.lower.size(); ++axis) {
        inset.lower[axis] = std::nextafter(static_cast<double>(bounds.lower[axis] + scene.padding), infinity);
        inset.upper[axis] = std::nextafter(static_cast<double>(bounds.upper[axis] - scene.padding), -infinity);
    }
    const double progress = scene.options.local_progress;
    std::vector<SmoothUnionCell> cells;
    std::vector<Candidate> active;
    for (std::size_t index = 1; index < path.size(); ++index) {
        scene.deadline.check();
        const Vec3& start = path[index - 1];
        const Vec3 edge = path[index] - start;
        const double count = std::max(1.0, std::ceil(edge.norm() / progress));
        if (count > static_cast<double>(scene.options.max_cells - cells.size())) {
            throw Failure{Status::Capacity, "primary cell capacity exceeded"};
        }

        const auto segments = static_cast<std::size_t>(count);
        Vec3 first = start;
        for (std::size_t part = 1; part <= segments; ++part) {
            scene.deadline.check();
            SmoothUnionCell cell;
            cell.is_primary = true;
            cell.first = first;
            cell.last = path[index];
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
            inflate(scene, candidates(scene, cell), cell, active);
            first = cell.last;
            cells.push_back(std::move(cell));
        }
    }
    return cells;
}

/**
 * @brief 计算保护段中点横截面的离散最短穿心弦。
 * @param cell 有界主单元，保护段长度为正且严格在框内。
 * @return 八个均布无向方向的最短弦长（米），用于估计局部宽度。
 */
inline double diameter(const SmoothUnionCell& cell) {
    constexpr int directions = 8;
    const Vec3 center = (cell.first + cell.last) / 2;
    const Vec3 tangent = (cell.last - cell.first).normalized();
    const Vec3 side = tangent.unitOrthogonal();
    double narrow = infinity;
    for (int index = 0; index < directions; ++index) {
        const Vec3 normal = Eigen::AngleAxisd(index * pi / directions, tangent) * side;
        const double chord = reach(cell, center, normal, 0) + reach(cell, center, -normal, 0);
        narrow = std::min(narrow, chord);
    }
    return narrow;
}

/**
 * @brief 利用仿射面的端点极值计算整个保护段的最小余量。
 * @param cell 有完整面集的世界单元，允许保护段退化为视点。
 * @return 面余量（米），非正表示不能严格包含保护段。
 */
inline double clearance(const SmoothUnionCell& cell) {
    double slack = infinity;
    for (const auto& face : cell.faces) {
        const double worst = std::max(face.signedDistance(cell.first), face.signedDistance(cell.last));
        slack = std::min(slack, -worst);
    }
    return slack;
}

/**
 * @brief 用保护段余量和当前并集带宽双重限制面平滑损失。
 * @param slack 正的保护段余量（米）。
 * @param blend 当前并集带宽（米）。
 * @return 单元的紧支撑面带宽（米）。
 */
inline double faceWidth(double slack, double blend) {
    constexpr double slack_ratio = 0.72;
    constexpr double blend_ratio = 4.7;
    return std::min(slack_ratio * slack, blend_ratio * blend);
}

/**
 * @brief 由主单元弦长中位数初始化融合尺度，按构造顺序收紧并保护整条种子。
 * @param[in,out] cells 非空主单元列表，写入各自的面带宽。
 * @param deadline 本次生成时限。
 * @return 最终并集带宽（米）；无严格内核或超时则中断。
 */
inline double tuneWidths(std::vector<SmoothUnionCell>& cells, const Deadline& deadline) {
    constexpr double diameter_offset = 1.25;
    constexpr double diameter_scale = 0.035;
    constexpr double minimum_blend = 0.022;
    constexpr double maximum_blend = 0.088;
    constexpr double slack_ratio = 0.55;
    std::vector<double> widths;
    for (const auto& cell : cells) {
        deadline.check();
        widths.push_back(diameter(cell));
    }
    const auto median = widths.begin() + widths.size() / 2;
    std::nth_element(widths.begin(), median, widths.end());
    double blend = std::clamp(diameter_scale * (*median - diameter_offset), minimum_blend, maximum_blend);

    // 后续只减小并集损失，不回写前面已经选定的面带宽。

    for (auto& cell : cells) {
        const double slack = clearance(cell);
        blend = std::min(blend, slack_ratio * slack);
        cell.face_width = faceWidth(slack, blend);
        if (!(cell.face_width > 0 && slack > coreMargin(cell, blend))) {
            throw Failure{Status::InsufficientClearance, "protected segment has no strict core"};
        }
    }
    return blend;
}

/**
 * @brief 在主单元内核沿交错横向射线及长段轴向射线逐个构造辅助单元。
 * @param scene 有效地图和正的横向射线数。
 * @param[in,out] cells 已确定带宽的主单元和此前的辅助单元，向末尾追加新凸体。
 * @param index 从零开始的主单元序号。
 * @param blend 最终并集带宽（米）。
 * @param[in,out] active 供各视点复用的独占工作区。
 * @return 无返回值；短射线跳过，容量、时限或分离失败时中断。
 */
inline void exploreCell(const Scene& scene, std::vector<SmoothUnionCell>& cells, std::size_t index,
                        double blend, std::vector<Candidate>& active) {
    constexpr double vertical_tolerance = 0.01;
    constexpr double axial_length = 3.0;
    constexpr double phase_shift = 0.25;
    constexpr double eye_margin = 0.005;
    constexpr double minimum_reach = 0.44;
    constexpr double maximum_reach = 10.0;
    constexpr double lateral_fraction = 0.83;
    constexpr double axial_fraction = 0.86;
    constexpr double bridge_margin = 0.001;
    const Vec3 edge = cells[index].last - cells[index].first;
    const Vec3 tangent = edge.normalized();
    Vec3 side = Vec3::UnitZ().cross(tangent);
    if (side.norm() < vertical_tolerance) {
        side = tangent.unitOrthogonal();
    }
    side.normalize();
    const Vec3 center = (cells[index].first + cells[index].last) / 2;
    const double margin = coreMargin(cells[index], blend) + eye_margin;
    const int rays = scene.options.explore_rays;
    const int count = rays + (edge.norm() > axial_length ? 2 : 0);

    // 切换相邻横向采样的相位；长段额外向前后两端观察。

    const auto ids = candidates(scene, cells[index]);
    for (int ray = 0; ray < count; ++ray) {
        scene.deadline.check();
        Vec3 direction;
        if (ray < rays) {
            const double angle = (ray + phase_shift * (index % 2)) * 2 * pi / rays;
            direction = std::cos(angle) * side + std::sin(angle) * tangent.cross(side);
        } else {
            direction = (ray == rays ? 1.0 : -1.0) * tangent;
        }
        const double distance = std::min(maximum_reach, reach(cells[index], center, direction, margin));
        if (distance < minimum_reach) {
            continue;
        }

        // 同框只查一次宽相；逐个视点重新裁面，不跨扩容保留主单元引用。

        const double fraction = ray < rays ? lateral_fraction : axial_fraction;
        SmoothUnionCell cell;
        cell.first = center + fraction * distance * direction;
        cell.last = cell.first;
        cell.lower = cells[index].lower;
        cell.upper = cells[index].upper;
        inflate(scene, ids, cell, active);
        const double slack = clearance(cell);
        cell.face_width = faceWidth(slack, blend);
        if (slack <= coreMargin(cell, blend) + bridge_margin) {
            continue;
        }
        if (cells.size() >= scene.options.max_cells) {
            throw Failure{Status::Capacity, "auxiliary cell capacity exceeded"};
        }
        cells.push_back(std::move(cell));
    }
}

/**
 * @brief 从每个视点重新裁面，附加与对应主单元具有严格内核交叠的辅助单元。
 * @param scene 借用的世界地图、生成参数和预算。
 * @param blend 已确定的全局带宽（米）。
 * @param[in,out] cells 初始仅含主单元，成功时末尾追加同框辅助单元。
 * @return 每个主单元对应的辅助区间右开端点；容量、超时或裁面失败时中断。
 */
inline std::vector<std::size_t> explore(const Scene& scene, double blend, std::vector<SmoothUnionCell>& cells) {
    const std::size_t primary = cells.size();
    std::vector<std::size_t> ends(primary, primary);
    if (scene.options.explore_rays == 0) {
        return ends;
    }
    std::vector<Candidate> active;
    for (std::size_t index = 0; index < primary; ++index) {
        exploreCell(scene, cells, index, blend, active);
        ends[index] = cells.size();
    }
    return ends;
}

} // namespace SweepCorridor::internal::smooth_union

namespace SweepCorridor {

/** @brief 从种子折线和原始障碍生成严格内接并集场，实例仅持有参数副本。 */
class SmoothUnionGenerator {
    SmoothUnionOptions options_;

public:
    /**
     * @brief 保存生成配置，不持有路径、地图或查询缓存。
     * @param options 以米和毫秒为单位的配置，默认使用 W 参数。
     * @return 无返回值；非法配置在 generate 中报告。
     */
    explicit SmoothUnionGenerator(SmoothUnionOptions options = {}) : options_(options) {
    }

    /**
     * @brief 预检种子、构造主辅认证凸体和独立引导线。
     * @param seed 世界折线（米），去重后至少含一条非零边。
     * @param map 只读原始实体体素、点或球索引，与种子同坐标系。
     * @param bounds 有限且严格有序的世界边界（米）。
     * @return 成功时含完整只读走廊；失败时含状态、诊断和耗时，不发布部分几何。
     */
    SmoothUnionResult generate(const std::vector<Vec3>& seed, const ObstacleIndex& map,
                               const Bounds& bounds) const {
        namespace construction = internal::smooth_union;
        const auto start = internal::cubic::Clock::now();
        construction::Deadline deadline(options_.budget_ms, start);
        SmoothUnionResult result;
        try {
            if (!options_.isValid()) {
                throw construction::Failure{Status::InvalidInput, "invalid smooth union options"};
            }
            constexpr double rounding_guard = 1e-7;
            const long double padding = static_cast<long double>(options_.robot_radius) + options_.safety_margin +
                                        options_.certificate_margin + rounding_guard;
            const construction::Scene scene{map, options_, deadline, padding};
            const auto path = construction::preflight(scene, seed, bounds);

            // 所有构造阶段均使用调用内对象，最后一次时限检查后再发布。

            SmoothUnionCorridor corridor;
            corridor.cells_ = construction::primaryCells(scene, path, bounds);
            corridor.blend_ = construction::tuneWidths(corridor.cells_, deadline);
            corridor.spine_ = construction::guide(corridor.cells_, corridor.blend_, deadline);
            corridor.auxiliary_ends_ = construction::explore(scene, corridor.blend_, corridor.cells_);
            deadline.check();
            auto& metrics = result.metrics;
            metrics.main_cells = corridor.primaryCellCount();
            metrics.auxiliary_cells = corridor.cellCount() - metrics.main_cells;
            metrics.blend_width = corridor.blendWidth();
            for (const auto& cell : corridor.cells()) {
                metrics.total_faces += cell.faces.size();
                metrics.max_cell_faces = std::max(metrics.max_cell_faces, cell.faces.size());
            }
            result.corridor = std::move(corridor);
            result.status = Status::Success;
        } catch (const internal::cubic::DeadlineExceeded&) {
            result.status = Status::Timeout;
            result.message = "smooth union generation deadline exceeded";
        } catch (const construction::Failure& failure) {
            result.status = failure.status;
            result.message = failure.message;
        }
        result.metrics.total_ms = internal::cubic::elapsedMs(start);
        return result;
    }
};

} // namespace SweepCorridor
