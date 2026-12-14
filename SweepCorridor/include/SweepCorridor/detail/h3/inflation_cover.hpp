// SPDX-License-Identifier: MIT
#pragma once
#include "model.hpp"

namespace SweepCorridor::internal::h3 {

/**
 * @brief 用精确二分提升共享导数模型，并保留相对参考的偏移。
 * @param coarse 优化后的粗网格模型。
 * @param reference 优化前同一粗网格的世界参考几何。
 * @return 参数与世界几何不变的双倍段数模型。
 */
inline Model bisectModel(const Model& coarse, const Geometry& reference) {
    const auto g = coarse.geometry();
    Geometry fine;
    fine.breaks.reserve(2 * g.pieces() + 1);
    fine.controls.reserve(8 * g.pieces());
    fine.breaks.push_back(g.breaks.front());
    for (size_t i = 0; i < g.pieces(); ++i) {
        const auto halves = cubic::split<3>(g.curve(i));
        fine.controls.insert(fine.controls.end(), halves.first.begin(), halves.first.end());
        fine.controls.insert(fine.controls.end(), halves.second.begin(), halves.second.end());
        fine.breaks.push_back(.5 * (g.breaks[i] + g.breaks[i + 1]));
        fine.breaks.push_back(g.breaks[i + 1]);
    }

    // 保留参考中心，避免提升网格改变偏移的定义。

    Model out(fine);
    for (int i = 0; i < out.basis.count; ++i) {
        const Vec3 base = reference.section(out.basis.breaks[i]).center;
        out.x.segment<3>(stateOffset(i)) = out.reference[i] - base;
        out.reference[i] = base;
    }
    out.anchor_parameters = coarse.anchor_parameters;
    return out;
}

/**
 * @brief 将父段支撑区间裁剪到左右子段。
 * @param old 按父段号排序的粗网格支撑。
 * @return 按新段号排列的平面，点约束不丢弃。
 */
inline std::vector<SupportPlane> bisectCover(const std::vector<SupportPlane>& old) {
    std::vector<SupportPlane> out;
    out.reserve(2 * old.size());
    for (size_t first = 0; first < old.size();) {
        size_t end = first + 1;
        while (end < old.size() && old[end].span == old[first].span) {
            ++end;
        }

        // 将父段区间裁到子段并映射到单位参数。

        for (int child = 0; child < 2; ++child) {
            for (size_t i = first; i < end; ++i) {
                auto p = old[i];
                const double lo = std::max(0., 2 * p.begin - child), hi = std::min(1., 2 * p.end - child);
                if (lo > hi || (lo == hi && p.begin != p.end)) {
                    continue;
                }
                p.span = 2 * p.span + child;
                p.begin = lo;
                p.end = hi;
                out.push_back(p);
            }
        }
        first = end;
    }
    return out;
}

/**
 * @brief 查找具有完全相同查询域的连续段组。
 * @param layout 与当前几何分段对应的冻结查询域。
 * @param first 起始段号（含）。
 * @param group_size 正的最大组内段数。
 * @return 组尾后一段编号，至少包含起始段。
 */
inline int coverGroupEnd(const cubic::CoverLayout& layout, int first, int group_size) {
    const auto& domain = layout.spans[first];
    int end = first + 1;
    while (end < int(layout.spans.size()) && end - first < group_size &&
           layout.spans[end].lower == domain.lower && layout.spans[end].upper == domain.upper) {
        ++end;
    }
    return end;
}

/**
 * @brief 计算非空段组首尾中心间距的一半。
 * @param g 与节点布局对应的世界分段几何（米）。
 * @param first 起始段号（含）。
 * @param end 右开区间末端索引。
 * @return 世界弦半径（米），允许为零。
 */
inline double groupChordRadius(const Geometry& g, int first, int end) {
    return .5 * (g.controls[4 * end - 1] - g.controls[4 * first]).head<3>().norm();
}

/**
 * @brief 为一个片段分离障碍，必要时去除纵向尺度下限重试。
 * @param[in,out] builder 当前覆盖构造器及其平面输出。
 * @param patch 待覆盖的世界控制圆盘片段。
 * @param layout 与当前几何分段对应的冻结查询域。
 * @param longitudinal_floor 分离器的非负纵向尺度下限（米）。
 * @return 无返回值；重试前撤回部分平面，仍失败则抛出异常。
 */
inline void separateInflationSpan(cubic::MapCover<3>& builder, const cubic::GeometryPatch<3>& patch,
                                  const cubic::CoverLayout& layout, double longitudinal_floor) {
    const auto checkpoint = builder.planes.size();
    builder.longitudinal_floor = longitudinal_floor;
    try {
        builder.obstaclesForSpan(patch, layout);
    } catch (const cubic::Failure& error) {
        if (error.status != Status::InsufficientClearance || longitudinal_floor <= 0) {
            throw;
        }
        builder.planes.resize(checkpoint);
        builder.longitudinal_floor = 0;
        builder.obstaclesForSpan(patch, layout);
    }
}

/**
 * @brief 在同一查询域内共享经控制圆盘核验的整段分离平面。
 * @param g 与节点布局对应的世界分段几何（米）。
 * @param index 只读世界障碍索引，未预加机体净空。
 * @param bounds 有限且上下界有序的世界包围盒（米）。
 * @param options 已通过校验的几何及资源选项，长度以米计。
 * @param[in,out] cache 当前种子布局的障碍查询缓存。
 * @param[in,out] metrics 本次生成的计数和毫秒计时。
 * @param deadline 跨阶段共用的截止时间。
 * @param layout 与当前几何分段对应的冻结查询域。
 * @param settings 已校验的优化配置。
 * @return 按段有序的完整覆盖；分离失败或超时抛出异常。
 */
inline std::vector<internal::detail::SupportPlane>
inflationCover(const Geometry& g, const ObstacleIndex& index, const Bounds& bounds,
               const GeometryOptions& options, cubic::QueryCache& cache, cubic::CoverMetrics& metrics,
               Deadline& deadline, const cubic::CoverLayout& layout, const OptimizerSettings& settings) {
    StageTimer total(settings.profile);
    cubic::MapCover<3> builder(index, bounds, options, cache, metrics, deadline, settings.profile);
    const int group_size = settings.cover_group_size;
    builder.prefer_faces = group_size > 1 || index.voxelHalfWidth() > 0;
    builder.group_axis_limit = settings.group_axis_limit;
    using Patch = cubic::GeometryPatch<3>;
    using Planes = std::vector<internal::detail::SupportPlane>;
    Planes out;
    Planes proposal;
    constexpr size_t bounds_per_span = 12;
    out.reserve(bounds_per_span * g.pieces());
    for (int first = 0; first < int(g.pieces());) {
        const int end = coverGroupEnd(layout, first, group_size);
        const int middle = first + (end - first) / 2;
        const Patch representative{middle, 0, 1, g.curve(middle)};
        const double group_floor = groupChordRadius(g, first, end);
        const auto floor = [&](int i) {
            return settings.separator_scale == SeparatorScale::Span ? groupChordRadius(g, i, i + 1)
                                                                    : group_floor;
        };
        deadline.check();
        separateInflationSpan(builder, representative, layout, floor(middle));
        proposal.clear();
        proposal.swap(builder.planes);

        // 只有整段有效的障碍平面才可跨段复用。

        const bool full = std::all_of(proposal.begin(), proposal.end(), [](const auto& p) {
            return p.begin == 0 && p.end == 1;
        });
        for (int i = first; i < end; ++i) {
            deadline.check();
            const Patch patch{i, 0, 1, g.curve(i)};
            builder.boundsForSpan(patch, layout);
            const bool fits = i == middle ||
                              (settings.share_cover_planes && full &&
                               std::all_of(proposal.begin(), proposal.end(), [&](const auto& p) {
                                   return cubic::supportBound<3>(patch.controls, p.normal, p.bound) < -1e-9;
                               }));
            if (fits) {
                if (i != middle && !proposal.empty()) {
                    ++metrics.shared_obstacle_spans;
                }
                for (auto p : proposal) {
                    p.span = i;
                    builder.planes.push_back(p);
                }
            } else {
                separateInflationSpan(builder, patch, layout, floor(i));
            }
            out.insert(out.end(), builder.planes.begin(), builder.planes.end());
            builder.planes.clear();
        }
        first = end;
    }
    metrics.total_ms += total.elapsed();
    return out;
}
} // namespace SweepCorridor::internal::h3
