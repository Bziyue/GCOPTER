// SPDX-License-Identifier: MIT
#pragma once
#include "end_blocks.hpp"
#include "inflation_cover.hpp"

namespace SweepCorridor::internal::h3 {
/**
 * @brief 仅重建选中片段的分离平面，复用原查询域和障碍包。
 * @param geometry 与节点布局对应的世界分段几何（米）。
 * @param[in,out] cover 按段排序的旧覆盖及整段替换后的新覆盖。
 * @param selected 待重建的逐段布尔掩码。
 * @param map 只读世界障碍索引，未预加机体净空。
 * @param bounds 有限且上下界有序的世界包围盒（米）。
 * @param options 已通过校验的几何及资源选项，长度以米计。
 * @param[in,out] cache 当前种子布局的障碍查询缓存。
 * @param[in,out] timings 覆盖构造阶段的累计毫秒计时和计数。
 * @param layout 与当前几何分段对应的冻结查询域。
 * @param[in,out] metrics 本次生成的计数和毫秒计时。
 * @param deadline 跨阶段共用的截止时间。
 * @param settings 已校验的优化配置。
 * @return 重建成功的段掩码；失败段保留完整旧覆盖。
 */
inline std::vector<unsigned char>
refreshCover(const Geometry& geometry, std::vector<internal::detail::SupportPlane>& cover,
             const std::vector<unsigned char>& selected, const ObstacleIndex& map, const Bounds& bounds,
             const GeometryOptions& options, cubic::QueryCache& cache, cubic::CoverMetrics& timings,
             const cubic::CoverLayout& layout, JetMetrics& metrics, Deadline& deadline,
             const OptimizerSettings& settings) {
    StageTimer timer(settings.profile);
    cubic::MapCover<3> builder(map, bounds, options, cache, timings, deadline, settings.profile);
    builder.prefer_faces = settings.cover_group_size > 1 || map.voxelHalfWidth() > 0;
    builder.group_axis_limit = settings.group_axis_limit;
    const int group_size =
        settings.separator_scale == SeparatorScale::Group ? settings.cover_group_size : 1;
    std::vector<unsigned char> rebuilt(geometry.pieces(), 0);
    int group_end = 0;
    double chord = 0;
    for (int i = 0; i < int(geometry.pieces()); ++i) {
        if (i == group_end) {
            group_end = coverGroupEnd(layout, i, group_size);
            chord = groupChordRadius(geometry, i, group_end);
        }
        if (!selected[i]) {
            continue;
        }
        deadline.check();
        const auto checkpoint = builder.planes.size();
        ++metrics.refresh_attempts;
        try {
            const cubic::GeometryPatch<3> patch{i, 0, 1, geometry.curve(i)};
            builder.boundsForSpan(patch, layout);
            const auto cached = cache.ids.size();
            separateInflationSpan(builder, patch, layout, chord);
            metrics.refresh_cache_hits += cache.spans[i] >= 0 && size_t(cache.spans[i]) < cached;
            rebuilt[i] = 1;
            ++metrics.refresh_spans;
        } catch (const cubic::Failure&) {
            // 当前段分离失败，撤销新增平面而不是发布部分覆盖。

            builder.planes.resize(checkpoint);
            ++metrics.refresh_failures;
        }
    }

    // 按段归并新旧覆盖，未成功重建的段保持不变。

    std::vector<internal::detail::SupportPlane> merged;
    merged.reserve(cover.size() + builder.planes.size());
    size_t old = 0, fresh = 0;
    for (int i = 0; i < int(geometry.pieces()); ++i) {
        while (old < cover.size() && cover[old].span == i) {
            if (!rebuilt[i]) {
                merged.push_back(cover[old]);
            }
            ++old;
        }
        while (fresh < builder.planes.size() && builder.planes[fresh].span == i) {
            merged.push_back(builder.planes[fresh++]);
        }
    }
    cover = std::move(merged);
    const double elapsed = timer.elapsed();
    timings.total_ms += elapsed;
    metrics.refresh_ms += elapsed;
    return rebuilt;
}

/**
 * @brief 对圆盘沿八个方向平移并单向拉伸，求可行伸长量。
 * @param section 非退化的世界截面及全局参数导数。
 * @param t 所属片段上的局部参数，范围为零到一。
 * @param cover 按段排序且覆盖相应几何的世界支撑平面。
 * @param first 当前段第一条支撑的索引（含）。
 * @param end 右开区间末端索引。
 * @return 最大相对面积增益；存在无界方向时返回正无穷。
 */
inline double sectionStretch(const Section& section, double t, const std::vector<SupportPlane>& cover,
                             size_t first, size_t end) {
    constexpr double diagonal = .7071067811865475244;
    std::array<double, 8> limits;
    limits.fill(INFINITY);
    for (size_t j = first; j < end; ++j) {
        const auto& p = cover[j];
        if (t < p.begin || t > p.end) {
            continue;
        }
        const Eigen::Vector2d n = section.shape.transpose() * p.normal;
        const double gap = p.bound - p.normal.dot(section.center);
        const double slack = std::max(0., gap * gap - n.squaredNorm());
        const std::array<double, 4> projection{n.x(), n.y(), diagonal * (n.x() + n.y()),
                                               diagonal * (n.x() - n.y())};
        for (int k = 0; k < 4; ++k) {
            const double mag = std::abs(projection[k]);
            if (mag <= 1e-12) {
                continue;
            }
            auto& limit = limits[2 * k + (projection[k] < 0)];
            limit = std::min(limit, slack / (2 * mag * (gap + mag)));
        }
    }

    // 选择允许最大面积增益的方向，不叠加相互制约的伸长。

    const double stretch = *std::max_element(limits.begin(), limits.end());
    return stretch;
}

/**
 * @brief 用锚点内各段中点的可行伸长和有向体积密度估算收益。
 * @param g 与节点布局对应的世界分段几何（米）。
 * @param cover 按段排序且覆盖相应几何的世界支撑平面。
 * @param anchors 有序的起终点归一化参数。
 * @return 省略公共圆周率的分段体积增益（立方米）；无有效界为零。
 */
inline std::vector<double> sectionGains(const Geometry& g, const std::vector<SupportPlane>& cover,
                                        const std::array<double, 2>& anchors) {
    std::vector<double> gain(g.pieces(), 0.);
    size_t first = 0;

    for (int span = 0; span < int(g.pieces()); ++span) {
        size_t end = first;
        while (end < cover.size() && cover[end].span == span) {
            ++end;
        }
        const double a = std::max(g.breaks[span], anchors[0]), b = std::min(g.breaks[span + 1], anchors[1]);
        if (b > a && end > first) {
            const double h = g.breaks[span + 1] - g.breaks[span], t = (.5 * (a + b) - g.breaks[span]) / h;
            const auto section = cubic::evaluate<3>(g.curve(span), t, h);
            const double stretch = sectionStretch(section, t, cover, first, end);
            const double density = section.shape.col(0).cross(section.shape.col(1)).dot(section.first);
            if (std::isfinite(stretch)) {
                gain[span] = std::max(0., stretch * density * (b - a));
            }
        }
        first = end;
    }
    return gain;
}

/**
 * @brief 按障碍压力和上轮相对收益选择需要刷新支撑的段。
 * @param model 节点与共享导数一致的世界几何模型。
 * @param settings 已校验的优化配置。
 * @param feedback 上次联合扫描的逐节点压力和相对体积收益。
 * @return 逐段布尔掩码；反馈尺寸不符时不选任何段。
 */
inline std::vector<unsigned char> pressureSpans(const Model& model, const OptimizerSettings& settings,
                                                const JointFeedback& feedback) {
    const int n = model.basis.count;
    std::vector<unsigned char> spans(n - 1, 0);
    if (feedback.nodes.size() != static_cast<std::size_t>(n)) {
        return spans;
    }
    // 固定边界的法向不会改善，故仅使用障碍支撑的压力。

    auto pressure = [&](int span) {
        return std::max(feedback.nodes[span].pressure, feedback.nodes[span + 1].pressure);
    };
    for (int i = 0; i < std::min(settings.end_nodes, n - 1); ++i) {
        spans[i] = pressure(i) > 0;
        spans[n - 2 - i] = pressure(n - 2 - i) > 0;
    }
    if (settings.refresh_fraction > 0) {
        double gain = 0;
        for (const auto& node : feedback.nodes) {
            gain += node.gain;
        }
        auto nodeScore = [&](int i) {
            const auto& f = feedback.nodes[i];
            return f.pressure / (1 + f.gain / (model.basis.weight(i) * std::max(1e-12, gain)));
        };

        struct RankedSpan {
            double score;
            int span;
        };

        std::vector<RankedSpan> order;
        for (int i = 0; i < n - 1; ++i) {
            if (!spans[i]) {
                const double score = std::max(nodeScore(i), nodeScore(i + 1));
                if (score > 0) {
                    order.push_back({score, i});
                }
            }
        }
        std::stable_sort(order.begin(), order.end(), [](const auto& a, const auto& b) {
            return a.score > b.score;
        });
        const int count = std::min(int(order.size()), int(std::ceil((n - 1) * settings.refresh_fraction)));
        for (int i = 0; i < count; ++i) {
            spans[order[i].span] = 1;
        }
    }
    return spans;
}

/**
 * @brief 按旧覆盖的面积余量补选待换面片段，跳过两端均已选中的段。
 * @param model 节点与共享导数一致的世界几何模型。
 * @param geometry 与节点布局对应的世界分段几何（米）。
 * @param cover 按段排序且覆盖相应几何的世界支撑平面。
 * @param[in,out] spans 输入为压力候选，输出为两类候选的并集。
 * @param settings 已校验的优化配置。
 * @param[in,out] metrics 本次生成的计数和毫秒计时。
 * @return 无返回值；不修改几何或既有分离平面。
 */
inline void selectAreaSpans(const Model& model, const Geometry& geometry,
                            const std::vector<SupportPlane>& cover, std::vector<unsigned char>& spans,
                            const OptimizerSettings& settings, JetMetrics& metrics) {
    if (!settings.use_section_gain || !settings.refresh_shape || settings.refresh_fraction <= 0) {
        return;
    }
    const int n = model.basis.count;
    std::vector<unsigned char> nodes(n, 0);
    for (int span = 0; span < n - 1; ++span) {
        if (spans[span]) {
            nodes[span] = 1;
            nodes[span + 1] = 1;
        }
    }
    const auto gain = sectionGains(geometry, cover, model.anchor_parameters);
    std::vector<int> order;
    for (int span = 0; span < n - 1; ++span) {
        if (gain[span] > 0 && !(nodes[span] && nodes[span + 1])) {
            order.push_back(span);
        }
    }
    const int count = std::min(int(order.size()), int(std::ceil((n - 1) * settings.refresh_fraction)));

    // 只排序预算允许的前缀，收益相同时按段号确定顺序。

    std::partial_sort(order.begin(), order.begin() + count, order.end(), [&](int left, int right) {
        return gain[left] == gain[right] ? left < right : gain[left] > gain[right];
    });
    for (int rank = 0; rank < count; ++rank) {
        spans[order[rank]] = 1;
    }
    metrics.area_selected_spans += count;
}

/**
 * @brief 选择局部片段、刷新支撑并执行联合与端部修正。
 * @param[in,out] model 保存已接受节点值与共享导数的世界模型。
 * @param[in,out] cover 按段排序的旧覆盖及整段替换后的新覆盖。
 * @param length 正的世界种子折线总弧长（米）。
 * @param map 只读世界障碍索引，未预加机体净空。
 * @param bounds 有限且上下界有序的世界包围盒（米）。
 * @param options 已通过校验的几何及资源选项，长度以米计。
 * @param settings 已校验的优化配置。
 * @param[in,out] cache 当前种子布局的障碍查询缓存。
 * @param[in,out] timings 覆盖构造阶段的累计毫秒计时和计数。
 * @param layout 与当前几何分段对应的冻结查询域。
 * @param[in,out] metrics 本次生成的计数和毫秒计时。
 * @param deadline 跨阶段共用的截止时间。
 * @param[in,out] feedback 联合扫描的节点收益、压力与折算体积反馈。
 * @return 无返回值；收益不足时结束，超时抛出异常。
 */
inline void refineLocal(Model& model, std::vector<internal::detail::SupportPlane>& cover, double length,
                        const ObstacleIndex& map, const Bounds& bounds, const GeometryOptions& options,
                        const OptimizerSettings& settings, cubic::QueryCache& cache,
                        cubic::CoverMetrics& timings, const cubic::CoverLayout& layout, JetMetrics& metrics,
                        Deadline& deadline, JointFeedback& feedback) {
    const int n = model.basis.count;
    if (feedback.nodes.size() != static_cast<std::size_t>(n)) {
        return;
    }
    for (int round = 0; round < settings.refresh_rounds; ++round) {
        auto spans = pressureSpans(model, settings, feedback);
        const auto geometry = model.geometry();
        selectAreaSpans(model, geometry, cover, spans, settings, metrics);

        // 两类候选共用一次整段换面；只有成功刷新后才释放相邻节点。

        const bool has_candidates = std::any_of(spans.begin(), spans.end(), [](unsigned char selected) {
            return selected != 0;
        });
        if (!has_candidates && !settings.end_steps) {
            break;
        }
        const double old_volume = feedback.volume, old_end_gain = metrics.end_volume_gain;
        const auto rebuilt = has_candidates
                                 ? refreshCover(geometry, cover, spans, map, bounds, options, cache,
                                                timings, layout, metrics, deadline, settings)
                                 : spans;
        std::vector<unsigned char> nodes(n, 0);
        for (int span = 0; span < n - 1; ++span) {
            if (rebuilt[span]) {
                nodes[span] = 1;
                nodes[span + 1] = 1;
            }
        }
        std::vector<unsigned char> support_spans(n - 1, 0);
        for (int i = 0; i < n - 1; ++i) {
            if (nodes[i] || nodes[i + 1]) {
                support_spans[i] = 1;
            }
        }
        // 端部中心块还需要两侧未刷新的相邻约束。

        if (settings.end_steps) {
            for (int i = 0; i < std::min(settings.end_nodes, n - 1); ++i) {
                support_spans[i] = support_spans[n - 2 - i] = 1;
            }
        }
        StageTimer setup(settings.profile);
        GroupBuildMetrics grouping;
        auto constraints = buildSupportGroups(model, cover, grouping, &support_spans, &deadline);
        metrics.local_setup_ms += setup.elapsed();
        if (settings.refresh_shape) {
            auto local = settings;
            local.joint_sweeps = 1;
            const double before = metrics.milliseconds;
            if (!optimizeJointJets(model, length, options, local, metrics, deadline, *constraints, &nodes,
                                   &feedback)) {
                break;
            }
            metrics.local_joint_ms += metrics.milliseconds - before;
        }
        if (settings.end_steps) {
            optimizeEnds(model, options, length, settings, *constraints, metrics, deadline);
        }
        feedback.volume += metrics.end_volume_gain - old_end_gain;
        if (feedback.volume - old_volume < 1e-4 * old_volume) {
            break;
        }
    }
}
} // namespace SweepCorridor::internal::h3
