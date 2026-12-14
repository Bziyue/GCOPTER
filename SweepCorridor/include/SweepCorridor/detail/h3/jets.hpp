// SPDX-License-Identifier: MIT
#pragma once
#include "anchors.hpp"

namespace SweepCorridor::internal::h3 {
struct JetMetrics {
    int accepted = 0, rejected = 0, joint_steps = 0, joint_backtracks = 0, joint_groups = 0,
        joint_supports = 0;
    double milliseconds = 0, fraction_sum = 0, joint_setup_ms = 0, joint_assembly_ms = 0,
           joint_solve_ms = 0, joint_line_ms = 0, joint_refresh_ms = 0;
    int end_steps = 0, end_trials = 0;
    double end_ms = 0, end_volume_gain = 0;
    int refresh_attempts = 0, refresh_spans = 0, refresh_failures = 0, refresh_cache_hits = 0;
    double refresh_ms = 0, local_setup_ms = 0, local_joint_ms = 0;
    int area_selected_spans = 0;
    bool core_smoothed = false;
};

struct JointFeedback {
    double volume = 0;

    struct Node {
        double gain = 0, pressure = 0;
    };

    std::vector<Node> nodes;
};

/**
 * @brief 按各支撑的子区间裁剪单个共享导数的步长。
 * @param before 试探前的四个控制圆盘（米）。
 * @param change 单位步长的控制圆盘变化量（米）。
 * @param control_index 当前导数作用的内部控制点编号，一或二。
 * @param cover 按段排序且覆盖相应几何的世界支撑平面。
 * @param ids 当前段在支撑数组中的合法索引。
 * @param alpha 非负的无量纲试探步长。
 * @return 保留内点余量的步长，不超过输入上限。
 */
inline double clipJet(const Curve<3, V9>& before, const Curve<3, V9>& change, int control_index,
                      const std::vector<SupportPlane>& cover, const std::vector<int>& ids, double alpha) {
    for (int id : ids) {
        const auto& p = cover[id];
        auto clip = [&](const V9& control, const V9& increment) {
            const cubic::Support support{p.normal, p.bound};
            const auto boundary =
                coneBoundary(support.project(control), support.projectDirection(increment));
            const double limit = boundary.clip(INFINITY);
            if (limit <= alpha) {
                alpha = boundaryFraction * limit;
            }
        };
        if (p.begin == 0 && p.end == 1) {
            // 整段仅有一个内部控制圆盘依赖该共享导数。

            const int j = control_index;
            clip(before[j], change[j]);
        } else {
            const auto a = cubic::restrictCurve<3>(before, p.begin, p.end);
            const auto b = cubic::restrictCurve<3>(change, p.begin, p.end);
            for (int j = 0; j < (p.begin == p.end ? 1 : 4); ++j) {
                clip(a[j], b[j]);
            }
        }
    }

    return alpha;
}

/**
 * @brief 仅更新落在受影响片段内的锚点。
 * @param model 节点与共享导数一致的世界几何模型。
 * @param begin 区间起始索引（含）。
 * @param end 右开区间末端索引。
 * @param[in,out] anchors 按参数升序排列的起终点锚点。
 * @return 两锚点仍严格内含且有序时为真，失败不写回。
 */
inline bool relocateAnchors(const Model& model, int begin, int end, std::array<Anchor, 2>& anchors) {
    if (anchors[0].span >= end || anchors[1].span < begin ||
        (anchors[0].span < begin && anchors[1].span >= end)) {
        return true;
    }

    // 在副本上求根，两端顺序有效后才整体写回。

    auto trial = anchors;
    for (int side = 0; side < 2; ++side) {
        if (trial[side].span < begin || trial[side].span >= end) {
            continue;
        }
        const Vec3& point = side ? model.reference.back() : model.reference.front();
        if (!locateAnchor(model, model.x, point, trial[side], false)) {
            return false;
        }
    }
    if (trial[0].u >= trial[1].u) {
        return false;
    }
    anchors = trial;
    return true;
}

struct JetTrial {
    int begin, end;
    std::array<Curve<3, V9>, 2> before, change;

    /**
     * @brief 在副本上检验一个共享导数更新，不改变模型。
     * @param model 含当前分段节点的模型。
     * @param alpha 已按支撑裁剪的非负步长。
     * @param old_energy 原相邻片段的二阶导平方积分（平方米）。
     * @param requirement 尚未按段宽缩放的全局正则性要求。
     * @return 所有受影响段均可认证且总弯曲能量不增时为真。
     */
    bool accepts(const Model& model, double alpha, double old_energy,
                 cubic::JacobianRequirement requirement) const {
        double energy = 0;
        for (int span = begin; span < end; ++span) {
            auto candidate = before[span - begin];
            for (int index = 0; index < 4; ++index) {
                candidate[index] += alpha * change[span - begin][index];
            }
            const double width = model.basis.breaks[span + 1] - model.basis.breaks[span];
            cubic::Certificate certificate;
            if (!cubic::jacobianCertificate<3>(candidate, certificate, requirement.onSpan(width))) {
                return false;
            }
            energy += patchBending(candidate, width);
        }
        return energy <= old_energy + 1e-10 * (1 + old_energy);
    }

    /**
     * @brief 将已认证的导数更新写入邻段几何缓存。
     * @param[in,out] geometry 与试探前布局一致的世界几何（米）。
     * @param alpha 已通过锚点和正则性检查的步长。
     * @return 无返回值；不修改其他片段。
     */
    void commit(Geometry& geometry, double alpha) const {
        for (int span = begin; span < end; ++span) {
            for (int index = 0; index < 4; ++index) {
                geometry.controls[4 * span + index] =
                    before[span - begin][index] + alpha * change[span - begin][index];
            }
        }
    }
};

/**
 * @brief 逐节点向自然三次导数移动并检验支撑、能量和正则性。
 * @param[in,out] m 保存已接受节点值与共享导数的世界模型。
 * @param cover 按段排序且覆盖相应几何的世界支撑平面。
 * @param[in,out] metrics 本次生成的计数和毫秒计时。
 * @param deadline 跨阶段共用的截止时间。
 * @param profile 是否记录分阶段耗时。
 * @param requirement 全局归一化参数下尚未乘段宽的正则性要求。
 * @return 无返回值；拒绝的更新不改变模型，超时抛出异常。
 */
inline void updateJets(Model& m, const std::vector<internal::detail::SupportPlane>& cover,
                       JetMetrics& metrics, const Deadline& deadline, bool profile,
                       cubic::JacobianRequirement requirement) {
    StageTimer timer(profile);
    const auto target = naturalJets(m);
    auto g = m.geometry();
    std::vector<std::vector<int>> planes(g.pieces());
    for (int k = 0; k < int(cover.size()); ++k) {
        planes[cover[k].span].push_back(k);
    }
    std::array<Anchor, 2> anchors;
    for (int end = 0; end < 2; ++end) {
        anchors[end].u = m.anchor_parameters[end];
    }
    if (!std::isfinite(anchorObjective(m, m.x, anchors, 1.))) {
        return;
    }
    for (int node = 0; node < m.basis.count; ++node) {
        deadline.check();
        const V9 delta = target[node] - m.jets[node];
        const int begin = std::max(0, node - 1), end = std::min(node + 1, m.basis.count - 1);
        JetTrial trial{begin, end, {}, {}};
        auto& before = trial.before;
        auto& change = trial.change;
        double alpha = 1, old_energy = 0;
        for (int span = begin; span < end; ++span) {
            const int local = span - begin;
            const double h = m.basis.breaks[span + 1] - m.basis.breaks[span];
            before[local] = g.curve(span);
            for (auto& v : change[local]) {
                v.setZero();
            }
            change[local][span == node ? 1 : 2] = (span == node ? 1. : -1.) * (h / 3) * delta;
            old_energy += patchBending(before[local], h);
            alpha = clipJet(before[local], change[local], span == node ? 1 : 2, cover, planes[span], alpha);
        }

        // 先验证两侧片段，再试更新移动锚点。

        const V9 old = m.jets[node];
        bool accepted = false;
        for (int attempt = 0; attempt < 16 && alpha > 1e-9; ++attempt, alpha *= .5) {
            if (!trial.accepts(m, alpha, old_energy, requirement)) {
                continue;
            }
            m.jets[node] = old + alpha * delta;
            if (!relocateAnchors(m, begin, end, anchors)) {
                m.jets[node] = old;
                continue;
            }
            trial.commit(g, alpha);
            accepted = true;
            break;
        }
        if (accepted) {
            ++metrics.accepted;
            metrics.fraction_sum += alpha;
        } else {
            ++metrics.rejected;
            m.jets[node] = old;
        }
    }
    for (int end = 0; end < 2; ++end) {
        m.anchor_parameters[end] = anchors[end].u;
    }
    m.cacheQuadrature();
    metrics.milliseconds += timer.elapsed();
}
} // namespace SweepCorridor::internal::h3
