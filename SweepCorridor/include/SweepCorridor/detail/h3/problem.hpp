// SPDX-License-Identifier: MIT
#pragma once
#include "model.hpp"
#include <iterator>
#include <map>
#include <tuple>

namespace SweepCorridor::internal::h3 {
struct Group : cubic::SupportGroup {
    int span = 0;
    Eigen::Vector4d bernstein;

    struct SingleSupport {
        Vec3 normal, constant;
        Eigen::Vector2d q;
        Eigen::Matrix3d shape_gram;
    };

    std::vector<SingleSupport> single_supports;

    /**
     * @brief 为单节点支撑预计算六维变量中的锥映射。
     * @return 无返回值；双节点组不处理，剪枝后调用一次。
     */
    void prepareSingle() {
        if (count != 1) {
            return;
        }
        single_supports.reserve(retained);
        for (size_t i = 0; i < retained; ++i) {
            const auto& p = supports[i];
            SingleSupport s;
            s.normal = center_weights[0] * p.normal;
            s.q = maps[0].transpose() * p.normal;
            s.constant = p.project(reference);
            const double a = s.q[0], b = s.q[1];
            s.shape_gram << a * a, a * b, 0, a * b, a * a + b * b, a * b, 0, a * b, b * b;
            single_supports.push_back(std::move(s));
        }
    }

    /**
     * @brief 在六维节点空间直接累加保留支撑的障碍微分。
     * @tparam WithValue 是否同时累加对数障碍值。
     * @param x 按节点连续存放的六维状态（米）。
     * @param mu 非负的约束障碍系数。
     * @param[in,out] gradient 已分配的梯度累加器。
     * @param[in,out] hessian 已分配的曲率累加器，锚点项须同时请求梯度。
     * @param[in,out] cost 目标值累加器，关闭计值时不变。
     * @return 全部投影严格在锥内为真；失败时丢弃本轮累加结果。
     */
    template <bool WithValue>
    bool singleJets(const Eigen::VectorXd& x, double mu, Eigen::VectorXd& gradient,
                    BlockTridiagonal& hessian, double& cost) const {
        State g = State::Zero();
        Block h = Block::Zero();
        const auto state = x.segment<stateSize>(first);
        for (const auto& p : single_supports) {
            const Vec3 v(p.constant[0] - p.normal.dot(state.head<3>()),
                         p.constant[1] + p.q.dot(state.segment<2>(radiusXX)),
                         p.constant[2] + p.q.dot(state.tail<2>()));
            const double slack = v[0] * v[0] - v.tail<2>().squaredNorm();
            if (v[0] <= 0 || slack <= 0) {
                return false;
            }
            if constexpr (WithValue) {
                cost -= mu * std::log(slack);
            }
            const double f = 2 * mu / slack;
            State a;
            a.head<3>() = v[0] * p.normal;
            a.tail<3>() << v[1] * p.q[0], v[1] * p.q[1] + v[2] * p.q[0], v[2] * p.q[1];
            g += f * a;
            h.noalias() += (2 * f / slack) * a * a.transpose();
            h.topLeftCorner<3, 3>().noalias() -= f * p.normal * p.normal.transpose();
            h.bottomRightCorner<3, 3>() += f * p.shape_gram;
        }
        gradient.segment<stateSize>(first) += g;
        hessian.diagonal[first / stateSize] += h;
        return true;
    }

    /**
     * @brief 将世界微分回传到相邻两个节点的带状系统。
     * @param gradient_world 九维世界控制圆盘梯度。
     * @param curvature 九维世界控制圆盘的曲率矩阵。
     * @param[in,out] gradient 已分配的梯度累加器。
     * @param[in,out] hessian 已分配的曲率累加器，锚点项须同时请求梯度。
     * @return 无返回值；要求双节点组和已分配的累加器。
     */
    void accumulate(const V9& gradient_world, const Eigen::Matrix<double, 9, 9>& curvature,
                    Eigen::VectorXd& gradient, BlockTridiagonal& hessian) const {
        accumulateGradient(gradient_world, gradient);
        const Map left = projectColumns(curvature, maps[0], center_weights[0]);
        const Map right = projectColumns(curvature, maps[1], center_weights[1]);
        const int node = first / stateSize;
        hessian.diagonal[node] += projectRows(maps[0], center_weights[0], left);
        hessian.lower[node] += projectRows(maps[1], center_weights[1], left);
        hessian.diagonal[node + 1] += projectRows<true>(maps[1], center_weights[1], right);
    }
};

struct Cone {
    int node;
    Vec3 constant;
    Eigen::Matrix<double, 3, 12> map;
    Eigen::Matrix<double, 12, 12> curvature;

    /**
     * @brief 计算两节点之间的纵向推进锥坐标。
     * @param x 按节点连续存放的六维状态（米）。
     * @return 轴向推进和两个形状分量（米）。
     */
    Vec3 value(const Eigen::VectorXd& x) const {
        return constant + map * x.segment<pairSize>(stateOffset(node));
    }

    /**
     * @brief 累加纵向推进锥的梯度和曲率。
     * @param v 当前纵向推进的三维锥坐标（米）。
     * @param mu 非负的约束障碍系数。
     * @param slack 严格为正的平方锥松弛（平方米）。
     * @param[in,out] g 全局梯度累加器。
     * @param[in,out] h 全局带状曲率累加器。
     * @return 无返回值；仅在锥严格可行时调用。
     */
    void accumulate(const Vec3& v, double mu, double slack, Eigen::VectorXd& g, BlockTridiagonal& h) const {
        const Vec3 signed_v(-v[0], v[1], v[2]);
        const Eigen::Matrix<double, 12, 1> a = map.transpose() * signed_v;
        const double f = 2 * mu / slack;
        g.segment<pairSize>(stateOffset(node)) += f * a;
        const Eigen::Matrix<double, 12, 12> block = (2 * f / slack) * a * a.transpose() + f * curvature;
        h.diagonal[node] += block.topLeftCorner<6, 6>();
        h.diagonal[node + 1] += block.bottomRightCorner<6, 6>();
        h.lower[node] += block.bottomLeftCorner<6, 6>();
    }
};

struct Problem {
    const Model& model;
    const GeometryOptions& options;
    OptimizerSettings settings;
    const cubic::JacobianRequirement regularity;

    struct Constraints {
        std::vector<Group> groups;
        int count = 0, retained = 0, merged = 0, axes = 0;
    };

    std::shared_ptr<const Constraints> geometry;
    std::shared_ptr<const Energy> energy;
    const BlockTridiagonal& quadratic;
    const Eigen::VectorXd& linear;
    std::vector<Cone> cuts;
    bool reused_construction = false;
    double pruning_ms = 0;
    int basis_cache_hits = 0, basis_cache_misses = 0, group_lookup_reuses = 0;

    /**
     * @brief 固定共享导数并构造节点优化问题。
     * @param m 节点与共享导数一致的世界几何模型。
     * @param cover 按段排序且覆盖相应几何的世界支撑平面。
     * @param length 正的世界种子折线总弧长（米）。
     * @param o 已通过校验的几何及资源选项，长度以米计。
     * @param s 已校验的优化配置。
     * @param e 可选的同一导数及权重下的预装配能量。
     * @param previous 可选的同一网格和覆盖下的前序问题。
     * @param progress 是否构造额外的纵向推进锥。
     * @return 无返回值；仅相同模型、权重及覆盖可复用缓存。
     */
    Problem(const Model& m, const std::vector<internal::detail::SupportPlane>& cover, double length,
            const GeometryOptions& o, const OptimizerSettings& s, std::shared_ptr<const Energy> e = {},
            const Problem* previous = nullptr, bool progress = true, const Deadline* deadline = nullptr);
    /**
     * @brief 计算全局二次能量和内点障碍，不含体积与锚点。
     * @param x 按节点连续存放的六维状态（米）。
     * @param mu 非负的约束障碍系数。
     * @param[out] g 可选的全局节点梯度，空指针表示不输出。
     * @param[out] h 可选的全局块三对角曲率，空指针表示不输出。
     * @param evaluate_cost 是否计算目标值，关闭时仍检查严格可行性。
     * @return 目标值，关闭计值时为零；约束不可行时为正无穷。
     */
    double objective(const Eigen::VectorXd& x, double mu, Eigen::VectorXd* g = nullptr,
                     BlockTridiagonal* h = nullptr, bool evaluate_cost = true) const;
    /**
     * @brief 沿给定方向缓存二次目标和各锥障碍的线搜索系数。
     * @param x 按节点连续存放的六维状态（米）。
     * @param direction 与节点状态同维的搜索方向（米）。
     * @param mu 非负的约束障碍系数。
     * @param line 可移入旧模型复用存储，所有系数重新计算。
     * @return 带可行步长上限的模型；起点必须严格可行。
     */
    LineModel prepareLine(const Eigen::VectorXd& x, const Eigen::VectorXd& direction, double mu,
                          LineModel line = {}) const;
    /**
     * @brief 按递减障碍参数执行带状牛顿迭代。
     * @param[in,out] x 当前全局节点状态及最后接受的可行解（米）。
     * @param[in,out] metrics 本次生成的计数和毫秒计时。
     * @param deadline 跨阶段共用的截止时间。
     * @return 无返回值；停滞保留可行状态，超时或数值失败抛出异常。
     */
    void optimize(Eigen::VectorXd& x, OptimizerMetrics& metrics, const Deadline& deadline) const;
};

struct GroupBuildMetrics {
    int hits = 0, misses = 0, reuses = 0;
};

struct SupportRows {
    Curve<3, Eigen::Vector2d> weights;
    Curve<3, V9> offsets;
    Curve<3, Eigen::Vector4d> bernstein;

    /**
     * @brief 将节点权重、导数偏置和插值基限制到支撑子区间。
     * @param model 节点与共享导数一致的世界几何模型。
     * @param plane 含有效片段编号和局部区间的支撑平面。
     * @return 无返回值；平面所属段与区间须有效。
     */
    SupportRows(const Model& model, const SupportPlane& plane) {
        const Curve<3, Eigen::Vector2d> nodal{{{1, 0}, {1, 0}, {0, 1}, {0, 1}}};
        weights = cubic::restrictCurve<3>(nodal, plane.begin, plane.end);
        offsets = cubic::restrictCurve<3>(model.offsets(plane.span), plane.begin, plane.end);
        Curve<3, Eigen::Vector4d> identity;
        for (int index = 0; index < 4; ++index) {
            identity[index] = Eigen::Vector4d::Unit(index);
        }
        bernstein = cubic::restrictCurve<3>(identity, plane.begin, plane.end);
    }

    /**
     * @brief 为限制曲线的一行确定相关节点、标架和参考偏置。
     * @param model 节点与共享导数一致的世界几何模型。
     * @param span 有效的零基片段编号。
     * @param row 限制曲线上零至三的控制点编号。
     * @return 至多跨两个相邻节点的支撑组。
     */
    Group makeGroup(const Model& model, int span, int row) const {
        Group group;
        group.reference = offsets[row];
        group.span = span;
        group.bernstein = bernstein[row];
        group.count = 0;
        for (int side = 0; side < 2; ++side) {
            const double weight = weights[row][side];
            if (weight == 0) {
                continue;
            }
            if (!group.count) {
                group.first = stateOffset(span + side);
            }
            group.center_weights[group.count] = weight;
            group.maps[group.count] = weight * model.frames[span + side];
            group.reference.head<3>() += weight * model.reference[span + side];
            ++group.count;
        }
        return group;
    }
};

/**
 * @brief 合并法向完全相同的平面并标记轴对齐行。
 * @param[in,out] supports 待合并的同一控制圆盘支撑列表。
 * @return 去除的冗余行数，保留最紧约束。
 */
inline size_t mergeSupports(std::vector<cubic::Support>& supports) {
    auto key = [](const auto& p) {
        return std::make_tuple(p.normal[0], p.normal[1], p.normal[2]);
    };
    std::sort(supports.begin(), supports.end(), [&](const auto& a, const auto& b) {
        return key(a) < key(b);
    });
    size_t count = 0;
    for (const auto& p : supports) {
        if (count && key(p) == key(supports[count - 1])) {
            auto& tight = supports[count - 1];
            if (p.bound < tight.bound) {
                tight = p;
            } else if (p.bound == tight.bound) {
                tight.obstacle &= p.obstacle;
            }
        } else {
            supports[count++] = p;
        }
    }

    // 合并结束后再标记轴向快路径，避免标记被覆盖。

    const auto removed = supports.size() - count;
    supports.resize(count);
    for (auto& p : supports) {
        for (int a = 0; a < 3; ++a) {
            if (p.normal[a] != 0 && p.normal[(a + 1) % 3] == 0 && p.normal[(a + 2) % 3] == 0) {
                p.axis = a;
            }
        }
    }

    return removed;
}

/**
 * @brief 按子区间复用基函数并对共享端点去重。
 * @param model 节点与共享导数一致的世界几何模型。
 * @param cover 按段排序且覆盖相应几何的世界支撑平面。
 * @param[in,out] metrics 本次生成的计数和毫秒计时。
 * @param spans 可选的逐段掩码，空指针表示全部片段。
 * @return 未剪枝的支撑组集合；指定段掩码时仅构造选中段。
 */
inline std::shared_ptr<Problem::Constraints>
buildSupportGroups(const Model& model, const std::vector<SupportPlane>& cover, GroupBuildMetrics& metrics,
                   const std::vector<unsigned char>* spans = nullptr, const Deadline* deadline = nullptr) {
    auto data = std::make_shared<Problem::Constraints>();
    constexpr size_t rows_per_span = 4;
    struct Interval {
        double begin, end;
        std::array<int, rows_per_span> ids;
    };
    struct Index {
        std::map<std::pair<double, double>, size_t> rows;
        std::map<double, int> endpoints;

        void insert(const Interval& row, size_t position) {
            rows.emplace(std::make_pair(row.begin, row.end), position);
            endpoints.try_emplace(row.begin, row.ids[0]);
            if (row.begin != row.end) {
                endpoints.try_emplace(row.end, row.ids[3]);
            }
        }
    };
    constexpr size_t flat_limit = 64;
    constexpr size_t typical_supports = 16;
    data->groups.reserve(rows_per_span * model.basis.count);
    std::vector<int> knots(model.basis.count, -1);
    std::vector<Interval> intervals;
    std::unique_ptr<Index> lookup;
    auto checkDeadline = [deadline, work = 0u]() mutable {
        if ((++work & 1023u) == 0 && deadline) {
            deadline->check();
        }
    };
    int span = -1;
    for (const auto& plane : cover) {
        checkDeadline();
        if (spans && !(*spans)[plane.span]) {
            continue;
        }
        if (span != plane.span) {
            span = plane.span;
            intervals.clear();
            lookup.reset();
        }
        auto found = intervals.end();
        if (lookup) {
            const auto match = lookup->rows.find({plane.begin, plane.end});
            if (match != lookup->rows.end()) {
                found = intervals.begin() + match->second;
            }
        } else {
            found = std::find_if(intervals.begin(), intervals.end(), [&](const Interval& row) {
                return row.begin == plane.begin && row.end == plane.end;
            });
        }
        const int count = plane.begin == plane.end ? 1 : rows_per_span;
        if (found == intervals.end()) {
            ++metrics.misses;
            const SupportRows rows(model, plane);
            Interval row{plane.begin, plane.end, {-1, -1, -1, -1}};

            // 整段端点用全局节点编号；段内端点仅与已见区间精确匹配，点约束只占一行。

            for (int index = 0; index < count; ++index) {
                int& id = row.ids[index];
                int* knot = nullptr;
                if (index == 0 || index == 3) {
                    const double position = index == 0 ? plane.begin : plane.end;
                    if (position == 0 || position == 1) {
                        knot = &knots[span + (position == 1)];
                        id = *knot;
                    } else if (lookup) {
                        const auto endpoint = lookup->endpoints.find(position);
                        if (endpoint != lookup->endpoints.end()) {
                            id = endpoint->second;
                        }
                    } else {
                        for (const auto& previous : intervals) {
                            if (previous.begin == position || previous.end == position) {
                                id = previous.ids[previous.begin == position ? 0 : 3];
                                break;
                            }
                        }
                    }
                }
                if (id < 0) {
                    id = int(data->groups.size());
                    if (knot) {
                        *knot = id;
                    }
                    data->groups.push_back(rows.makeGroup(model, span, index));
                    data->groups.back().supports.reserve(typical_supports);
                }
            }
            intervals.push_back(row);
            found = std::prev(intervals.end());
            if (lookup) {
                lookup->insert(row, intervals.size() - 1);
            } else if (intervals.size() > flat_limit) {
                lookup = std::make_unique<Index>();
                for (size_t position = 0; position < intervals.size(); ++position) {
                    lookup->insert(intervals[position], position);
                }
            }
        } else {
            ++metrics.hits;
            metrics.reuses += count;
        }
        for (int index = 0; index < count; ++index) {
            auto& supports = data->groups[found->ids[index]].supports;
            supports.push_back({plane.normal, plane.bound});
            supports.back().obstacle = plane.obstacle;
        }
    }
    for (auto& group : data->groups) {
        checkDeadline();
        data->merged += mergeSupports(group.supports);
    }
    return data;
}

/**
 * @brief 固定共享导数并构造节点优化问题。
 * @param m 节点与共享导数一致的世界几何模型。
 * @param cover 按段排序且覆盖相应几何的世界支撑平面。
 * @param length 正的世界种子折线总弧长（米）。
 * @param o 已通过校验的几何及资源选项，长度以米计。
 * @param s 已校验的优化配置。
 * @param e 可选的同一导数及权重下的预装配能量。
 * @param previous 可选的同一网格和覆盖下的前序问题。
 * @param progress 是否构造额外的纵向推进锥。
 * @return 无返回值；仅相同模型、权重及覆盖可复用缓存。
 */
inline Problem::Problem(const Model& m, const std::vector<internal::detail::SupportPlane>& cover,
                        double length, const GeometryOptions& o, const OptimizerSettings& s,
                        std::shared_ptr<const Energy> e, const Problem* previous, bool progress,
                        const Deadline* deadline)
    : model(m), options(o), settings(s), regularity(s.regularity(length)),
      energy(e ? std::move(e) : std::make_shared<Energy>(m, length, s)), quadratic(energy->quadratic),
      linear(energy->linear) {
    if (previous) {
        geometry = previous->geometry;
        reused_construction = true;
    } else {
        GroupBuildMetrics group_metrics;
        auto data = buildSupportGroups(m, cover, group_metrics, nullptr, deadline);
        basis_cache_hits += group_metrics.hits;
        basis_cache_misses += group_metrics.misses;
        group_lookup_reuses += group_metrics.reuses;
        StageTimer timer(settings.profile);
        cubic::PruningWorkspace work;
        for (auto& g : data->groups) {
            cubic::pruneProjectedSupports(g, m.x, o.max_offset, o.max_radius, work);
            work.redundant.clear();
            for (const auto& support : g.supports) {
                if (support.redundant) {
                    work.redundant.push_back(support);
                } else {
                    g.supports[g.retained++] = support;
                }
            }
            std::copy(work.redundant.begin(), work.redundant.end(), g.supports.begin() + g.retained);
            data->count += g.supports.size();
            data->retained += g.retained;
            for (size_t j = 0; j < g.retained; ++j) {
                data->axes += g.supports[j].axis >= 0;
            }
        }
        for (auto& g : data->groups) {
            g.prepareSingle();
        }
        pruning_ms = timer.elapsed();
        geometry = std::move(data);
    }

    // 冻结导数时，两端差分不变，仅中间差分需要推进锥。

    if (!progress) {
        return;
    }
    const auto initial = m.geometry();
    cuts.reserve(m.basis.count - 1);
    for (int i = 0; i < m.basis.count - 1; ++i) {
        const double h = m.basis.breaks[i + 1] - m.basis.breaks[i];
        const V9 offset = pack(3 * (m.reference[i + 1] - m.reference[i]), Mat32::Zero()) -
                          h * (m.jets[i] + m.jets[i + 1]);
        for (double t : {0., .5, 1.}) {
            const auto section = initial.section(m.basis.breaks[i] + t * h);
            const Vec3 n = section.shape.col(0).cross(section.shape.col(1)).normalized();
            Cone c;
            c.node = i;
            c.constant = Vec3(n.dot(offset.head<3>()) - 1e-5 * length * h,
                              n.dot(offset.segment<3>(worldAxisU)), n.dot(offset.tail<3>()));
            for (int k = 0; k < 2; ++k) {
                const Map j = (k ? 3. : -3.) * m.jacobian(i + k);
                for (int channel = 0; channel < 3; ++channel) {
                    c.map.block<1, 6>(channel, stateOffset(k)) =
                        n.transpose() * j.block<3, 6>(spatialSize * channel, 0);
                }
            }
            const Vec3 v = c.value(m.x);
            if (v[0] <= v.tail<2>().norm() + 1e-9) {
                continue;
            }
            Eigen::Matrix<double, 3, 12> signed_map = c.map;
            signed_map.row(0) *= -1;
            c.curvature = c.map.transpose() * signed_map;
            cuts.push_back(std::move(c));
        }
    }
}
} // namespace SweepCorridor::internal::h3
