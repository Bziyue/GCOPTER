// SPDX-License-Identifier: MIT
#pragma once
#include "solve.hpp"
#include "jets.hpp"
#include "joint_jets.hpp"
#include "end_blocks.hpp"
#include "local_refinement.hpp"
#include "wall_quality.hpp"
#include "inflation_cover.hpp"

namespace SweepCorridor::internal::h3 {
using cubic::certify;
using cubic::CoverLayout;
using cubic::DeadlineExceeded;
using cubic::Failure;
using cubic::QueryCache;

struct Result {
    Geometry corridor;
    std::vector<detail::SupportPlane> cover;
    OptimizerMetrics optimizer;
    cubic::CoverMetrics cover_metrics;
    double total_ms = 0, initialization_ms = 0;
    int refinements = 0, initialization_attempts = 0;
    Status status = Status::InitializationFailed;
    std::string message;
    JetMetrics jets;
    bool coarse_start_used = false, intermediate_radius_used = false;
};

struct GenerationContext {
    const std::vector<Vec3>& seed;
    const ObstacleIndex& index;
    const Bounds& bounds;
    const GeometryOptions& options;
    const OptimizerSettings& configuration;
    double length;
    Deadline& deadline;
    Result& result;
};

struct GridRun {
    const GenerationContext& context;
    OptimizerSettings settings;
    Model model;
    CoverLayout layout;
    QueryCache cache;
    std::vector<SupportPlane> cover;
    bool intermediate = false;

    /**
     * @brief 为单个候选网格建立独立模型和覆盖布局。
     * @param input 持有种子、地图、预算和结果引用的生成上下文。
     * @param initial 当前网格的原生初始模型。
     * @return 无返回值；依赖的生成上下文须保持有效。
     */
    GridRun(const GenerationContext& input, Model initial)
        : context(input), settings(input.configuration), model(std::move(initial)), layout(makeLayout()) {
    }

    /**
     * @brief 依据冻结种子、节点和世界边界划定查询域。
     * @return 与当前网格一一对应的不可变布局数据。
     */
    CoverLayout makeLayout() const {
        StageTimer timer(settings.profile);
        CoverLayout next(model.basis.breaks, context.seed, context.bounds, context.options,
                         &context.deadline);
        const double elapsed = timer.elapsed();
        auto& metrics = context.result.cover_metrics;
        metrics.topology_ms += elapsed;
        metrics.total_ms += elapsed;
        ++metrics.topology_builds;
        return next;
    }

    /**
     * @brief 在当前布局中为所有片段重建分离平面。
     * @param geometry 与节点布局对应的世界分段几何（米）。
     * @return 无返回值；覆盖失败抛出异常并保留旧覆盖。
     */
    void rebuildCover(const Geometry& geometry) {
        cover = inflationCover(geometry, context.index, context.bounds, context.options, cache,
                               context.result.cover_metrics, context.deadline, layout, settings);
    }

    /**
     * @brief 检查完整支撑、逐点正则性及法向推进下界。
     * @param geometry 与节点布局对应的世界分段几何（米）。
     * @return 所有连续证书均成立时为真。
     */
    bool certified(const Geometry& geometry) const {
        return certify(geometry, cover, context.options.certificate_depth,
                       settings.regularity(context.length))
            .safe();
    }

    /**
     * @brief 回退初始半径并同步调整所有优化阶段的弯曲倍率。
     * @param use_intermediate 是否保留一半半径余量并提高弯曲权重。
     * @return 无返回值；重算共享导数，下一轮须重新认证。
     */
    void reduceRadius(bool use_intermediate) {
        settings = context.configuration;
        intermediate = use_intermediate;
        const double fraction = intermediate ? .5 : 0.;
        if (intermediate) {
            settings.bending_weight /= fraction;
            if (settings.corrector_iterations > 0) {
                settings.corrector_iterations = std::max(3, settings.corrector_iterations);
            }
        }
        model.shrinkRadii(Model::initialFloor(context.options), fraction);
    }

    /**
     * @brief 构造可复用的初始能量和支撑并核实严格内点。
     * @return 首轮问题；不可行时抛出净空不足异常。
     */
    std::unique_ptr<Problem> initialProblem() {
        StageTimer timer(settings.profile);
        auto problem = std::make_unique<Problem>(model, cover, context.length, context.options, settings,
                                                 nullptr, nullptr, false, &context.deadline);
        auto& metrics = context.result.optimizer;
        const double elapsed = timer.elapsed();
        ++metrics.energy_builds;
        metrics.initial_problem_ms += elapsed;
        metrics.setup_ms += elapsed;
        metrics.initial_pruning_ms += problem->pruning_ms;
        metrics.pruning_ms += problem->pruning_ms;
        metrics.basis_cache_hits += problem->basis_cache_hits;
        metrics.basis_cache_misses += problem->basis_cache_misses;
        metrics.group_lookup_reuses += problem->group_lookup_reuses;

        // 用初轮障碍参数确认起点严格可行。

        if (!std::isfinite(problem->objective(model.x, .003 / model.basis.count))) {
            throw Failure{Status::InsufficientClearance, "initial SOC interior"};
        }
        return problem;
    }

    /**
     * @brief 依次尝试净空半径、可选中间半径与半径下限。
     * @return 通过覆盖、正则性与内点检查的问题；全部失败返回空指针。
     */
    std::unique_ptr<Problem> initialize() {
        const int attempts = settings.intermediate_radius ? 3 : 2;
        for (int attempt = 0; attempt < attempts; ++attempt) {
            ++context.result.initialization_attempts;
            context.deadline.check();
            if (attempt) {
                reduceRadius(settings.intermediate_radius && attempt == 1);
            }

            // 完整覆盖和全截面证书通过后，才建立严格内点问题。

            try {
                const auto geometry = model.geometry();
                rebuildCover(geometry);
                if (!certified(geometry)) {
                    throw Failure{Status::VerificationFailed, "initial full-disk certificate"};
                }
                return initialProblem();
            } catch (const Failure& error) {
                context.result.message = error.message;
            }
        }
        return nullptr;
    }

    /**
     * @brief 精确二分粗模型与支撑，清除过期的段查询映射。
     * @param reference 粗网格优化前的参考几何，空表示不提升网格。
     * @return 细网格状态有限且通过认证时为真，失败应放弃该网格。
     */
    bool liftGrid(const Geometry& reference) {
        model = bisectModel(model, reference);
        cover = bisectCover(cover);
        if (!model.x.allFinite() || !certified(model.geometry())) {
            return false;
        }
        // 二分会把原段内截面提升为受物理半轴界约束的新节点。

        for (int node = 1; node < model.basis.count; node += 2) {
            if (!validSemiAxes(model.sectionAxes(model.x, node), context.options)) {
                return false;
            }
        }
        cache.spans.clear();
        layout = makeLayout();
        return true;
    }

    /**
     * @brief 在膨胀迭代间按当前几何更新支撑。
     * @return 无返回值；净空不足时沿用旧覆盖，其余失败向上传递。
     */
    void refreshInflation() {
        try {
            rebuildCover(model.geometry());
        } catch (const Failure& error) {
            // 新平面不可用时，旧覆盖仍约束着所有已接受的更新。

            if (error.status != Status::InsufficientClearance) {
                throw;
            }
        }
    }

    /**
     * @brief 交替优化节点和导数，仅末轮按需提升网格。
     * @param initial 初始化成功的首轮问题，移交所有权。
     * @param reference 粗网格优化前的参考几何，空表示不提升网格。
     * @return 末轮的完整约束；提升或内点检查失败返回空指针。
     */
    std::shared_ptr<const Problem::Constraints> inflate(std::unique_ptr<Problem> initial,
                                                        const Geometry& reference) {
        const bool coarse = reference.pieces() > 0;
        const int passes = settings.inflation_iterations + coarse;
        auto& metrics = context.result.optimizer;
        std::shared_ptr<const Problem::Constraints> constraints;
        for (int pass = 0; pass < passes; ++pass) {
            context.deadline.check();
            const bool last = pass + 1 == passes;
            const bool lift = coarse && last;
            if (pass) {
                refreshInflation();
            }

            // 仅最后一轮提升到细网格并按锚点折算端部体积。

            auto current = settings;
            if (!last) {
                current.cap_volume_weight = 1;
            }
            if (lift) {
                if (!liftGrid(reference)) {
                    return nullptr;
                }
                current.iterations = std::min(settings.fine_iterations, settings.iterations);
                current.corrector_iterations = std::min(2, settings.corrector_iterations);
            }

            // 仅初轮可复用已认证的支撑和能量，导数更新后重新装配。

            StageTimer timer(settings.profile);
            if (!initial) {
                ++metrics.energy_builds;
            }
            Problem problem(model, cover, context.length, context.options, current,
                            initial ? initial->energy : nullptr, initial.get(), true, &context.deadline);
            if (lift && !std::isfinite(problem.objective(model.x, .003 / model.basis.count))) {
                return nullptr;
            }
            constraints = problem.geometry;
            initial.reset();
            metrics.setup_ms += timer.elapsed();
            problem.optimize(model.x, metrics, context.deadline);
            updateJets(model, cover, context.result.jets, context.deadline, settings.profile,
                       settings.regularity(context.length));
        }
        return constraints;
    }

    /**
     * @brief 复用末轮支撑做联合优化、局部刷新和端部修正。
     * @param constraints 当前网格完整的分组支撑约束。
     * @return 无返回值；只接受可行更新，超时向上传递。
     */
    void refine(const Problem::Constraints& constraints) {
        auto& metrics = context.result.jets;
        JointFeedback feedback;
        if (settings.joint_jet_steps) {
            const bool ready = optimizeJointJets(model, context.length, context.options, settings, metrics,
                                                 context.deadline, constraints, nullptr,
                                                 settings.refresh_rounds ? &feedback : nullptr);
            if (ready && settings.refresh_rounds) {
                refineLocal(model, cover, context.length, context.index, context.bounds, context.options,
                            settings, cache, context.result.cover_metrics, layout, metrics, context.deadline,
                            feedback);
            }
        }
        if (!settings.refresh_rounds && settings.end_steps) {
            optimizeEnds(model, context.options, context.length, settings, constraints, metrics,
                         context.deadline);
        }
        if (intermediate && settings.smoothing_volume_tolerance > 0) {
            smoothCore(model, cover, context.length, settings, metrics, context.deadline);
        }
    }

    /**
     * @brief 在一个网格上执行初始化、膨胀、局部优化和导出。
     * @param coarse 是否从粗网格起步并在末轮二分。
     * @return 成功写入走廊时为真，可恢复的初始化失败返回假。
     */
    bool run(bool coarse) {
        auto initial = initialize();
        if (!initial) {
            return false;
        }
        const Geometry reference = coarse ? model.geometry() : Geometry{};
        auto constraints = inflate(std::move(initial), reference);
        if (!constraints) {
            return false;
        }
        refine(*constraints);
        return commit(coarse);
    }

    bool commit(bool coarse) {
        for (int node = 0; node < model.basis.count; ++node) {
            if (!validSemiAxes(model.sectionAxes(model.x, node), context.options)) {
                context.result.message = "final section axes";
                return false;
            }
        }
        auto geometry = model.geometry();
        if (!certified(geometry)) {
            context.result.message = "final full-disk certificate";
            return false;
        }
        auto& result = context.result;
        result.coarse_start_used = coarse;
        result.intermediate_radius_used = intermediate;
        result.corridor = std::move(geometry);
        result.cover = std::move(cover);
        result.status = Status::Success;
        result.message.clear();
        return true;
    }
};

/**
 * @brief 按最终细网格节点数检查容量并尝试生成。
 * @param context 共享输入、截止时间和结果引用。
 * @param refinement 细化级别，负一代表粗网格起步。
 * @return 可导出时为真；粗网格超限可回退，正常网格超限抛出异常。
 */
inline bool tryGrid(const GenerationContext& context, int refinement) {
    const auto& options = context.options;
    const bool coarse = refinement < 0;
    const double spacing = std::ldexp(options.control_spacing, -refinement);
    const double spans = std::ceil(context.length / spacing);
    const double nodes = (coarse ? 2 : 1) * spans + 1;
    if (nodes > options.max_controls || nodes > std::numeric_limits<int>::max() / stateSize) {
        if (coarse) {
            return false;
        }
        throw Failure{Status::Capacity, "H3 node capacity"};
    }

    // 按最终细网格节点计数；粗网格多出一个节点时仍可直接尝试细网格。

    context.result.refinements = std::max(0, refinement);
    context.deadline.check();
    StageTimer timer(context.configuration.profile);
    Model model = Model::fromSeed(context.seed, spacing, context.index, context.bounds, options,
                                  context.configuration.initial_radius_fraction);
    context.result.initialization_ms += timer.elapsed();
    GridRun grid(context, std::move(model));
    return grid.run(coarse);
}

/**
 * @brief 校验世界种子及配置，按预算逐级细化生成走廊。
 * @param input_seed 至少两点的有限世界折线（米）。
 * @param index 只读世界障碍索引，未预加机体净空。
 * @param bounds 有限且上下界有序的世界包围盒（米）。
 * @param o 已通过校验的几何及资源选项，长度以米计。
 * @param configuration 内部优化选项，非法组合返回输入错误。
 * @return 带诊断和统计的结果；仅成功时含有效几何及支撑。
 */
inline Result generate(const std::vector<Vec3>& input_seed, const ObstacleIndex& index,
                       const Bounds& bounds, const GeometryOptions& o,
                       const OptimizerSettings& configuration) {

    Result result;
    const auto start = Clock::now();
    // 在入口去除重复点并检验坐标，求解阶段不重复扫描。

    if (!bounds.lower.allFinite() || !bounds.upper.allFinite() ||
        !(bounds.upper.array() > bounds.lower.array()).all() || !o.isValid() || !configuration.isValid()) {
        result.status = Status::InvalidInput;
        result.message = "invalid H3 generator options/bounds";
        return result;
    }
    std::vector<Vec3> seed;
    for (const auto& p : input_seed) {
        if (!p.allFinite()) {
            result.status = Status::InvalidInput;
            return result;
        }
        if (seed.empty() || (p - seed.back()).norm() > 1e-10) {
            seed.push_back(p);
        }
    }
    double length = 0;
    for (size_t i = 1; i < seed.size(); ++i) {
        length += (seed[i] - seed[i - 1]).norm();
    }
    if (seed.size() < 2 || !std::isfinite(length) || length <= 0) {
        result.status = Status::InvalidInput;
        return result;
    }
    const int refinements = o.max_refinements;
    Deadline deadline(o.budget_ms, start);
    try {

        // 先排除种子本身已碰撞的情形，再逐级增加节点。

        const double pad = o.robot_radius + o.safety_margin;
        for (size_t i = 1; i < seed.size(); ++i) {
            deadline.check();
            if (!index.segmentFree(seed[i - 1], seed[i], pad)) {
                throw Failure{Status::SeedCollision, "seed intersects an inflated obstacle"};
            }
        }
        const bool coarse_start = configuration.coarse_start && configuration.inflation_iterations >= 2 &&
                                  length > 2 * o.control_spacing;
        const GenerationContext context{seed, index, bounds, o, configuration, length, deadline, result};
        for (int refinement = coarse_start ? -1 : 0; refinement <= refinements; ++refinement) {
            if (tryGrid(context, refinement)) {
                break;
            }
        }
    } catch (const DeadlineExceeded&) {
        result.status = Status::Timeout;
        result.message = "H3 generation deadline";
    } catch (const Failure& error) {
        result.status = error.status;
        result.message = error.message;
    } catch (const std::exception& error) {
        result.status = Status::NumericalFailure;
        result.message = error.what();
    }
    result.total_ms = cubic::elapsedMs(start);
    return result;
}
} // namespace SweepCorridor::internal::h3
