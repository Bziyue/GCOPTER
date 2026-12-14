// SPDX-License-Identifier: MIT
#pragma once
#include <cstddef>
#include <string>
#include <vector>
#include <cstdint>
namespace SweepCorridor::internal::cubic {

/** H3 求解阶段的工作量、耗时和终止原因。 */
struct OptimizerMetrics {
    double setup_ms = 0, assembly_ms = 0, solve_ms = 0, line_search_ms = 0, certificate_ms = 0;
    double initial_problem_ms = 0, initial_pruning_ms = 0;
    int construction_reuses = 0;
    int basis_cache_hits = 0, basis_cache_misses = 0, group_lookup_reuses = 0;
    int steps = 0, backtracks = 0, damping_retries = 0, regularity_backtracks = 0;
    int active_constraints = 0;
    double final_decrement = 0;
    int controls = 0, variables = 0, constraints = 0, hessian_nonzero = 0;
    int merged_supports = 0, support_groups = 0, pruned_supports = 0;
    double pruning_ms = 0;
    int bound_line_evaluations = 0, bound_line_accepts = 0, exact_line_evaluations = 0;
    int axis_supports = 0;
    std::uint64_t gradient_support_rows = 0, hessian_support_rows = 0, boundary_support_rows = 0, line_support_rows = 0;
    struct Pass {
        int geometric, retained, boundary, progress, steps;
        double pruning_ms;
    };
    std::vector<Pass> passes;
    int full_step_accepts = 0, feasible_scans = 0;
    int energy_builds = 0;
    double minimum_step = 1, step_sum = 0;
    std::string termination = "not_started";
};

/** 障碍覆盖构建及复用统计。 */
struct CoverMetrics {
    double query_ms = 0, separation_ms = 0, total_ms = 0;
    double topology_ms = 0;
    int topology_builds = 0, reused_cover_spans = 0;
    int shared_obstacle_spans = 0;
    std::size_t priority_evaluations = 0;
    struct Primitives {
        std::size_t certificate_leaves = 0, obstacle_pairs = 0;
    } primitives;
};
}
