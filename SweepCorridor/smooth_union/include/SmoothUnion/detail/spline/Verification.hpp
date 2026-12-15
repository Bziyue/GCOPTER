#pragma once

#include "Options.hpp"
#include <functional>
#include <optional>

namespace SmoothUnion::detail::spline {

/** @brief 一次完整认证与按源段合并的失败标记。 */
struct Assessment {
    SplineHullCertResult proof{};
    std::vector<bool> failed{};
    std::size_t failures = 0;
    std::size_t certified = 0;

    /** @brief 检查失败掩码与原段索引的一致性。 @return 通过时无失败，未通过时标记数与计数相符。 */
    bool isValid() const {
        if (proof) {
            return failed.empty() && failures == 0 && certified == proof.pieces.size();
        }
        return proof.status == Status::VerificationFailed && failures > 0 && certified <= proof.pieces.size() &&
               failures == static_cast<std::size_t>(std::count(failed.begin(), failed.end(), true));
    }
};

/**
 * @brief 对新解独立执行连续双认证，每个原段至多请求一次轨迹细化。
 * @param[in] context 本次构造的世界场、有效余量（米）及共享预算。
 * @param[in] spline 已复核残差的样条，时间原点为零秒。
 * @return 自有证书和失败段标记，认证资源耗尽、数值失效或超时中断。
 */
inline Assessment assess(const Context& context, const auto& spline) {
    auto options = context.options.hull;
    options.safety_margin = context.margin_m;
    options.budget_ms = std::min(options.budget_ms, context.options.budget_ms - elapsedMs(context.start));
    context.deadline.check();
    Assessment result;
    result.proof = certifySplineHull(context.corridor, spline.polynomial(), options);
    if (!result.proof && result.proof.status != Status::VerificationFailed) {
        throw SplineDiagnostic{result.proof.status, std::move(result.proof.message)};
    }

    // 子认证若已失败，优先保留其原始诊断，正常返回才继续外层预算检查。

    context.deadline.check();
    if (result.proof) {
        result.certified = result.proof.pieces.size();
        return result;
    }

    // 仅未通过时分配标记；同段的多个失败叶共享一个原段编号。

    result.failed.resize(spline.numSegments());
    for (const auto& leaf : result.proof.pieces) {
        context.deadline.obstacle();
        if (leaf.field_certified && leaf.witness_cell >= 0) {
            ++result.certified;
        } else if (!result.failed[leaf.source_segment]) {
            result.failed[leaf.source_segment] = true;
            ++result.failures;
        }
    }
    return result;
}

/**
 * @brief 把局部时间的速度幂基转到归一化 Bernstein 基，用控制向量凸包估计段内速率上界。
 * @tparam Order 样条次数。
 * @param[in] piece 借用的单段多项式。
 * @return 最大速度控制向量的模（米每秒），上界仅用于加密诊断，不授予证书。
 */
template <int Order, class Piece>
double speedBound(const Piece& piece) {
    const auto coefficients = piece.coefficients();
    double bound = 0;
    for (int i = 0; i < Order; ++i) {
        Vec3 control = coefficients.row(1).transpose();
        double factor = 1;
        for (int k = 1; k <= i; ++k) {
            // 第 k 项倍率为 T^k C(i,k) / C(Order-1,k)。
            factor *= piece.duration() * (i - k + 1) / (Order - k);
            control += ((k + 1) * factor) * coefficients.row(k + 1).transpose();
        }
        bound = std::max(bound, control.norm());
    }
    return bound;
}

/**
 * @brief 只为未获证的原段加密诊断。两端场值均值加可达弧长的一半界定区间峰值。
 * @tparam Order 样条次数。
 * @param[in] piece 未通过认证的原段。
 * @param[in] peak 已观测的全局峰值，由采样回调更新。
 * @param[in] measure 带时限和采样容量检查的回调。
 * @return 无返回值，回调更新峰值（米），超时或采样超限中断。
 */
template <int Order>
void diagnosePeak(const auto& piece, const double& peak, const auto& measure) {
    const double speed = speedBound<Order>(piece);
    const auto inspect = [&](auto&& self, double begin_s, double end_s, double first_m,
                             double last_m, int depth) -> void {
        if (depth == 0 || std::midpoint(first_m, last_m) + 0.5 * speed * (end_s - begin_s) <= peak) {
            return;
        }
        const double mid = std::midpoint(begin_s, end_s);
        const double value = measure(piece, mid).value;
        self(self, begin_s, mid, first_m, value, depth - 1);
        self(self, mid, end_s, value, last_m, depth - 1);
    };
    // 由完整段的两个物理端点启动，仅递归仍可能超过当前峰值的区间。

    const double end = piece.duration();
    const double first = measure(piece, 0).value;
    const double last = measure(piece, end).value;
    constexpr int diagnostic_depth = 10;
    inspect(inspect, 0, end, first, last, diagnostic_depth);
}

/** @brief 最终样条的独占诊断状态，端点缓存只在世界位置逐位相同时复用。 */
struct Samples {
    const Context& context;
    double peak_m = -infinity;
    std::size_t checks = 0;
    int hint = -1;
    Vec3 endpoint = Vec3::Zero();
    FieldJet endpoint_jet{};
    bool has_endpoint = false;

    /** @brief 复核实测诊断。 @return 已记录有限峰值（米）且未超出采样容量时为真。 */
    bool isValid() const {
        return checks > 0 && checks <= max_checks && std::isfinite(peak_m);
    }

    /**
     * @brief 用实际秒幂基求值并记录全局实测峰值。
     * @param[in] piece 借用的世界系样条段。
     * @param[in] time_s 段内物理时间（秒）。
     * @return 场值（米）与梯度，超时、非有限值或超容量中断。
     */
    FieldJet operator()(const auto& piece, double time_s) {
        constexpr std::size_t polling_interval = 8;
        if (checks % polling_interval == 0) {
            context.deadline.check();
        }
        if (++checks > max_checks) {
            throw Failure{Status::Capacity, "adaptive verification capacity exceeded"};
        }
        const Vec3 point = piece.evaluateLocal(time_s);
        if (has_endpoint && time_s == 0 && point == endpoint) {
            return endpoint_jet;
        }

        // 实测峰值包含证书中已经发现的违反。

        const auto jet = HullAccess::query(context.corridor, point, hint, context.deadline);
        if (!std::isfinite(jet.value)) {
            throw Failure{Status::NumericalFailure, "non-finite spline sample"};
        }
        // 只缓存真实段尾，驻点搜索的区间内点不得冒充相邻段的接缝。

        if (time_s == piece.duration()) {
            endpoint = point;
            endpoint_jet = jet;
            has_endpoint = true;
        }
        peak_m = std::max(peak_m, jet.value);
        return jet;
    }
};

/** @brief 割线预测峰值最大的驻点区间，时间相对于该段起点。 */
struct PeakInterval {
    int segment = 0;
    double begin_s = 0;
    double end_s = 0;
    double peak_m = 0;

    /** @brief 检查驻点局部时间区间。 @return 区间正长、段号非负且秒数与峰值有限时为真。 */
    bool isValid() const {
        return segment >= 0 && begin_s >= 0 && begin_s < end_s && std::isfinite(end_s) && std::isfinite(peak_m);
    }
};

/**
 * @brief 只为诊断保存预测峰值最高的换向区间，不授予连续安全证书。
 * @param[in] interval 已实测割线预测点的区间，时间为段内秒数，场值为米。
 * @param[in,out] best 本次诊断独占的最佳区间，首次命中前为空。
 * @return 无返回值，区间退化时中断。
 */
inline void recordPeak(const PeakInterval& interval, std::optional<PeakInterval>& best) {
    if (!interval.isValid()) {
        throw Failure{Status::NumericalFailure, "invalid peak interval"};
    }
    if (!best || interval.peak_m > best->peak_m) {
        best = interval;
    }
}

/**
 * @brief 统计等时样本并筛选正负斜率换向区间。
 * @param[in] piece 世界系多项式段。
 * @param[in,out] samples 实测峰值和预算。
 * @param[in,out] depths 按时间顺序追加场深度（米），公共节点仅记一次。
 * @param[in,out] best 当前最有可能达到全局峰值的驻点区间。
 * @return 无返回值，异常斜率或采样失败中断。
 */
inline void scanPiece(const auto& piece, Samples& samples, std::vector<double>& depths,
                      std::optional<PeakInterval>& best) {
    const int count = samples.context.options.check_samples_per_segment;
    double last_s = 0;
    double previous = 0;
    for (int index = 0; index <= count; ++index) {
        const double time_s = piece.duration() * (static_cast<double>(index) / count);
        const auto jet = samples(piece, time_s);
        if (index != 0 || piece.index() == 0) {
            depths.push_back(-jet.value);
        }
        const double slope = jet.gradient.dot(piece.evaluateLocal(time_s, 1));
        if (!std::isfinite(slope)) {
            throw Failure{Status::NumericalFailure, "non-finite spline slope"};
        }

        // 割线预测只用于排序，不授予安全证书。

        if (previous > 0 && slope < 0) {
            const double fraction = previous / (previous - slope);
            const double peak_m = samples(piece, std::lerp(last_s, time_s, fraction)).value;
            recordPeak({piece.index(), last_s, time_s, peak_m}, best);
        }
        previous = slope;
        last_s = time_s;
    }
}

/**
 * @brief 用速度凸包加密未获证段，再二分最可能的驻点。
 * @tparam Order 样条次数。
 * @param[in] poly 借用的世界系分段多项式。
 * @param[in] assessment 当前解的双认证。
 * @param[in,out] samples 共享的采样预算与峰值（米）。
 * @param[in] best 等时扫描选中的局部时间区间（秒）。
 * @return 无返回值，采样失败时中断。
 */
template <int Order>
void refinePeaks(const auto& poly, const Assessment& assessment, Samples& samples,
                 std::optional<PeakInterval> best) {
    if (!assessment.proof) {
        for (const auto piece : poly) {
            if (!assessment.failed[piece.index()]) {
                continue;
            }
            diagnosePeak<Order>(piece, samples.peak_m, std::ref(samples));
        }
    }
    if (!best) {
        return;
    }

    // 用链式导数的符号缩小时间区间。

    constexpr int stationary_iterations = 12;
    const auto piece = poly[best->segment];
    for (int iteration = 0; iteration < stationary_iterations; ++iteration) {
        const double mid_s = std::midpoint(best->begin_s, best->end_s);
        if (samples(piece, mid_s).gradient.dot(piece.evaluateLocal(mid_s, 1)) > 0) {
            best->begin_s = mid_s;
        } else {
            best->end_s = mid_s;
        }
    }
}

/**
 * @brief 汇总最终样条的连续证书与独立采样诊断。
 * @tparam Order 三维样条次数（3、5 或 7）。
 * @param[in] context 只读几何、余量（米）和共享时限。
 * @param[in] assessment 与最终样条一一对应的认证结果。
 * @param[in,out] result 独占样条与输出统计。
 * @return 无返回值，失败中断发布，采样只能否决可行性。
 */
template <int Order>
void diagnose(const Context& context, const Assessment& assessment, SplineInitResult<Order>& result) {
    if (!assessment.isValid()) {
        throw Failure{Status::NumericalFailure, "inconsistent hull assessment"};
    }

    // 先保留证书的实测峰值，再独立检查秒幂基。

    const auto& cert = assessment.proof;
    const auto& poly = result.spline.polynomial();
    Samples samples{context, cert.max_sampled_phi};
    std::optional<PeakInterval> best;
    std::vector<double> depths;
    depths.reserve(result.durations.size() * context.options.check_samples_per_segment + 1);
    for (const auto piece : poly) {
        scanPiece(piece, samples, depths, best);
    }
    refinePeaks<Order>(poly, assessment, samples, best);
    if (!samples.isValid()) {
        throw Failure{Status::NumericalFailure, "invalid spline diagnostics"};
    }

    // 中位数仅取等时样本，防止自适应加密偏向浅点。

    context.deadline.check();
    const auto mid = depths.begin() + depths.size() / 2;
    std::nth_element(depths.begin(), mid, depths.end());
    result.median_clearance = *mid;
    if (depths.size() % 2 == 0) {
        result.median_clearance = std::midpoint(*std::max_element(depths.begin(), mid), *mid);
    }
    result.max_phi = samples.peak_m;
    result.min_clearance = -samples.peak_m;
    result.polytope_certified = cert.polytope_certified;
    result.field_certified = cert.field_certified && samples.peak_m <= -context.margin_m;
    result.max_phi_bound = cert.max_phi_bound;
    result.max_subdivision_depth = cert.max_subdivision_depth;
    result.certified_pieces = assessment.certified;
    result.feasible = result.polytope_certified && result.field_certified;
    context.deadline.check();
}

} // namespace SmoothUnion::detail::spline
