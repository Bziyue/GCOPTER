#pragma once

#include "Inflation.hpp"
#include <SplineTrajectory/SplineConvexHull.hpp>
#include <new>
#include <numeric>
#include <span>
#include <stdexcept>

namespace SmoothUnion {

/** @brief 连续时间认证参数。深度按原段计，叶数与时限覆盖整条曲线。 */
struct SplineHullCertOptions {
    SplineTrajectory::ConvexHullBasis basis = SplineTrajectory::ConvexHullBasis::Bezier;
    double safety_margin = 0; ///< 要求的场深度（米）。
    int max_subdivision_depth = 12;
    std::size_t max_leaves = 16384;
    double budget_ms = 50;

    /** @brief 检查基函数和资源限制。 @return 合法时为真。 */
    bool isValid() const {
        using Basis = SplineTrajectory::ConvexHullBasis;
        return (basis == Basis::Bezier || basis == Basis::MINVO) && std::isfinite(safety_margin) &&
               safety_margin >= 0 && max_subdivision_depth >= 0 && max_subdivision_depth <= 40 &&
               max_leaves > 0 && std::isfinite(budget_ms) && budget_ms > 0;
    }
};

/** @brief 原多项式一段内的闭区间证书，端点以段内归一化时间表示。 */
struct CertifiedHullPiece {
    int source_segment = 0;
    int depth = 0;
    double begin = 0;
    double end = 1;
    int witness_cell = -1; ///< 覆盖整个控制凸包的硬凸体，未找到时为 -1。
    double max_phi_bound = detail::infinity;
    bool field_certified = false;
    bool used_ball = false;
};

/** @brief 连续时间认证结果。只有成功时所有叶子才共同构成完整证书。 */
struct SplineHullCertResult {
    Status status = Status::InvalidInput;
    std::string message;
    bool polytope_certified = false;
    bool field_certified = false;
    bool observed_violation = false; ///< 至少一个实测点违反场深度要求。
    double max_phi_bound = detail::infinity;
    double max_sampled_phi = -detail::infinity;
    int max_subdivision_depth = 0;
    double elapsed_ms = 0;
    std::vector<CertifiedHullPiece> pieces;

    /** @brief 读取双重认证结果。 @return 每个原段均连续通过时为真。 */
    explicit operator bool() const {
        return status == Status::Success;
    }
};

namespace detail {

/**
 * @brief 错误路径不能依赖再次分配成功。内存耗尽时优先保留状态码。
 * @param result 待写入的公开结果。
 * @param status 失败状态。
 * @param message 静态诊断。
 */
inline void splineFailure(auto& result, Status status, const char* message) noexcept {
    result.status = status;
    try {
        result.message = message;
    } catch (...) {
        result.message.clear();
    }
}

/**
 * @brief 统一样条各入口的资源失败和数值失败映射，保留已写入的诊断。
 * @param result 公开结果。
 * @param timeout 超时诊断。
 * @param run 本次求解或认证。
 */
inline void runSpline(auto& result, const char* timeout, const auto& run) {
    try {
        run();
    } catch (const DeadlineExceeded&) {
        splineFailure(result, Status::Timeout, timeout);
    } catch (const Failure& failure) {
        splineFailure(result, failure.status, failure.message);
    } catch (const std::bad_alloc&) {
        splineFailure(result, Status::Capacity, "out of memory");
    } catch (const std::length_error&) {
        splineFailure(result, Status::Capacity, "size limit");
    }
}

/** @brief 凸包认证借用只读树与四面包，不对外暴露内部表。 */
struct HullAccess {
    /** @brief 小走廊由调用循环轮询，大走廊另在树、面和活动集内部轮询。 @return 全局场微分。 */
    static FieldJet query(const Corridor& corridor, const Vec3& x, int& hint, Deadline& deadline) {
        if (corridor.poll_queries_) {
            return corridor.queryImpl(x, hint, &deadline);
        }
        return corridor.query(x, hint);
    }

    /** @brief 查找同一硬凸体并优先选能证明场界者。 */
    static void cover(const Corridor& corridor, const Bounds& box, int hint, Deadline& deadline, const auto& visit) {
        corridor.visitCovering(box, hint, visit, deadline);
    }

    /** @brief 在高坐标下与场查询共用保守投影。 @return 最大面残差。 */
    static double peak(const Corridor& corridor, std::size_t i, std::span<const Vec3> points,
                       double box, double magnitude, Deadline& deadline) {
        return corridor.planePeak(i, points, box, magnitude, deadline);
    }
};

namespace hull {

using Basis = SplineTrajectory::ConvexHullBasis;
using Workspace = SplineTrajectory::ConvexHullWorkspace<3>;
inline constexpr double eps = std::numeric_limits<double>::epsilon();
using Controls = std::span<Vec3>;

/**
 * @brief 用 Bernstein 系数下界包住一列权重的连续最小值，只细分可能含负值的区间。
 * @param c 局部 Bernstein 系数。
 * @param n 系数数目（至多八项）。
 * @param depth 剩余二分层数。
 * @return 系数凸包给出的下界，舍入余量由调用者统一计入。
 */
inline double weightLower(std::array<double, 8> c, int n, int depth) {
    const double lower = *std::min_element(c.begin(), c.begin() + n);
    if (lower >= -1e-11 || depth == 0) {
        return lower;
    }
    std::array<double, 8> right{};
    for (int i = n - 1; i >= 0; --i) {
        right[i] = c[n - 1];
        for (int j = n - 1; j >= n - i; --j) {
            c[j] = std::midpoint(c[j - 1], c[j]);
        }
    }
    return std::min(weightLower(c, n, depth - 1), weightLower(right, n, depth - 1));
}

/** @brief 在数值 MINVO 凸包外加误差球。K 为实际使用的转换，W 为近似逆，显式计入 I−WK。 */
struct MinvoMap {
    Eigen::MatrixXd matrix;
    double inflation = 0; ///< 乘局部 Bézier 控制点最大坐标得到欧氏误差半径。
    double negative = 0;
    double unity = 0;

    /** @brief 从上游核一次构造并检验转换，无须假定浮点权重严格非负。 @param degree 多项式次数。 */
    explicit MinvoMap(int degree) {
        const int n = degree + 1;
        const auto bezier = Workspace::powerToControlMatrix(Basis::Bezier, degree);
        matrix = Workspace::powerToControlMatrix(Basis::MINVO, degree) * bezier.inverse();
        const Eigen::MatrixXd w = matrix.inverse();
        const double a = matrix.cwiseAbs().rowwise().sum().maxCoeff();
        const double b = w.cwiseAbs().rowwise().sum().maxCoeff();
        const Eigen::MatrixXd error = Eigen::MatrixXd::Identity(n, n) - w * matrix;
        const double inverse_error = error.cwiseAbs().rowwise().sum().maxCoeff() + 128 * eps * (1 + a * b);
        unity = (w.rowwise().sum().array() - 1).abs().maxCoeff() + 64 * eps * (1 + b);
        for (int j = 0; j < n; ++j) {
            std::array<double, 8> col{};
            for (int i = 0; i < n; ++i) {
                col[i] = w(i, j);
            }
            negative = std::max(negative, -weightLower(col, n, 18));
        }
        negative += 512 * eps * (1 + b);
        // βW 的负项截零再归一化，权重 L1 改变量 ≤ unity + 2n·negative。
        inflation = 2 * (inverse_error + a * (unity + 2 * n * negative + 64 * eps));
        if (!matrix.allFinite() || !w.allFinite() || !(unity < 1) || !(inflation < 1)) {
            throw Failure{Status::NumericalFailure, "unresolved MINVO transform"};
        }
    }
};

/** @brief 共享一次检验后的只读小矩阵。 @param degree 次数。 @return 对应转换。 */
inline const MinvoMap& minvoMap(int degree) {
    static const std::array<MinvoMap, 8> maps{MinvoMap(0), MinvoMap(1), MinvoMap(2), MinvoMap(3),
                                             MinvoMap(4), MinvoMap(5), MinvoMap(6), MinvoMap(7)};
    return maps.at(degree);
}

/**
 * @brief de Casteljau 原地二分，左半留在原缓冲，右半在递归期间独占一层。
 * @param left 父段 Bézier 控制点。
 * @param right 右半段输出。
 * @param deadline 认证时限。
 */
inline void bisect(Controls left, Controls right, Deadline& deadline) {
    for (std::size_t i = left.size(); i-- > 0;) {
        right[i] = left.back();
        for (std::size_t j = left.size() - 1; j >= left.size() - i; --j) {
            deadline.obstacle();
            left[j] = 0.5 * (left[j - 1] + left[j]);
        }
    }
}

/** @brief 单纯形平滑上包络的保守区间。 */
struct Range {
    double lower;
    double upper;
};

/**
 * @brief 用任一对偶参数的目标值和一阶支撑线夹住 U。迭代只影响区间松紧。
 * @param terms 单层距离，调用后改为归一化间隙。
 * @param width 带宽。
 * @param deadline 认证时限。
 * @return 含舍入保护的场值区间。
 */
inline Range envelopeRange(std::vector<double>& terms, double width, Deadline& deadline) {
    const double peak = *std::max_element(terms.begin(), terms.end(), [&](double a, double b) {
        deadline.obstacle();
        return a < b;
    });
    const double pad = 64 * eps * (terms.size() + 1) * (1 + std::abs(peak) + width);
    std::size_t count = 0;
    for (double d : terms) {
        deadline.obstacle();
        if (!std::isfinite(d)) {
            throw Failure{Status::NumericalFailure, "non-finite hull projection"};
        }
        if (peak - d < width) {
            terms[count++] = (peak - d) / width;
        }
    }
    if (count == 1) {
        return {peak - pad, peak + pad};
    }
    double u = 1;
    double square = 0;
    double cube = 0;
    for (int pass = 0; pass < 16; ++pass) {
        double sum = 0;
        square = 0;
        cube = 0;
        for (std::size_t i = 0; i < count; ++i) {
            deadline.obstacle();
            const double z = std::max(0.0, u - terms[i]);
            sum += z;
            square += z * z;
            cube += z * z * z;
        }
        if (std::abs(square - 1) < 1e-13 || pass == 15) {
            break;
        }
        u = std::clamp(u - (square - 1) / (2 * sum), 0.0, 1.0);
    }
    if (!(square <= 2)) {
        return {peak - pad, peak + width + pad};
    }
    const double dual = peak + width * (2.0 / 3 - u + cube / 3);
    return {std::max(peak, dual - width * std::abs(square - 1)) - pad, dual + pad};
}

/**
 * @brief 仅在粗上界不足时复核两层凸包络。长双精度投影的单向偏置也计入下界误差。
 * @param cell 单个认证凸体。
 * @param x 世界点。
 * @param scratch 可复用的面值缓冲。
 * @param deadline 认证时限。
 * @return 单元场 f 的上下界。
 */
inline Range cellRange(const Cell& cell, const Vec3& x, std::vector<double>& scratch, Deadline& deadline) {
    scratch.clear();
    for (int i = 0; i < 3; ++i) {
        scratch.push_back(cell.lower[i] - x[i]);
        scratch.push_back(x[i] - cell.upper[i]);
    }
    const auto box = envelopeRange(scratch, cell.cap_width, deadline);
    scratch.clear();
    scratch.push_back(box.upper);
    for (std::size_t i = box_faces; i < cell.faceCount(); ++i) {
        deadline.obstacle();
        scratch.push_back(safeSignedDistance(cell.face(i), x));
    }
    const auto range = envelopeRange(scratch, cell.face_width, deadline);
    const double pad = 64 * eps * (1 + x.cwiseAbs().maxCoeff());
    return {range.lower - (box.upper - box.lower) - pad, range.upper + pad};
}

/**
 * @brief 上扩两项和，同时覆盖操作数各自的短乘除链和最终加法的舍入。
 * @param a 第一项。
 * @param b 第二项。
 * @return 向正无穷保守扩张的上界；绝对底量也覆盖次正规数。
 */
inline double paddedSum(double a, double b) {
    return (a + b) + 8 * eps * (1 + std::abs(a) + std::abs(b));
}

/** @brief 局部认证工作区，所有可写状态仅在一次调用内生存。 */
struct Proof {
    const Corridor& corridor;
    const SplineHullCertOptions& options;
    Deadline& deadline;
    int hint = -1;
    std::vector<double> scratch;
    std::vector<double> low;
    std::vector<double> high;

    /** @brief 跨缝时用 D 的单调性重算全局场上界，负系数项必须使用下界。 @param x 球心。 @return Φ 上界。 */
    double globalUpper(const Vec3& x) {
        const double r = corridor.blendWidth();
        low.clear();
        high.clear();
        for (const auto& cell : corridor.cells()) {
            deadline.obstacle();
            const auto f = cellRange(cell, x, scratch, deadline);
            low.push_back(-f.upper);
            high.push_back(-f.lower);
        }
        if (corridor.cellCount() == 1) {
            return -low.front() + 2 * r / 3 + field_inset;
        }
        const double wide = support_ratio * r;
        const double a = 2 * r / 3 - envelopeRange(low, r, deadline).lower;
        const double b = 2 * wide / 3 - envelopeRange(high, wide, deadline).upper;
        return (a + correction * (a - b) + field_inset) / (1 + 2 * correction);
    }

    /**
     * @brief 先证同一凸体的所有硬面，再用凸恢复场；跨缝时另试全局场球界。
     * @param points 世界控制点。
     * @param error 控制点转换、细分和投影的总余量。
     * @param leaf 输出见证及连续上界。
     */
    void inspect(Controls points, double error, CertifiedHullPiece& leaf) {
        Bounds box{points.front(), points.front()};
        for (const auto& p : points) {
            deadline.obstacle();
            if (!p.allFinite()) {
                throw Failure{Status::NumericalFailure, "non-finite hull control"};
            }
            box.lower = box.lower.cwiseMin(p);
            box.upper = box.upper.cwiseMax(p);
        }
        const double target = -options.safety_margin;
        const double scale = corridor.cellCount() == 1 ? 1 : 1 / (1 + 2 * correction);
        const double offset = paddedSum(2 * corridor.blendWidth() / 3, field_inset);
        const auto upper = [&](double f) {
            return paddedSum(scale * paddedSum(f, offset), error);
        };
        const double magnitude = box.lower.cwiseAbs().cwiseMax(box.upper.cwiseAbs()).maxCoeff();
        const auto visit = [&](std::size_t i) {
            const auto& cell = corridor.cells()[i];
            // 最大值和固定非负损失可交换，通常只需对整组控制点做一次上扩。
            const double sides = (cell.lower - box.lower).cwiseMax(box.upper - cell.upper).maxCoeff();
            const double hard = HullAccess::peak(corridor, i, points, sides, magnitude, deadline);
            if (!(hard < -error)) {
                return false;
            }
            const double cap_loss = cap_loss_ratio * cell.cap_width;
            // m 项单纯形上 Σp^(3/2) ≥ 1/√m。纯框单元没有第二层损失。
            const double terms = static_cast<double>(cell.faceCount() - box_faces + 1);
            const double face_loss = (2 * cell.face_width / 3) * (1 - 1 / std::sqrt(terms));
            const double cap = paddedSum(sides, cap_loss);
            double bound = upper(paddedSum(std::max(hard, cap), face_loss));
            if (bound > target && upper(hard) <= target) {
                bound = -infinity;
                for (const auto& p : points) {
                    deadline.obstacle();
                    const double side = cell.lowerBound(p);
                    const double peak = HullAccess::peak(corridor, i, {&p, 1}, side, magnitude, deadline);
                    const double f = paddedSum(std::max(peak, paddedSum(side, cap_loss)), face_loss);
                    double value = upper(f);
                    if (value > target) {
                        value = upper(cellRange(cell, p, scratch, deadline).upper);
                    }
                    if (!std::isfinite(value)) {
                        throw Failure{Status::NumericalFailure, "unbounded cell field"};
                    }
                    bound = std::max(bound, value);
                }
            }
            if (bound < leaf.max_phi_bound) {
                leaf.max_phi_bound = bound;
                leaf.witness_cell = static_cast<int>(i);
            }
            return bound <= target;
        };
        HullAccess::cover(corridor, box, hint, deadline, visit);
        if (leaf.witness_cell < 0) {
            return;
        }
        hint = leaf.witness_cell;
        if (leaf.max_phi_bound > target) {
            const Vec3 center = box.lower + 0.5 * (box.upper - box.lower);
            double radius = 0;
            for (const auto& p : points) {
                deadline.obstacle();
                radius = std::max(radius, (p - center).norm());
            }
            // 快速查询只用于排除无望的球，最终判据采用独立的单调区间界。
            int witness = hint;
            if (HullAccess::query(corridor, center, witness, deadline).value + radius + error <= target) {
                const double bound = paddedSum(globalUpper(center), paddedSum(radius, error));
                if (bound < leaf.max_phi_bound) {
                    leaf.max_phi_bound = bound;
                    leaf.used_ball = true;
                }
            }
        }
        leaf.field_certified = std::isfinite(leaf.max_phi_bound) && leaf.max_phi_bound <= target;
    }
};

/**
 * @brief 深度优先认证各原段，内存只随深度线性增长。分段只借用原多项式的系数。
 * @param corridor 非空走廊。
 * @param poly 有效的三维分段幂基多项式。
 * @param options 连续证书选项。
 * @param deadline 本次认证时限。
 * @param[out] result 逐步记录叶证书及实测反例，资源失败时调用方撤销证书。
 */
template <int MaxCoefficients>
void prove(const Corridor& corridor, const SplineTrajectory::PPolyND<3, MaxCoefficients>& poly,
           const SplineHullCertOptions& options, Deadline& deadline, SplineHullCertResult& result) {
    if (corridor.empty() || !poly.isValid() || !options.isValid() ||
        (options.basis == Basis::MINVO && poly.degree() > 7)) {
        throw Failure{Status::InvalidInput, "invalid corridor, polynomial or hull options"};
    }
    deadline.check();
    std::size_t leaves = poly.numSegments();
    const auto layers = static_cast<std::size_t>(options.max_subdivision_depth + 3);
    const auto capacity = Workspace::kDefaultMemoryBudgetBytes / sizeof(Vec3) / layers;
    if (leaves > options.max_leaves || static_cast<std::size_t>(poly.degree()) >= capacity) {
        throw Failure{Status::Capacity, "hull kernel or leaf capacity exceeded"};
    }
    const int n = poly.degree() + 1;
    Eigen::MatrixXd transform;
    if (n <= 64) {
        transform = Workspace::powerToControlMatrix(Basis::Bezier, n - 1);
    }
    const auto* map = options.basis == Basis::MINVO ? &minvoMap(n - 1) : nullptr;
    Proof proof{corridor, options, deadline, -1, {}, {}, {}};
    result.pieces.reserve(leaves);
    std::vector<Vec3> storage(layers * n);
    Controls world(storage.data(), n);
    Controls root(storage.data() + n, n);
    for (const auto piece : poly) {
        deadline.check();
        if (!std::isfinite(piece.duration())) {
            throw Failure{Status::NumericalFailure, "non-finite segment duration"};
        }
        const auto coefficients = piece.coefficients();
        // 先界定原始秒幂基每步 Horner 中间值。归一化后的高次项可能掩盖原始溢出。
        // 留一倍余量覆盖逐项舍入，且每一步单独检查，不能只检查最终位置。
        Vec3 absolute = Vec3::Zero();
        for (int j = n; j-- > 0;) {
            deadline.obstacle();
            absolute = coefficients.row(j).transpose().cwiseAbs() + piece.duration() * absolute;
            if (!(absolute.array() <= std::numeric_limits<double>::max() / 2).all()) {
                throw Failure{Status::NumericalFailure, "unsafe Horner intermediate"};
            }
        }
        const Vec3 origin = coefficients.row(0).transpose();
        // 在相对起点的局部坐标转换，避免 MINVO 第一列的舍入误差随世界平移放大。
        double power = 1;
        double magnitude = 1;
        for (int j = 1; j < n; ++j) {
            deadline.obstacle();
            power *= piece.duration();
            if (!std::isnormal(power)) {
                throw Failure{Status::NumericalFailure, "unrepresentable hull time power"};
            }
            world[j] = power * coefficients.row(j).transpose();
            magnitude += world[j].cwiseAbs().maxCoeff();
        }
        if (!std::isfinite(magnitude) || magnitude > std::numeric_limits<double>::max() / 1024) {
            throw Failure{Status::NumericalFailure, "unrepresentable normalized polynomial"};
        }
        for (int i = 0; i < n; ++i) {
            root[i].setZero();
            double weight = 1;
            for (int j = 1; j <= i; ++j) {
                deadline.obstacle();
                // 超高次幂基逐行递推 C(i,j)/C(n−1,j)，避免构造平方规模的矩阵与大二项式。
                if (n > 64) {
                    weight *= static_cast<double>(i - j + 1) / (n - j);
                } else {
                    weight = transform(i, j);
                }
                root[i] += weight * world[j];
            }
        }
        // 按绝对幂项和包住归一化、二项式比值、点积和各层中点舍入。另计世界平移与面投影。
        const double guard = 64 * eps * (origin.cwiseAbs().maxCoeff() +
                             (n * (1 + options.max_subdivision_depth) + 2) * magnitude);
        const auto measure = [&](double u) {
            deadline.check();
            const Vec3 x = piece.evaluateLocal(piece.duration() * u);
            int hint = proof.hint;
            const double phi = HullAccess::query(corridor, x, hint, deadline).value;
            if (!std::isfinite(phi)) {
                throw Failure{Status::NumericalFailure, "non-finite hull sample"};
            }
            result.max_sampled_phi = std::max(result.max_sampled_phi, phi);
            return phi > -options.safety_margin;
        };
        struct Coverage {
            bool hard;
            bool field;
        };
        const auto recurse = [&](auto&& self, Controls local, double a, double b, int depth) -> Coverage {
            deadline.check();
            result.max_subdivision_depth = std::max(result.max_subdivision_depth, depth);
            double error = guard;
            if (map) {
                double radius = 0;
                for (int i = 0; i < n; ++i) {
                    Vec3 sum = Vec3::Zero();
                    for (int j = 0; j < n; ++j) {
                        sum += map->matrix(i, j) * local[j];
                    }
                    radius = std::max(radius, local[i].cwiseAbs().maxCoeff());
                    world[i] = origin + sum;
                }
                error += map->inflation * radius;
            } else {
                for (int i = 0; i < n; ++i) {
                    deadline.obstacle();
                    world[i] = origin + local[i];
                }
            }
            if (!std::isfinite(error)) {
                throw Failure{Status::NumericalFailure, "unbounded hull error"};
            }
            CertifiedHullPiece leaf{piece.index(), depth, a, b};
            proof.inspect(world, error, leaf);
            if (leaf.field_certified) {
                result.pieces.push_back(leaf);
                return {true, true};
            }
            // 父区间进入二分前已经检查了两个子区间的公共端点。
            const double mid = std::midpoint(a, b);
            if ((depth == 0 && (measure(a) || measure(b))) || measure(mid)) {
                result.observed_violation = true;
            } else if (depth < options.max_subdivision_depth && n > 1) {
                if (leaves >= options.max_leaves) {
                    throw Failure{Status::Capacity, "hull leaf capacity exceeded"};
                }
                ++leaves;
                Controls right(storage.data() + (depth + 2) * n, n);
                bisect(local, right, deadline);
                const auto before = result.pieces.size();
                const auto left_cover = self(self, local, a, mid, depth + 1);
                // 父段没有硬见证时，即使左半场深度不足，右半仍可能补齐硬覆盖。
                if (left_cover.hard && (left_cover.field || leaf.witness_cell < 0)) {
                    const auto right_cover = self(self, right, mid, b, depth + 1);
                    if (right_cover.hard && (right_cover.field || leaf.witness_cell < 0)) {
                        return {true, left_cover.field && right_cover.field};
                    }
                }
                // 子段未取得更完整的证据，退回父区间的原始界。
                result.pieces.resize(before);
            }
            result.pieces.push_back(leaf);
            return {leaf.witness_cell >= 0, false};
        };
        recurse(recurse, root, 0, 1, 0);
    }
    result.polytope_certified = true;
    result.field_certified = true;
    result.max_phi_bound = -infinity;
    for (const auto& leaf : result.pieces) {
        deadline.obstacle();
        result.polytope_certified &= leaf.witness_cell >= 0;
        result.field_certified &= leaf.field_certified;
        result.max_phi_bound = std::max(result.max_phi_bound, leaf.max_phi_bound);
    }
    deadline.check();
    result.status = result.field_certified && result.polytope_certified ? Status::Success : Status::VerificationFailed;
    if (!result) {
        result.message = result.observed_violation ? "observed field violation" : "hull proof inconclusive";
    }
}

} // namespace hull
} // namespace detail

/**
 * @brief 认证任意容量的三维分段多项式，分别报告硬凸体覆盖与连续场深度。
 * @param corridor 已生成的走廊。
 * @param poly 局部秒幂基多项式。
 * @param options 基函数、目标深度、细分和时限。
 * @return 连续证书或失败原因。无法证明不等同于已发生碰撞。
 */
template <int MaxCoefficients>
SplineHullCertResult certifySplineHull(const Corridor& corridor,
                                       const SplineTrajectory::PPolyND<3, MaxCoefficients>& poly,
                                       const SplineHullCertOptions& options = {}) {
    const auto start = detail::Clock::now();
    SplineHullCertResult result;
    detail::runSpline(result, "hull certification deadline exceeded", [&] {
        detail::Deadline deadline(options.budget_ms, start);
        detail::hull::prove(corridor, poly, options, deadline, result);
    });
    if (!result && result.status != Status::VerificationFailed) {
        result.polytope_certified = false;
        result.field_certified = false;
        result.max_phi_bound = detail::infinity;
        result.pieces.clear();
    }
    result.elapsed_ms = detail::elapsedMs(start);
    return result;
}

/**
 * @brief 直接认证样条所持多项式，不复制系数。
 * @param corridor 已生成的走廊。
 * @param spline 三维插值样条。
 * @param options 连续证书选项。
 * @return 逐叶证书或失败原因。
 */
template <class Spline>
requires requires(const Spline& s) { s.polynomial(); }
SplineHullCertResult certifySplineHull(const Corridor& corridor, const Spline& spline,
                                       const SplineHullCertOptions& options = {}) {
    return certifySplineHull(corridor, spline.polynomial(), options);
}

} // namespace SmoothUnion
