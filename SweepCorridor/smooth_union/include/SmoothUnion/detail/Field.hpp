#pragma once

#include "Runtime.hpp"
#include "Types.hpp"
#include <algorithm>
#include <bit>
#include <cstdint>
#include <span>

namespace SmoothUnion::detail {

inline constexpr double pi = 3.14159265358979323846;
inline constexpr double field_inset = pi * 1e-12; ///< 严格内缩偏置（米）。
inline constexpr double cap_loss_ratio = 0.4; ///< 六面封顶相对硬最大值的损失上界，以带宽为单位。
inline constexpr double infinity = std::numeric_limits<double>::infinity();
inline constexpr double high_coord_threshold = 1e6; ///< 视点和场查询均启用高精度投影的坐标尺度（米）。
inline constexpr double support_ratio = 4.5; ///< 并集宽、窄两层的带宽比。
inline constexpr double correction = 0.285; ///< 不超过 1 / (support_ratio - 1)，保留正则化损失的安全余量。
inline constexpr double residual = 1 - correction * (support_ratio - 1); ///< 由凹性保证的最小剩余损失比例。

/** @brief 调用内小缓冲；常见活动集不分配，超过栈容量才转入可复用的动态存储。 */
class Jets {
    struct Term {
        double value;
        Vec3 gradient;
    };
    std::array<Term, 48> local_;
    std::vector<Term> extra_;
    std::size_t count_ = 0;

    /** @brief 仅极大活动集溢出时复制到可增长缓冲。 @param term 追加项。 */
    void grow(const Term& term) {
        if (count_ == local_.size()) {
            extra_.reserve(2 * local_.size());
            extra_.assign(local_.begin(), local_.end());
        }
        extra_.push_back(term);
    }

public:
    /** @brief 清空活动项，保留慢路径容量。 */
    void clear() {
        count_ = 0;
    }

    /** @brief 读取有效项数。 @return 未剪枝的缓冲项数。 */
    std::size_t size() const {
        return count_;
    }

    /** @brief 取得可排序区间首地址。 @return 下次追加前有效的连续缓冲。 */
    Term* begin() {
        return count_ <= local_.size() ? local_.data() : extra_.data();
    }

    /**
     * @brief 追加一个活动项。
     * @param value 世界场值（米）。
     * @param gradient 世界梯度。
     */
    void add(double value, const Vec3& gradient) {
        if (count_ < local_.size()) {
            local_[count_] = {value, gradient};
        } else {
            grow({value, gradient});
        }
        ++count_;
    }
};

/**
 * @brief 二项活动集的闭式解；归一化间距 d 的较小权重为 (1 − |d|√(2 − d²))/2。
 * @param a 首项。
 * @param b 次项，两项差的绝对值不超过带宽。
 * @param width 正带宽（米）。
 * @param minimum 为真求并集下确界，否则求面上确界。
 * @return 平滑包络值与解析梯度。
 */
inline FieldJet pairField(const auto& a, const auto& b, double width, bool minimum) {
    const double sign = minimum ? -1.0 : 1.0;
    const double delta = b.value - a.value;
    const double d = delta / width;
    const double square = 2 - d * d;
    const double root = std::sqrt(square);
    const double weight = 0.5 * (1 + sign * d * root);
    const double offset = minimum ? 0.0 : 2.0 / 3;
    const double shift = delta * 0.5 + sign * width * (offset - square * root / 6);
    return {a.value + shift, (1 - weight) * a.gradient + weight * b.gradient};
}

/** @brief 仅有时限的内部查询累计工作量，公开查询在编译期消除此调用。 @param timer 独占时限或空标记。 */
inline void pollField(Deadline* timer) {
    if (timer) {
        timer->obstacle();
    }
}

inline void pollField(std::nullptr_t) {
}

/**
 * @brief 从单纯形约束闭式求面上包络 U 或并集上包络 D 及其世界梯度。
 * @param[in,out] jets 非空的有限场微分（米），允许原地剔除、排序。
 * @param peak 输入的精确极值（米）；面取最大，并集取最小。
 * @param width 正的紧支撑带宽（米）。
 * @param timer 大活动集查询的独占时限，空标记关闭轮询。
 * @param sorted 非零时从升序前缀求 D，零时从未排序的活动面求 U。
 * @return 平滑值（米）与包络定理给出的无量纲梯度；不包含最终偏置。
 */
template<class Timer = std::nullptr_t>
inline FieldJet envelope(Jets& jets, double peak, double width, std::size_t sorted = 0, Timer timer = nullptr) {
    const bool minimum = sorted != 0;
    const double sign = minimum ? -1.0 : 1.0;
    const auto gap = [=](const auto& jet) {
        return sign * (peak - jet.value);
    };

    // 距峰至少一个带宽的项权重严格为零。单活动项时两层的常数不同。

    auto begin = jets.begin();
    auto end = begin + (minimum ? sorted : jets.size());
    if (minimum) {
        while (end > begin + 1 && gap(end[-1]) >= width) {
            pollField(timer);
            --end;
        }
    }
    if (end == begin + 1) {
        const double shift = minimum ? 2 * width / 3 : 0;
        return {peak + shift, begin->gradient};
    }
    const double offset = minimum ? 0.0 : 2.0 / 3.0;
    if (end == begin + 2) {
        return pairField(begin[0], begin[1], width, minimum);
    }
    if (!minimum) {
        std::sort(begin, end, [=](const auto& left, const auto& right) {
            pollField(timer);
            return left.value > right.value;
        });
    }

    // 按升序加入归一化间隙 a，解 Σ(u - a)² = 1 的较大根。

    double sum = 0;
    double squares = 0;
    const double inverse = 1 / width;
    auto stop = begin + 1;
    for (; stop != end; ++stop) {
        pollField(timer);
        const double distance = gap(*stop) * inverse;
        // 在下一个间隙处直接测试归一化方程的左端，只对最终活动集开一次方。
        const double count = static_cast<double>(stop - begin);
        if (distance * (count * distance - 2 * sum) + squares >= 1) {
            break;
        }
        sum += distance;
        squares += distance * distance;
    }
    const double count = static_cast<double>(stop - begin);
    const double discriminant = sum * sum + count * (1 - squares);
    const double threshold = (sum + std::sqrt(std::max(0.0, discriminant))) / count;

    // 最优权重为正部平方；切换时权重与一阶导数同时归零。

    Vec3 gradient = Vec3::Zero();
    double moment = 0;
    for (auto item = begin; item != stop; ++item) {
        pollField(timer);
        const double root = std::max(0.0, threshold - gap(*item) * inverse);
        const double weight = root * root;
        gradient += weight * item->gradient;
        moment += weight * root;
    }
    return {peak + sign * width * (moment / 3 - threshold + offset), gradient};
}

/**
 * @brief 复用升序活动集求双带宽并集场，按梯度范数上界归一化。
 * @param[in,out] jets 宽带内的候选及搜索过程中残留的非活动项，允许原地重排。
 * @param best 单元场最小值（米）。
 * @param width 窄带宽度（米）。
 * @param timer 大活动集查询的独占时限，空标记关闭轮询。
 * @return 含固定内缩量的场值与世界梯度，严格内接并保持 1-Lipschitz。
 */
template<class Timer = std::nullptr_t>
inline FieldJet unionField(Jets& jets, double best, double width, Timer timer = nullptr) {
    static_assert(correction > 0 && correction * (support_ratio - 1) < 1);
    constexpr double scale = 1 / (1 + 2 * correction);
    const double support = support_ratio * width;
    auto begin = jets.begin();
    auto end = std::remove_if(begin, begin + jets.size(), [=](const auto& jet) {
        pollField(timer);
        return jet.value - best >= support;
    });
    if (end == begin + 1) {
        return {scale * (best + residual * 2 * width / 3 + field_inset), scale * begin->gradient};
    }
    if (end == begin + 2) {
        const auto& a = begin[0];
        const auto& b = begin[1];
        const auto wide = pairField(a, b, support, true);
        const auto narrow = std::abs(a.value - b.value) < width ? pairField(a, b, width, true) :
                            FieldJet{best + 2 * width / 3, a.value < b.value ? a.gradient : b.gradient};
        const double value = narrow.value + correction * (narrow.value - wide.value);
        const Vec3 gradient = narrow.gradient + correction * (narrow.gradient - wide.gradient);
        return {scale * (value + field_inset), scale * gradient};
    }
    if (std::all_of(begin, end, [=](const auto& jet) {
            pollField(timer);
            return jet.value == best;
        })) {
        Vec3 sum = Vec3::Zero();
        for (auto item = begin; item != end; ++item) {
            pollField(timer);
            sum += item->gradient;
        }
        const double count = static_cast<double>(end - begin);
        const double shift = residual * 2 * width / (3 * std::sqrt(count));
        return {scale * (best + shift + field_inset), scale * sum / count};
    }

    // D_t 是关于 t 的仿射函数族下确界。凹性保证回收量小于 D_r - D_0。

    std::sort(begin, end, [=](const auto& left, const auto& right) {
        pollField(timer);
        return left.value < right.value;
    });
    const auto narrow = envelope(jets, best, width, end - begin, timer);
    const auto wide = envelope(jets, best, support, end - begin, timer);
    const double value = narrow.value + correction * (narrow.value - wide.value);
    const Vec3 gradient = narrow.gradient + correction * (narrow.gradient - wide.gradient);
    return {scale * (value + field_inset), scale * gradient};
}

/**
 * @brief 六框面单独做凸圆角封顶，同框主辅单元共算一次。
 * @param cell 提供框面和封顶带宽的单元。
 * @param point 世界查询点（米）。
 * @param lower 六个框面距离的最大值（米）。
 * @param[in,out] scratch 本次调用的活动面缓冲。
 * @return 不小于任一框面距离的凸 C² 场微分。
 */
inline FieldJet capField(const Geometry& cell, const Vec3& point, double lower, Jets& scratch) {
    if (!std::isfinite(lower)) {
        return {infinity, Vec3::Zero()};
    }
    const Vec3 negative = cell.lower - point;
    const Vec3 positive = point - cell.upper;
    const Vec3 high = negative.cwiseMax(positive);
    const double width = cell.cap_width;
    if (lower - negative.cwiseMin(positive).maxCoeff() >= width) {
        const int first = high.x() == lower ? 0 : (high.y() == lower ? 1 : 2);
        const int other = first == 0 ? 1 : 0;
        const int last = 3 - first - other;
        const int second = high[other] > high[last] ? other : last;
        const auto axis = [&](int index) { return positive[index] > negative[index] ? 1.0 : -1.0; };
        if (lower - high[second] >= width) {
            Vec3 gradient = Vec3::Zero();
            gradient[first] = axis(first);
            return {lower, gradient};
        }
        const int third = 3 - first - second;
        const double distance = (lower - high[second]) / width;
        const double tail = (lower - high[third]) / width;
        double threshold = (std::sqrt(2 - distance * distance) + distance) / 2;
        if (tail < threshold) {
            const double sum = distance + tail;
            threshold = (sum + std::sqrt(sum * sum + 3 * (1 - distance * distance - tail * tail))) / 3;
        }
        const Vec3 roots = (threshold - (lower - high.array()) / width).max(0);
        const Vec3 weights = roots.cwiseProduct(roots);
        const Vec3 gradient = (positive.array() > negative.array()).select(weights, -weights);
        return {lower + width * (weights.dot(roots) / 3 - threshold + 2.0 / 3.0), gradient};
    }
    scratch.clear();
    for (std::size_t index = 0; index < box_faces; ++index) {
        const int axis = static_cast<int>(index / 2);
        const double value = index % 2 ? cell.lower[axis] - point[axis] : point[axis] - cell.upper[axis];
        if (lower - value < cell.cap_width) {
            Vec3 normal = Vec3::Zero();
            normal[axis] = index % 2 ? -1 : 1;
            scratch.add(value, normal);
        }
    }
    if (scratch.size() == 1) {
        return {lower, scratch.begin()->gradient};
    }
    return envelope(scratch, lower, cell.cap_width);
}

/**
 * @brief 高坐标或大跨度下用长双精度复算有向面距离，计入抵消误差上界。
 * @param face 世界半空间（米）。
 * @param point 有限世界点（米）。
 * @return 保守偏大的有向距离（米），不向不安全侧舍入。
 */
inline double safeSignedDistance(const Face& face, const Vec3& point) {
    constexpr long double roundoff = 16 * std::numeric_limits<long double>::epsilon();
    const auto normal = face.normal.cast<long double>().eval();
    const auto products = normal.cwiseProduct(point.cast<long double>()).eval();
    const long double scale = products.cwiseAbs().sum() + std::abs(static_cast<long double>(face.bound));
    const long double exact = products.sum() - static_cast<long double>(face.bound);
    const long double conservative = exact + roundoff * scale;
    double d = static_cast<double>(conservative);
    if (std::isfinite(d) && static_cast<long double>(d) < conservative) {
        d = std::nextafter(d, infinity);
    }
    return d;
}

/**
 * @brief 独立求值单个凸单元，用于生成、恢复、高坐标和超大面集回退。
 * @param cell 具有非空面集和正带宽的认证单元。
 * @param point 有限世界坐标（米）。
 * @param cap 同框共享的圆角封顶场微分。
 * @param[in,out] scratch 调用方独占的面微分缓冲区，内容将被覆盖。
 * @param precise 为真时改用长双精度保守面距离防止大坐标点积抵消。
 * @param deadline 生成或认证时限，独立查询时为空。
 * @return U 的值和梯度。
 */
template<class Timer = std::nullptr_t>
inline FieldJet cellField(const auto& cell, const Vec3& point, const FieldJet& cap, Jets& scratch,
                          bool precise = false, Timer deadline = nullptr) {
    const auto distance = [&](const Face& face) {
        pollField(deadline);
        return precise ? safeSignedDistance(face, point) : face.signedDistance(point);
    };
    double peak = cap.value;
    for (std::size_t index = box_faces; index < cell.faceCount(); ++index) {
        const double value = distance(cell.face(index));
        if (std::isnan(value) || value == infinity) {
            return {infinity, Vec3::Zero()};
        }
        peak = std::max(peak, value);
    }
    scratch.clear();
    if (peak - cap.value < cell.face_width) {
        scratch.add(cap.value, cap.gradient);
    }
    for (std::size_t index = box_faces; index < cell.faceCount(); ++index) {
        const auto& face = cell.face(index);
        const double value = distance(face);
        if (peak - value < cell.face_width) {
            scratch.add(value, face.normal);
        }
    }
    if (scratch.size() == 0) {
        return {infinity, Vec3::Zero()};
    }
    if (scratch.size() == 1) {
        return {peak, scratch.begin()->gradient};
    }
    return envelope(scratch, peak, cell.face_width, 0, deadline);
}

struct HullAccess;

} // namespace SmoothUnion::detail

namespace SmoothUnion {

/** @brief 不可变的严格内接 C² 并集场与独立三次引导线；并发查询不共享工作区。 */
class Corridor {
    friend class Generator;
    friend struct detail::HullAccess;
    std::vector<Cell> cells_;
    std::vector<std::array<Vec3, 4>> spine_;
    std::vector<std::size_t> auxiliary_ends_; ///< 各主单元的同框辅助单元连续区间右开端点。
    double blend_ = 0;

    /** @brief 连续主段的平衡包围盒树；叶结点保存同框组号。 */
    struct Node {
        Vec3 lower;
        Vec3 upper;
        std::size_t group;
        std::size_t right;

        /** @brief 取子树场值下界。 @param point 世界点（米）。 @return 有向框面距离（米）。 */
        double bound(const Vec3& point) const {
            return (lower - point).cwiseMax(point - upper).maxCoeff();
        }
    };
    std::vector<Node> tree_;

    static constexpr std::size_t pack_limit = 16; ///< 单次扫描最多缓存的四面包数。

    bool poll_queries_ = false; ///< 大树或大面集的内部查询需要在单次求值中轮询。
    bool large_coords_ = false; ///< 存在大坐标框或剩余内缩小到舍入误差量级时走高精度回退。
    double precise_scale_ = detail::high_coord_threshold;

    /**
     * @brief 将四个有向距离与活动带比较，位序与面序一致。
     * @param values 四个有向距离（米）。
     * @param peak 已知最大值（米）。
     * @param width 单元面带宽（米）。
     * @return 可能有正权重的槽位掩码。
     */
    static unsigned activeMask(const Eigen::Array4d& values, double peak, double width) {
#if defined(EIGEN_VECTORIZE_SSE2)
        const auto pair = [&](int offset) {
            const auto gaps = _mm_sub_pd(_mm_set1_pd(peak), _mm_loadu_pd(values.data() + offset));
            return _mm_movemask_pd(_mm_cmplt_pd(gaps, _mm_set1_pd(width)));
        };
        return pair(0) | (pair(2) << 2);
#else
        unsigned mask = 0;
        for (int slot = 0; slot < 4; ++slot) {
            mask |= static_cast<unsigned>(peak - values[slot] < width) << slot;
        }
        return mask;
#endif
    }

    /**
     * @brief 建立只读分列面表及同框组索引，不保存跨复制失效的裸指针。
     * @param drafts 生成期间的临时多面体。
     * @param deadline 本次生成的时限。
     * @return 无返回值；建索引超时中断本次生成。
     */
    template<class Deadline>
    void indexCells(const std::vector<detail::Draft>& drafts, Deadline& deadline) {
        std::size_t count = 0;
        poll_queries_ = drafts.size() > 128;
        for (const auto& cell : drafts) {
            deadline.obstacle();
            count += (cell.faceCount() - detail::box_faces + 3) / 4;
            poll_queries_ |= cell.faceCount() > detail::box_faces + 4 * pack_limit;
        }
        auto table = std::make_shared<std::vector<detail::Planes>>();
        table->reserve(count);
        cells_.reserve(drafts.size());
        for (const auto& draft : drafts) {
            deadline.check();
            auto& cell = cells_.emplace_back();
            static_cast<Geometry&>(cell) = draft;
            cell.planes_ = table;
            cell.count_ = draft.faceCount();
            cell.first_block_ = table->size();
            for (std::size_t side = detail::box_faces; side < draft.faceCount(); ++side) {
                deadline.obstacle();
                const auto slot = (side - detail::box_faces) % 4;
                if (slot == 0) {
                    table->emplace_back();
                }
                auto& block = table->back();
                const auto& face = draft.face(side);
                block.normal_x[slot] = face.normal.x();
                block.normal_y[slot] = face.normal.y();
                block.normal_z[slot] = face.normal.z();
                block.bound[slot] = face.bound;
            }
        }
        tree_.reserve(2 * primaryCellCount() - 1);
        buildTree(0, primaryCellCount(), deadline);
        const double slack = detail::field_inset + detail::residual * (2.0 * blend_ / 3.0) /
                              std::sqrt(static_cast<double>(cells_.size()));
        precise_scale_ = std::min(detail::high_coord_threshold,
                                  slack / (32.0 * std::numeric_limits<double>::epsilon()));
        const auto& root = tree_.front();
        large_coords_ = root.lower.cwiseAbs().maxCoeff() > precise_scale_ ||
                        root.upper.cwiseAbs().maxCoeff() > precise_scale_;
    }

    /**
     * @brief 按主段顺序先序写入平衡树，左子树紧跟父结点。
     * @param begin 首组编号。
     * @param end 组编号右开端点。
     * @param deadline 本次生成时限。
     * @return 本子树的根下标。
     */
    template<class Deadline>
    std::size_t buildTree(std::size_t begin, std::size_t end, Deadline& deadline) {
        deadline.obstacle();
        const auto root = tree_.size();
        tree_.push_back({cells_[begin].lower, cells_[begin].upper, begin, 0});
        if (end - begin > 1) {
            const auto middle = begin + (end - begin) / 2;
            const auto left = buildTree(begin, middle, deadline);
            const auto right = buildTree(middle, end, deadline);
            tree_[root].right = right;
            tree_[root].lower = tree_[left].lower.cwiseMin(tree_[right].lower);
            tree_[root].upper = tree_[left].upper.cwiseMax(tree_[right].upper);
        } else {
            auto& node = tree_[root];
            const auto first = begin == 0 ? primaryCellCount() : auxiliary_ends_[begin - 1];
            for (std::size_t entry = first - 1; entry < auxiliary_ends_[begin]; ++entry) {
                const auto& cell = cells_[entry < first ? begin : entry];
                Vec3 lower = cell.lower;
                Vec3 upper = cell.upper;
                for (std::size_t side = detail::box_faces; side < cell.faceCount(); ++side) {
                    deadline.obstacle();
                    const auto& face = cell.face(side);
                    for (int axis = 0; axis < 3; ++axis) {
                        if (face.normal == Vec3::Unit(axis)) {
                            upper[axis] = std::min(upper[axis], face.bound);
                        } else if (face.normal == -Vec3::Unit(axis)) {
                            lower[axis] = std::max(lower[axis], -face.bound);
                        }
                    }
                }
                node.lower = entry < first ? lower : node.lower.cwiseMin(lower).eval();
                node.upper = entry < first ? upper : node.upper.cwiseMax(upper).eval();
            }
        }
        return root;
    }

    /**
     * @brief 一次求全部控制点的硬面上界，框面最大值由控制点包围盒直接提供。
     * @param id 有效单元编号。
     * @param points 世界控制点。
     * @param box 六框面最大残差。
     * @param magnitude 控制点坐标的最大绝对值。
     * @param deadline 认证时限。
     * @return 计入投影和截距舍入保护的最大有向距离。
     */
    double planePeak(std::size_t id, std::span<const Vec3> points, double box, double magnitude,
                     detail::Deadline& deadline) const {
        const auto& cell = cells_[id];
        double peak = box;
        if (large_coords_ || magnitude > precise_scale_) {
            for (std::size_t i = detail::box_faces; i < cell.count_; ++i) {
                const auto face = cell.face(i);
                for (const auto& p : points) {
                    deadline.obstacle();
                    peak = std::max(peak, detail::safeSignedDistance(face, p));
                }
            }
        } else if (cell.count_ > detail::box_faces) {
            Eigen::Array4d maxima = Eigen::Array4d::Constant(box);
            const auto blocks = (cell.count_ - detail::box_faces + 3) / 4;
            for (std::size_t i = 0; i < blocks; ++i) {
                const auto& block = (*cell.planes_)[cell.first_block_ + i];
                for (const auto& p : points) {
                    deadline.obstacle();
                    maxima = maxima.max(block.distances(p));
                }
            }
            peak = maxima.maxCoeff();
        }
        // 单位法向给出 |b| ≤ |n·x−b| + 3‖x‖∞。统一扩张最大残差即可包住各面，
        // 因为 d + ε|d| 对 d 单调；大跨度下也不能忽略框面相减本身的 ULP。
        constexpr double guard = 16 * std::numeric_limits<double>::epsilon();
        return peak + guard * (1 + std::abs(peak) + 3 * magnitude);
    }

    /**
     * @brief 遍历完整包住控制点框的候选组，优先尝试相邻叶的见证。
     * @param box 控制点包围盒。
     * @param hint 上一个凸包的见证编号。
     * @param visit 返回真即停止的单元回调。
     * @param deadline 认证时限。
     */
    void visitCovering(const Bounds& box, int hint, const auto& visit, detail::Deadline& deadline) const {
        const auto first = static_cast<std::size_t>(hint);
        if (first < cellCount() && visit(first)) {
            return;
        }
        std::array<std::size_t, std::numeric_limits<std::size_t>::digits> stack;
        stack[0] = 0;
        std::size_t size = 1;
        while (size != 0) {
            deadline.obstacle();
            const auto index = stack[--size];
            const auto& node = tree_[index];
            if ((node.lower.array() > box.lower.array()).any() || (node.upper.array() < box.upper.array()).any()) {
                continue;
            }
            if (node.right) {
                stack[size++] = node.right;
                stack[size++] = index + 1;
                continue;
            }
            const auto group = node.group;
            if (group != first && visit(group)) {
                return;
            }
            const auto begin = group == 0 ? primaryCellCount() : auxiliary_ends_[group - 1];
            for (auto i = begin; i < auxiliary_ends_[group]; ++i) {
                deadline.obstacle();
                if (i != first && visit(i)) {
                    return;
                }
            }
        }
    }

public:
    /**
     * @brief 检查是否没有可查询的单元。
     * @return 默认构造和生成失败时为真。
     */
    bool empty() const {
        return cells_.empty();
    }

    /**
     * @brief 统计全部认证凸体。
     * @return 主、辅单元数之和，空走廊为零。
     */
    std::size_t cellCount() const {
        return cells_.size();
    }

    /**
     * @brief 统计沿种子依次排列的主单元。
     * @return 与引导线段数相同，空走廊为零。
     */
    std::size_t primaryCellCount() const {
        return spine_.size();
    }

    /**
     * @brief 统计全部单元的半空间数，含局部框面。
     * @return 面总数，空走廊为零。
     */
    std::size_t totalFaces() const {
        std::size_t count = 0;
        for (const auto& cell : cells_) {
            count += cell.faceCount();
        }
        return count;
    }

    /**
     * @brief 读取并集层的窄带宽度，多单元查询的完整支撑半径为其 4.5 倍。
     * @return 带宽 r（米），空走廊为零。
     */
    double blendWidth() const {
        return blend_;
    }

    /**
     * @brief 读取并集层归一化之前的固定内缩量。
     * @return 正偏置 δ（米），不随单元数量变化。
     */
    double inset() const {
        return detail::field_inset;
    }

    /**
     * @brief 合并所有局部框，给出非正子水平集的世界包围盒。
     * @return 保守上下界（米），空走廊返回原点退化盒。
     */
    Bounds bounds() const {
        if (empty()) {
            return {Vec3::Zero(), Vec3::Zero()};
        }
        Bounds box{cells_.front().lower, cells_.front().upper};
        for (const auto& cell : cells_) {
            box.lower = box.lower.cwiseMin(cell.lower);
            box.upper = box.upper.cwiseMax(cell.upper);
        }
        return box;
    }

    /**
     * @brief 读取世界坐标认证单元，主单元在前。
     * @return 与走廊同寿命的只读列表，空走廊返回空列表。
     */
    const std::vector<Cell>& cells() const {
        return cells_;
    }

    /**
     * @brief 读取独立的分段 C¹ 三次 Bézier 引导线，不参与场求值。
     * @return 每段四个世界控制点（米），引用寿命随走廊，空走廊无段。
     */
    const std::vector<std::array<Vec3, 4>>& spine() const {
        return spine_;
    }

    /**
     * @brief 闭式计算全局场与解析梯度，单个凸体直接返回其恢复场。
     * @param point 有限世界坐标（米），内外均可。
     * @return 场值（米）和世界梯度；空走廊或非有限点返回正无穷和零梯度。
     */
    FieldJet query(const Vec3& point) const {
        int hint = -1;
        return query(point, hint);
    }

    /**
     * @brief 优先求上一见证的场值以收紧树剪枝，仍按原遍历次序融合活动项。
     * @param point 世界点（米）。
     * @param[in,out] hint 调用方独占的提示，越界时忽略。返回最小单元编号（并列取首），无效时为 -1。
     * @return 与无提示查询相同的场微分。
     */
    FieldJet query(const Vec3& point, int& hint) const {
        return queryImpl(point, hint, nullptr);
    }

private:
    /** @brief 内部查询与公开查询共用场算法，只有大规模内部调用传入独占时限。 */
    template<class Timer>
    FieldJet queryImpl(const Vec3& point, int& hint, Timer timer) const {
        namespace field = detail;
        const auto cached = static_cast<std::size_t>(hint);
        hint = -1;
        if (empty() || !point.allFinite()) {
            return {field::infinity, Vec3::Zero()};
        }
        if (cellCount() == 1) {
            hint = 0;
            return repairImpl(0, point, timer);
        }

        const auto& planes = *cells_.front().planes_;
        const std::size_t groups = primaryCellCount();
        const double support = field::support_ratio * blend_;
        std::array<Eigen::Array4d, pack_limit> values;
        field::Jets faces;
        const bool precise = large_coords_ || point.cwiseAbs().maxCoeff() > precise_scale_;
        field::Jets active;
        double best = field::infinity;
        double best_repair = field::infinity;
        const double shift = 2 * blend_ / 3;
        const auto visit = [&](std::size_t id, const FieldJet& jet) {
            if (jet.value - best < support) {
                if (best - jet.value >= support) {
                    active.clear();
                }
                // 树剪枝依赖原始最小值；见证按恢复场实际舍入后的值并列取首。
                best = std::min(best, jet.value);
                const double repair = jet.value + shift + inset();
                if (repair < best_repair || (repair == best_repair && id < static_cast<std::size_t>(hint))) {
                    best_repair = repair;
                    hint = static_cast<int>(id);
                }
                active.add(jet.value, jet.gradient);
            }
        };

        const auto evaluate = [&](std::size_t id, double lower, double cap_loss, FieldJet& cap) -> FieldJet {
            const auto& cell = cells_[id];
            const auto first = cell.first_block_;
            const auto blocks = (cell.count_ - field::box_faces + 3) / 4;
            if (precise || cell.faceCount() - field::box_faces > pack_limit * 4) {
                if (cap.value == -field::infinity) {
                    cap = field::capField(cell, point, lower, faces);
                }
                return field::cellField(cell, point, cap, faces, precise, timer);
            }
            Eigen::Array4d maxima = Eigen::Array4d::Constant(-field::infinity);
            if (blocks > 0) {
                values[0] = planes[first].distances(point);
                maxima = values[0];
            }
            for (std::size_t block = 1; block < blocks; ++block) {
                values[block] = planes[first + block].distances(point);
                maxima = maxima.max(values[block]);
            }
            double peak = maxima.maxCoeff();
            if (peak - best >= support) {
                return {field::infinity, Vec3::Zero()};
            }
            if (peak - lower - cap_loss < cell.face_width && cap.value == -field::infinity) {
                cap = field::capField(cell, point, lower, faces);
                if (cap.value - best >= support) {
                    return {field::infinity, Vec3::Zero()};
                }
            }
            if (cap.value - peak >= cell.face_width) {
                return cap;
            }
            peak = std::max(peak, cap.value);
            std::uint64_t mask = 0;
            for (std::size_t block = 0; block < blocks; ++block) {
                const std::uint64_t bits = activeMask(values[block], peak, cell.face_width);
                mask |= bits << (4 * block);
            }
            const auto unpack = [&](unsigned side) -> FieldJet {
                const auto& packet = planes[first + side / 4];
                const int slot = side % 4;
                return {values[side / 4][slot], {packet.normal_x[slot], packet.normal_y[slot],
                                                  packet.normal_z[slot]}};
            };
            if (mask == 0) {
                return cap;
            }
            const auto leading = unpack(std::countr_zero(mask));
            mask &= mask - 1;
            const bool include_cap = peak - cap.value < cell.face_width;
            if (mask == 0) {
                return include_cap ? field::pairField(cap, leading, cell.face_width, false) : leading;
            }
            if (!include_cap && std::has_single_bit(mask)) {
                return field::pairField(leading, unpack(std::countr_zero(mask)), cell.face_width, false);
            }
            faces.clear();
            if (include_cap) {
                faces.add(cap.value, cap.gradient);
            }
            faces.add(leading.value, leading.gradient);
            while (mask != 0) {
                const auto term = unpack(std::countr_zero(mask));
                mask &= mask - 1;
                faces.add(term.value, term.gradient);
            }
            return field::envelope(faces, peak, cell.face_width, 0, timer);
        };
        FieldJet seeded{field::infinity, Vec3::Zero()};
        if (cached < cells_.size()) {
            const auto& cell = cells_[cached];
            FieldJet cap{-field::infinity, Vec3::Zero()};
            seeded = evaluate(cached, cell.lowerBound(point), field::cap_loss_ratio * cell.cap_width, cap);
            best = seeded.value;
        }

        // 主辅单元共享六框面。当前最小值只会下降，被剪掉的整组不可能重新激活。

        struct Entry {
            std::size_t index;
            double lower;
        };
        std::array<Entry, std::numeric_limits<std::size_t>::digits> stack;
        stack[0] = {0, tree_.front().bound(point)};
        std::size_t size = 1;
        while (size > 0) {
            field::pollField(timer);
            auto current = stack[--size];
            if (current.lower - best >= support) {
                continue;
            }
            while (tree_[current.index].right != 0) {
                field::pollField(timer);
                const auto right = tree_[current.index].right;
                const auto left = current.index + 1;
                Entry far{right, tree_[right].bound(point)};
                current = {left, tree_[left].bound(point)};
                if (far.lower < current.lower) {
                    std::swap(far, current);
                }
                if (far.lower - best < support) {
                    stack[size++] = far;
                }
                if (current.lower - best >= support) {
                    break;
                }
            }
            if (current.lower - best >= support || !std::isfinite(current.lower)) {
                continue;
            }
            const auto group = tree_[current.index].group;
            const std::size_t begin = group == 0 ? groups : auxiliary_ends_[group - 1];
            const auto& parent = cells_[group];
            FieldJet cap{-field::infinity, Vec3::Zero()};
            const double lower = parent.lowerBound(point);
            const double cap_loss = field::cap_loss_ratio * parent.cap_width;
            for (std::size_t index = begin - 1; index < auxiliary_ends_[group]; ++index) {
                field::pollField(timer);
                const auto id = index < begin ? group : index;
                const auto jet = id == cached ? seeded : evaluate(id, lower, cap_loss, cap);
                if (cap.value - best >= support) {
                    break;
                }
                visit(id, jet);
            }
        }
        if (active.size() == 0) {
            return {field::infinity, Vec3::Zero()};
        }
        return field::unionField(active, best, blend_, timer);
    }

public:
    /**
     * @brief 判断世界点是否属于闭的非正子水平集。
     * @param point 世界坐标（米）。
     * @return 边界计入内部，空走廊或非有限点为假。
     */
    bool contains(const Vec3& point) const {
        return query(point).value <= 0;
    }

    /**
     * @brief 选择使凸单元场最小的见证，恢复期间应固定该编号。
     * @param point 有限世界坐标（米）。
     * @return 从零开始的单元编号，并列取首个；空走廊或非有限点返回 -1。
     */
    int witnessCell(const Vec3& point) const {
        int chosen = -1;
        query(point, chosen);
        return chosen;
    }

    /**
     * @brief 求全局凸恢复场 H_i = U_i + 2r/3 + δ；其非正集内接并集。
     * @param cell_index 固定见证编号，须在 [0, cellCount()) 内。
     * @param point 有限世界坐标（米）。
     * @return 值（米）和梯度；非法编号抛出 std::out_of_range，非有限点返回正无穷与零梯度。
     */
    FieldJet repairField(int cell_index, const Vec3& point) const {
        return repairImpl(cell_index, point, nullptr);
    }

private:
    /** @brief 复用单单元恢复求值，内部认证时可中断大面集扫描。 */
    template<class Timer>
    FieldJet repairImpl(int cell_index, const Vec3& point, Timer timer) const {
        const auto& cell = cells_.at(static_cast<std::size_t>(cell_index));
        if (!point.allFinite()) {
            return {detail::infinity, Vec3::Zero()};
        }
        const bool precise = large_coords_ || point.cwiseAbs().maxCoeff() > precise_scale_;
        detail::Jets faces;
        const auto cap = detail::capField(cell, point, cell.lowerBound(point), faces);
        auto jet = detail::cellField(cell, point, cap, faces, precise, timer);
        jet.value += 2 * blend_ / 3;
        jet.value += inset();
        return jet;
    }
};

/** @brief 一次完整生成的结果；失败时不发布部分走廊。 */
struct Result {
    Status status = Status::InvalidInput;
    std::string message;
    Corridor corridor;
    Metrics metrics;

    /**
     * @brief 检查生成状态。
     * @return 仅成功时为真，此时走廊非空。
     */
    explicit operator bool() const {
        return status == Status::Success;
    }
};

} // namespace SmoothUnion
