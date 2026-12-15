#pragma once

#include "Runtime.hpp"
#include "Types.hpp"
#include <algorithm>
#include <bit>
#include <cstdint>
#include <numeric>
#include <utility>

namespace SmoothUnion::detail {

/**
 * @brief 求闭线段到轴对齐实心立方体的最近点差向量，方向由段指向体素。
 * @param offset 体素中心减保护段起点（世界米）。
 * @param edge 保护段终点减起点（世界米），允许为零。
 * @param half 正的体素半边长（米）。
 * @return 世界分离向量（米）；相交时为零，不对退化段做除法。
 */
template<class Vector>
inline Vector voxelSeparation(const Vector& offset, const Vector& edge, typename Vector::Scalar half) {
    using Scalar = typename Vector::Scalar;
    const auto residual = [half](const Vector& delta) -> Vector {
        return delta - delta.cwiseMin(half).cwiseMax(-half);
    };
    const Vector first = residual(offset);
    if (first.dot(edge) <= 0) {
        return first;
    }
    const Vector last = residual(offset - edge);
    if (last.dot(edge) >= 0) {
        return last;
    }

    // 三轴各有两个钳位断点，加上首尾；每个区间距离平方都是二次式。

    constexpr std::size_t knot_count = 2 * Vec3::RowsAtCompileTime + 2;
    std::array<Scalar, knot_count> knots;
    knots.fill(1);
    knots.front() = 0;
    std::size_t count = 1;
    for (int axis = 0; axis < edge.size(); ++axis) {
        if (edge[axis] == 0) {
            continue;
        }
        for (Scalar side : {-half, half}) {
            const Scalar distance = offset[axis] - side;
            if ((distance > 0 && distance < edge[axis]) || (distance < 0 && distance > edge[axis])) {
                knots[count++] = distance / edge[axis];
            }
        }
    }
    std::sort(knots.begin(), knots.end());

    // 导数单调，首个包含极小值的区间给出全局最近点。

    for (std::size_t index = 1; index <= count; ++index) {
        const Scalar mid = (knots[index - 1] + knots[index]) / 2;
        const Vector delta = residual(offset - mid * edge);
        Vector slope = edge;
        for (int axis = 0; axis < edge.size(); ++axis) {
            if (delta[axis] == 0) {
                slope[axis] = 0;
            }
        }
        const Scalar speed = slope.squaredNorm();
        if (speed == 0) {
            return delta;
        }
        const Scalar time = mid + delta.dot(slope) / speed;
        if (!std::isfinite(time)) {
            return Vector::Constant(std::numeric_limits<Scalar>::quiet_NaN());
        }
        if (time <= knots[index]) {
            return residual(offset - std::max(knots[index - 1], time) * edge);
        }
    }
    return last;
}

/**
 * @brief 复核误差带内或双精度溢出的闭段，以同一法向在两个端点验证分离。
 * @param a 世界起点（米）。
 * @param b 世界终点（米）。
 * @param obstacle 原始实体。
 * @param half 体素半边长，球或点为零。
 * @param padding 要求的净空（米）。
 * @return 长双精度能够严格证明整段分离时为真。
 */
inline bool preciseSegmentFree(const Vec3& a, const Vec3& b, const Sphere& obstacle,
                               long double half, long double padding) {
    const auto offset = (obstacle.center.cast<long double>() - a.cast<long double>()).eval();
    const auto edge = (b.cast<long double>() - a.cast<long double>()).eval();
    auto normal = offset;
    if (half > 0) {
        normal = voxelSeparation(offset, edge, half);
    } else {
        const long double squared = edge.squaredNorm();
        if (squared > 0) {
            normal -= std::clamp(offset.dot(edge) / squared, 0.0L, 1.0L) * edge;
        }
    }
    const long double length = std::hypot(normal.x(), normal.y(), normal.z());
    if (!(length > 0) || !std::isfinite(length)) {
        return false;
    }
    normal /= length;
    const long double reach = padding + (half > 0 ? half * normal.cwiseAbs().sum() : obstacle.radius);
    const auto separated = [&](const Vec3& endpoint) {
        const auto delta = (obstacle.center.cast<long double>() - endpoint.cast<long double>()).eval();
        const auto products = normal.cwiseProduct(delta).eval();
        const long double scale = products.cwiseAbs().sum() + reach;
        return products.sum() - reach > 64 * std::numeric_limits<long double>::epsilon() * scale;
    };
    return separated(a) && separated(b);
}

} // namespace SmoothUnion::detail

namespace SmoothUnion {

/** @brief 只读原始实体索引。空间次序仅影响访问顺序，包围盒和精查均使用原始双精度坐标。 */
class ObstacleMap {
public:
    /** @brief 至多十六个连续实体的中心包围盒，编号为左闭右开区间。 */
    struct Packet {
        Bounds box;
        int begin;
        int end;
    };

private:
    /** @brief 先序树，未命中时跳过整个子树。 */
    struct Node {
        Bounds box;
        int next;
        int leaf;
    };

    std::vector<Sphere> obstacles_;
    std::vector<Packet> packets_;
    std::vector<Node> nodes_;
    double half_ = 0;
    double extent_ = 0;
    double scale_ = 1;

    // 规则地图的每个竖列最多 64 层，只用于短距离探测。任意中心和稀疏大图仍走树。
    Vec3 origin_ = Vec3::Zero();
    Eigen::Vector3i shape_ = Eigen::Vector3i::Zero();
    std::vector<std::uint64_t> columns_;

    /**
     * @brief 计算单轴体素净空，近表面抵消时从原始坐标重新相减。
     * @param point 查询坐标（米）。
     * @param center 体素坐标（米）。
     * @return 到闭区间的非负距离（米）。
     */
    double voxelGap(double point, double center) const {
        const double gap = std::abs(point - center) - half_;
        if (std::abs(gap) <= 16 * std::numeric_limits<double>::epsilon() * half_) {
            const long double delta = static_cast<long double>(point) - center;
            return static_cast<double>(std::max(0.0L, std::abs(delta) - half_));
        }
        return std::max(0.0, gap);
    }

    /**
     * @brief 仅当中心可按格号逐位精确恢复时启用位图，不改变体素位置。
     * @param lower 中心坐标最小值。
     * @param upper 中心坐标最大值。
     * @param span 中心包围盒最长轴的半长。
     * @param input 原始实体访问器。
     * @param[out] keys 成功时写入原始实体的空间码。
     * @return 是否构造出精确位图及空间码。
     */
    template<class Read>
    bool indexColumns(const Vec3& lower, const Vec3& upper, double span, const Read& input,
                      std::vector<std::uint32_t>& keys) {
        const double step = 2 * half_;
        if (half_ == 0 || scale_ > 1e8 * step || !std::isfinite(step)) {
            return false;
        }
        const Vec3 lengths = (upper - lower) / step;
        if (!(lengths.maxCoeff() <= 2047 && lengths.z() <= 63)) {
            return false;
        }
        origin_ = lower;
        shape_ = lengths.array().round().cast<int>() + 1;
        const auto size = static_cast<std::size_t>(shape_.x()) * shape_.y();
        if (size > 2 * keys.size()) {
            return false;
        }
        std::vector<std::uint64_t> columns(size);
        // 同一轴上相同格号共享量化与交织结果。
        std::array<std::vector<std::uint32_t>, 3> codes;
        for (int axis = 0; axis < 3; ++axis) {
            codes[axis].reserve(shape_[axis]);
            for (int j = 0; j < shape_[axis]; ++j) {
                const double point = lower[axis] + j * step;
                const double relative = (0.5 * point - 0.5 * lower[axis]) / span;
                const auto value = static_cast<std::uint32_t>(std::clamp(1024 * relative, 0.0, 1023.0));
                codes[axis].push_back(spread(value) << axis);
            }
        }
        const double inverse = 1 / step;
        for (std::size_t i = 0; i < keys.size(); ++i) {
            const Sphere& obstacle = input(i);
            const auto id = ((obstacle.center - lower).array() * inverse + 0.5).cast<int>().eval();
            if ((id >= shape_.array()).any() ||
                (lower.array() + step * id.cast<double>() != obstacle.center.array()).any()) {
                return false;
            }
            columns[id.y() * shape_.x() + id.x()] |= std::uint64_t{1} << id.z();
            keys[i] = codes[0][id.x()] | codes[1][id.y()] | codes[2][id.z()];
        }
        columns_.swap(columns);
        return true;
    }

    /**
     * @brief 从位图逐列检索距查询高度最近的上下两个实心体素。
     * @param point 有限查询点（米）。
     * @param limit 截断半径（米）。
     * @param cutoff 低于此距离可直接返回零（米）。
     * @param deadline 可选的生成时限。
     * @return 截断后的最近距离，不满足阈值时返回零。
     */
    double columnDistance(const Vec3& point, double limit, double cutoff, detail::Deadline* deadline) const {
        const double step = 2 * half_;
        const Vec3 local = (point - origin_) / step;
        const double radius = limit / step + 0.500001;
        if ((local.array() < -radius).any() || (local.array() > shape_.cast<double>().array() + radius).any()) {
            return limit;
        }
        const int x0 = std::max(0, static_cast<int>(local.x() - radius));
        const int y0 = std::max(0, static_cast<int>(local.y() - radius));
        const int x1 = std::min(shape_.x() - 1, static_cast<int>(local.x() + radius));
        const int y1 = std::min(shape_.y() - 1, static_cast<int>(local.y() + radius));
        const int split = std::clamp(static_cast<int>(std::floor(local.z())) + 1, 0, 64);
        const std::uint64_t mask = split == 64 ? 0 : ~std::uint64_t{0} << split;
        const auto gap = [&](int axis, int index) {
            return voxelGap(point[axis], origin_[axis] + step * index);
        };
        double best = limit * limit;
        for (int y = y0; y <= y1; ++y) {
            const double dy = gap(1, y);
            if (dy * dy >= best) {
                continue;
            }
            for (int x = x0; x <= x1; ++x) {
                if (deadline) {
                    deadline->obstacle();
                }
                const auto bits = columns_[y * shape_.x() + x];
                if (bits == 0) {
                    continue;
                }
                const double dx = gap(0, x);
                const double xy = dx * dx + dy * dy;
                if (xy >= best) {
                    continue;
                }
                double dz = limit;
                if (bits & mask) {
                    dz = gap(2, std::countr_zero(bits & mask));
                }
                if (bits & ~mask) {
                    dz = std::min(dz, gap(2, 63 - std::countl_zero(bits & ~mask)));
                }
                best = std::min(best, xy + dz * dz);
                if (best <= cutoff * cutoff) {
                    return 0;
                }
            }
        }
        return std::sqrt(best);
    }

    /** @brief 将十位坐标铺到三维交织码。 @param x 量化坐标。 @return 交织后的三十位掩码。 */
    static std::uint32_t spread(std::uint32_t x) {
        x = (x | (x << 16)) & 0x030000ffu;
        x = (x | (x << 8)) & 0x0300f00fu;
        x = (x | (x << 4)) & 0x030c30c3u;
        return (x | (x << 2)) & 0x09249249u;
    }

    /**
     * @brief 先访问高位 Morton 区间，沿用稳定排序的子区间顺序以确定等距裁面。
     * @param input 未量化的原始实体。
     * @param order 按 Morton 码稳定排序的索引。
     * @param begin 左端编号。
     * @param end 右开编号。
     * @return 当前子树根下标。
     */
    template<class Read>
    int build(const Read& input, const std::vector<int>& order, int begin, int end) {
        const int id = static_cast<int>(nodes_.size());
        nodes_.emplace_back();
        const int mid = begin + (end - begin) / 2;
        if (end - begin > 16) {
            const int high = build(input, order, mid, end);
            const int low = build(input, order, begin, mid);
            auto& node = nodes_[id];
            node.leaf = -1;
            node.box.lower = nodes_[low].box.lower.cwiseMin(nodes_[high].box.lower);
            node.box.upper = nodes_[low].box.upper.cwiseMax(nodes_[high].box.upper);
        } else {
            auto& node = nodes_[id];
            const int first = static_cast<int>(obstacles_.size());
            node.box.lower = input(order[begin]).center;
            node.box.upper = node.box.lower;
            const auto append = [&](int from, int to) {
                for (int i = from; i < to; ++i) {
                    const auto& obstacle = input(order[i]);
                    obstacles_.push_back(obstacle);
                    node.box.lower = node.box.lower.cwiseMin(obstacle.center);
                    node.box.upper = node.box.upper.cwiseMax(obstacle.center);
                }
            };
            if (end - begin > 8) {
                append(mid, end);
                append(begin, mid);
            } else {
                append(begin, end);
            }
            node.leaf = static_cast<int>(packets_.size());
            packets_.push_back({node.box, first, static_cast<int>(obstacles_.size())});
        }
        nodes_[id].next = static_cast<int>(nodes_.size());
        return id;
    }

    /**
     * @brief 建立稳定的三趟基数排序和紧凑空间树，直接从调用方读取，不复制输入数组。
     * @param size 实体数量。
     * @param half 体素半边长，非体素为零。
     * @param input 通过下标读取原始实体的函数。
     */
    template<class Read>
    ObstacleMap(std::size_t size, double half, const Read& input) : half_(half) {
        if (size == 0) {
            return;
        }
        if (size > static_cast<std::size_t>(std::numeric_limits<int>::max() / 2)) {
            throw std::invalid_argument("too many obstacles");
        }
        Vec3 lower = input(0).center;
        Vec3 upper = lower;
        for (std::size_t i = 0; i < size; ++i) {
            const Sphere& obstacle = input(i);
            if (!(obstacle.radius >= 0) || !(obstacle.center.array().abs() + obstacle.radius).isFinite().all()) {
                throw std::invalid_argument("invalid obstacle");
            }
            extent_ = std::max(extent_, obstacle.radius);
            lower = lower.cwiseMin(obstacle.center);
            upper = upper.cwiseMax(obstacle.center);
        }
        if (half_ > 0) {
            extent_ = half_;
        }
        scale_ = std::max({scale_, lower.cwiseAbs().maxCoeff(), upper.cwiseAbs().maxCoeff(), extent_});
        const double span = (0.5 * upper - 0.5 * lower).maxCoeff();
        std::vector<int> order(size);
        std::iota(order.begin(), order.end(), 0);
        if (span > 0) {
            std::vector<std::uint32_t> keys(size);
            if (!indexColumns(lower, upper, span, input, keys)) {
                for (std::size_t i = 0; i < size; ++i) {
                    const Vec3 relative = (0.5 * input(i).center - 0.5 * lower) / span;
                    keys[i] = 0;
                    for (int axis = 0; axis < 3; ++axis) {
                        const double value = std::clamp(1024 * relative[axis], 0.0, 1023.0);
                        keys[i] |= spread(static_cast<std::uint32_t>(value)) << axis;
                    }
                }
            }
            std::vector<int> scratch(order.size());
            // 排列只改变遍历顺序。三趟直方图可在同一次连续读中完成。
            std::array<std::array<int, 1024>, 3> histogram{};
            for (const auto key : keys) {
                ++histogram[0][key & 1023u];
                ++histogram[1][(key >> 10) & 1023u];
                ++histogram[2][key >> 20];
            }
            for (int shift : {0, 10, 20}) {
                auto& offsets = histogram[shift / 10];
                const auto digit = [&](int id) { return (keys[id] >> shift) & 1023u; };
                int sum = 0;
                for (int& offset : offsets) {
                    const int count = offset;
                    offset = sum;
                    sum += count;
                }
                for (int id : order) {
                    scratch[offsets[digit(id)]++] = id;
                }
                order.swap(scratch);
            }
        }
        obstacles_.reserve(size);
        packets_.reserve(size / 8 + 1);
        nodes_.reserve(size / 4 + 1);
        build(input, order, 0, static_cast<int>(size));
    }

public:
    /** @brief 建立球集索引。 @param spheres 原始球，半径非负，允许空集。 */
    explicit ObstacleMap(const std::vector<Sphere>& spheres)
        : ObstacleMap(spheres.size(), 0, [&](std::size_t i) -> const Sphere& { return spheres[i]; }) {
    }

    /** @brief 建立球索引。 @param spheres 实体球集。 @return 独立只读地图。 */
    static ObstacleMap fromSpheres(const std::vector<Sphere>& spheres) {
        return ObstacleMap(spheres);
    }

    /** @brief 建立点索引。 @param points 原始点云。 @return 零半径实体地图。 */
    static ObstacleMap fromPoints(const std::vector<Vec3>& points) {
        return ObstacleMap(points.size(), 0, [&](std::size_t i) { return Sphere{points[i], 0}; });
    }

    /**
     * @brief 保留实心体素的轴对齐几何，允许任意中心位置和重复坐标。
     * @param centers 体素中心（米）。
     * @param resolution 统一边长（米）。
     * @return 原始实体地图，非法分辨率或坐标抛出输入异常。
     */
    static ObstacleMap fromOccupiedVoxels(const std::vector<Vec3>& centers, double resolution) {
        const double half = resolution * 0.5;
        if (!(half > 0) || !std::isfinite(half)) {
            throw std::invalid_argument("invalid voxel resolution");
        }
        const double radius = std::sqrt(3.0) * half;
        return ObstacleMap(centers.size(), half, [&](std::size_t i) { return Sphere{centers[i], radius}; });
    }

    /** @brief 取空间序实体。 @return 体素记录的半径为外接球半径，精查使用半边长。 */
    const std::vector<Sphere>& obstacles() const {
        return obstacles_;
    }

    /** @brief 给出点积误差的统一尺度。 @return 坐标绝对值与支撑半宽上界（米）。 */
    double coordinateScale() const {
        return scale_;
    }

    /** @brief 查询实体语义。 @return 体素半边长，球和点返回零。 */
    double voxelHalfWidth() const {
        return half_;
    }

    /**
     * @brief 对可能命中局部框的连续实体包调用访问器。
     * @param lower 世界下界（米）。
     * @param upper 世界上界（米）。
     * @param padding 额外净空（米）。
     * @param visit 访问器返回假时提前结束。
     * @param deadline 可选的本次时限。
     * @return 是否遍历至末尾。
     */
    template<class Visit>
    bool visitPackets(const Vec3& lower, const Vec3& upper, double padding, Visit visit,
                      detail::Deadline* deadline = nullptr) const {
        if (deadline) {
            deadline->check();
        }
        const double scale = std::max({scale_, lower.cwiseAbs().maxCoeff(), upper.cwiseAbs().maxCoeff(), padding});
        const double guard = 64 * std::numeric_limits<double>::epsilon() * scale;
        const Vec3 pad = Vec3::Constant(extent_ + padding + guard);
        const Vec3 lo = lower - pad;
        const Vec3 hi = upper + pad;
        for (int index = 0; index < static_cast<int>(nodes_.size());) {
            if (deadline) {
                deadline->obstacle();
            }
            const auto& node = nodes_[index];
            if ((node.box.lower.array() > hi.array()).any() || (node.box.upper.array() < lo.array()).any()) {
                index = node.next;
                continue;
            }
            if (node.leaf >= 0 && !visit(packets_[node.leaf], lo, hi)) {
                return false;
            }
            ++index;
        }
        return true;
    }

    /**
     * @brief 求到原始闭实体的截断欧氏距离。
     * @param point 世界点（米）。
     * @param limit 非负截断上限（米）。
     * @param deadline 可选的生成时限。
     * @return 最近距离与上限的较小值。
     */
    double nearestDistance(const Vec3& point, double limit, detail::Deadline* deadline = nullptr) const {
        return clearanceAbove(point, limit, 0, deadline);
    }

    /**
     * @brief 在净空不足以入选时提前结束探索。
     * @param point 世界视点（米）。
     * @param limit 距离截断上限（米）。
     * @param cutoff 提前退出阈值（米）。
     * @param deadline 本次时限。
     * @return 截断的最近距离；若已找到不超过阈值的实体，可提前返回零。
     */
    double clearanceAbove(const Vec3& point, double limit, double cutoff, detail::Deadline* deadline) const {
        if (deadline) {
            deadline->check();
        }
        if (!(limit >= 0) || !point.allFinite()) {
            throw std::invalid_argument("invalid distance query");
        }
        if (!columns_.empty() && limit <= 16 * half_ && limit > 1e-140 && limit < 1e140) {
            return columnDistance(point, limit, cutoff, deadline);
        }
        const double guard = 64 * std::numeric_limits<double>::epsilon() * std::max(scale_, point.cwiseAbs().maxCoeff());
        for (int index = 0; index < static_cast<int>(nodes_.size());) {
            if (deadline) {
                deadline->obstacle();
            }
            const auto& node = nodes_[index];
            if ((node.box.lower - point).cwiseMax(point - node.box.upper).maxCoeff() > limit + extent_ + guard) {
                index = node.next;
                continue;
            }
            if (node.leaf >= 0) {
                const auto& packet = packets_[node.leaf];
                for (int id = packet.begin; id < packet.end; ++id) {
                    const auto& obstacle = obstacles_[id];
                    Vec3 offset = point - obstacle.center;
                    if (half_ > 0) {
                        for (int axis = 0; axis < 3; ++axis) {
                            offset[axis] = voxelGap(point[axis], obstacle.center[axis]);
                        }
                    }
                    const double squared = offset.squaredNorm();
                    if (half_ > 0 && cutoff > 0 && squared <= cutoff * cutoff) {
                        return 0;
                    }
                    double distance = std::isnormal(squared) ? std::sqrt(squared) :
                                      std::hypot(offset.x(), offset.y(), offset.z());
                    if (half_ == 0 && obstacle.radius > 0) {
                        const double gap = distance - obstacle.radius;
                        if (!std::isfinite(gap) ||
                            std::abs(gap) <= 64 * std::numeric_limits<double>::epsilon() * obstacle.radius) {
                            const auto delta = (point.cast<long double>() - obstacle.center.cast<long double>()).eval();
                            const long double norm = std::hypot(delta.x(), delta.y(), delta.z());
                            distance = static_cast<double>(std::max(0.0L, norm - obstacle.radius));
                        } else {
                            distance = std::max(0.0, gap);
                        }
                    }
                    limit = std::min(limit, distance);
                }
            }
            ++index;
        }
        return limit;
    }

    /**
     * @brief 无分配检查闭段与膨胀实体是否分离，零长度按点处理。
     * @param a 世界起点（米）。
     * @param b 世界终点（米）。
     * @param padding 额外净空（米）。
     * @param deadline 可选的本次时限。
     * @return 净空严格大于要求时为真。
     */
    bool segmentFree(const Vec3& a, const Vec3& b, double padding, detail::Deadline* deadline = nullptr) const {
        if (!a.allFinite() || !b.allFinite() || !(padding >= 0) || !std::isfinite(padding)) {
            return false;
        }
        const Vec3 edge = b - a;
        const double squared = edge.squaredNorm();
        // 为三轴点积及断点处的差向量留足余量，极值或非零短段下溢时直接复核。
        const double safe_scale = std::sqrt(std::numeric_limits<double>::max()) / 8;
        const bool regular = std::isnormal(squared) || a == b;
        const auto check = [&](const Packet& packet, const Vec3& lo, const Vec3& hi) {
            for (int id = packet.begin; id < packet.end; ++id) {
                if (deadline) {
                    deadline->obstacle();
                }
                const auto& obstacle = obstacles_[id];
                const Vec3& center = obstacle.center;
                if ((center.array() < lo.array()).any() || (center.array() > hi.array()).any()) {
                    continue;
                }
                const Vec3 offset = center - a;
                const double reach = padding + (half_ > 0 ? 0 : obstacle.radius);
                const double scale = offset.cwiseAbs().maxCoeff() + edge.cwiseAbs().maxCoeff() + half_ + reach;
                const double error = 64 * std::numeric_limits<double>::epsilon() * scale;
                if (regular && scale < safe_scale) {
                    Vec3 separation = offset;
                    if (half_ > 0) {
                        separation = detail::voxelSeparation(offset, edge, half_);
                    } else if (squared > 0) {
                        const double projection = std::clamp(offset.dot(edge), 0.0, squared);
                        separation -= (projection / squared) * edge;
                    }
                    // 上面的尺度检查已排除平方溢出。极小距离仍交给缩放范数。
                    const double norm2 = separation.squaredNorm();
                    const double distance = std::isnormal(norm2) ? std::sqrt(norm2) :
                                            std::hypot(separation.x(), separation.y(), separation.z());
                    if (std::isfinite(distance) && distance > reach + error) {
                        continue;
                    }
                    if (distance < reach - error) {
                        return false;
                    }
                }
                if (!detail::preciseSegmentFree(a, b, obstacle, half_, padding)) {
                    return false;
                }
            }
            return true;
        };
        return visitPackets(a.cwiseMin(b), a.cwiseMax(b), padding, check, deadline);
    }
};

} // namespace SmoothUnion
