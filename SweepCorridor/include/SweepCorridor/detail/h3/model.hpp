// SPDX-License-Identifier: MIT
#pragma once
#include "../GeometryImpl.hpp"
#include "../ObstacleIndex.hpp"
#include "../ObstacleCover.hpp"
#include "../SupportPruning.hpp"
#include "block_tridiagonal.hpp"

namespace SweepCorridor::internal::h3 {
using cubic::Geometry;
using cubic::OptimizerMetrics;
using detail::SupportPlane;
using internal::GeometryOptions;
enum class SeparatorScale { Group, Span };

/** H3 内部求解参数；对外仅开放几何与资源选项。 */
struct OptimizerSettings {
    static constexpr double center_energy = 3e-5, shape_energy = 3e-5, offset_weight = .001;
    static constexpr double gradient_tolerance = 1e-7, area_weight = .1, progress_weight = .01;
    bool profile = false;
    int iterations = 7, corrector_iterations = 2, inflation_iterations = 2;
    int joint_jet_steps = 2;
    int joint_sweeps = 2;
    double bending_weight = 1.25;
    int end_nodes = 4, end_steps = 4;
    int refresh_rounds = 1;
    int cover_group_size = 8;
    bool coarse_start = true;
    bool intermediate_radius = true;
    double initial_radius_fraction = .6;
    int fine_iterations = 4;
    bool use_section_gain = true;
    bool pointwise_jacobian = true;
    double cap_volume_weight = .5;
    double smoothing_volume_tolerance = .005;
    bool share_cover_planes = true;
    double group_axis_limit = 2;
    SeparatorScale separator_scale = SeparatorScale::Group;
    // 对圆盘每点要求的中心雅可比保留比例。

    static constexpr double default_jacobian_margin = .15;
    double relative_jacobian_margin = default_jacobian_margin;
    double min_center_progress = .02;

    /**
     * @brief 将相对正则性要求转换为全局参数上的推进下界。
     * @param seed_length 有限种子弧长（米），正值启用推进要求。
     * @return 全局要求；非正种子长度不启用推进检查。
     */
    cubic::JacobianRequirement regularity(double seed_length) const {
        return {relative_jacobian_margin, pointwise_jacobian,
                pointwise_jacobian && seed_length > 0 ? min_center_progress * seed_length : 0};
    }

    bool refresh_shape = true;
    double refresh_fraction = .30;
    static constexpr double joint_multiplier = 2.4, end_multiplier = .8;

    /**
     * @brief 计算联合阶段的弯曲倍率。
     * @return 基准权重乘联合阶段系数。
     */
    double jointBending() const {
        return bending_weight * joint_multiplier;
    }

    /**
     * @brief 计算端部阶段的弯曲倍率。
     * @return 基准权重乘端部阶段系数。
     */
    double endBending() const {
        return bending_weight * end_multiplier;
    }

    /**
     * @brief 检查迭代预算、阶段依赖、权重与认证阈值。
     * @return 全部约束成立且回退权重有限时为真。
     */
    bool isValid() const {
        if (iterations < 1 || corrector_iterations < 0 || inflation_iterations < 1 || fine_iterations < 1 ||
            (coarse_start && inflation_iterations == std::numeric_limits<int>::max()) ||
            joint_jet_steps < 0 || joint_sweeps < 1 || refresh_rounds < 0 || end_steps < 0 ||
            end_nodes < 0 || cover_group_size < 1 || (refresh_rounds && !joint_jet_steps) ||
            (end_steps && !end_nodes)) {
            return false;
        }
        if (separator_scale != SeparatorScale::Group && separator_scale != SeparatorScale::Span) {
            return false;
        }
        return initial_radius_fraction > 0 && initial_radius_fraction <= 1 && refresh_fraction >= 0 &&
               refresh_fraction <= 1 && group_axis_limit > 0 && std::isfinite(group_axis_limit) &&
               bending_weight >= 0 && std::isfinite(2 * jointBending()) &&
               smoothing_volume_tolerance >= 0 && smoothing_volume_tolerance < 1 &&
               min_center_progress >= 0 && min_center_progress < 1 && cap_volume_weight >= 0 &&
               cap_volume_weight <= 1 && relative_jacobian_margin >= 1e-9 && relative_jacobian_margin < 1;
    }
};

using cubic::Clock;
using cubic::Deadline;
using cubic::StageTimer;

struct Model {
    struct Basis {
        std::vector<double> breaks;
        int count = 0;

        /**
         * @brief 计算节点左右半段宽度之和。
         * @param i 有效的零基节点编号。
         * @return 归一化积分权重；端点只计一侧。
         */
        double weight(int i) const {
            return .5 *
                   ((i ? breaks[i] - breaks[i - 1] : 0) + (i + 1 < count ? breaks[i + 1] - breaks[i] : 0));
        }
    } basis;

    struct Sample {
        double left, derivative, weight;
        V9 offset;
        Vec3 tangent;
    };

    std::vector<Vec3> reference;
    std::vector<Mat32> frames;
    // 全局膨胀只用六维节点；最后的联合阶段才分配法向分量。
    std::vector<Eigen::Vector2d> tilts;
    std::vector<V9> jets;
    std::vector<std::array<Sample, volumeRule.size()>> quadrature;
    Eigen::VectorXd x;
    mutable std::array<double, 2> anchor_parameters{{0., 1.}};

private:
    /**
     * @brief 沿折线弧长建立参考中心和右手平行移动标架。
     * @param seed 至少两点的有限世界折线（米）。
     * @param spacing 目标最大弧长间距（米），须为正。
     * @param smoothing 非负三角窗半宽（米），零表示不平滑切向。
     * @param breaks 覆盖零至一的严格递增节点，空时均匀剖分。
     * @return 未设半径和导数的模型；退化边、无效节点或容量溢出抛出异常。
     */
    static Model sampleSeed(const std::vector<Vec3>& seed, double spacing, double smoothing,
                            std::vector<double> breaks);

    /**
     * @brief 按给定节点分配世界参考、标架和状态存储。
     * @param knots 至少含两个端点的严格递增归一化节点。
     * @return 无返回值；使用前须初始化标架和共享导数。
     */
    explicit Model(std::vector<double> knots) : basis{std::move(knots), 0} {
        basis.count = static_cast<int>(basis.breaks.size());
        reference.resize(basis.count);
        frames.resize(basis.count);
        jets.resize(basis.count);
        x.setZero(stateOffset(basis.count));
    }

public:
    /**
     * @brief 原生构造弧长参数化的三次 Hermite 节点和自然共享导数。
     * @param seed 至少两点的有限世界折线（米）。
     * @param spacing 目标最大弧长间距（米），须为正。
     * @param radius 正且有限的半径（米）。
     * @param smoothing 非负三角窗半宽（米），零表示不平滑切向。
     * @param breaks 覆盖零至一的严格递增节点，空时均匀剖分。
     * @return 待覆盖认证的初始模型；非法种子、间距或节点抛出异常。
     */
    static Model fromSeed(const std::vector<Vec3>& seed, double spacing, double radius, double smoothing,
                          std::vector<double> breaks = {});
    /**
     * @brief 原生构造弧长参数化的三次 Hermite 节点和自然共享导数。
     * @param seed 至少两点的有限世界折线（米）。
     * @param spacing 目标最大弧长间距（米），须为正。
     * @param index 只读世界障碍索引，未预加机体净空。
     * @param bounds 有限且上下界有序的世界包围盒（米）。
     * @param options 已通过校验的几何及资源选项，长度以米计。
     * @param fraction 零到一之间的半径保留比例。
     * @return 待覆盖认证的初始模型；非法种子、间距或节点抛出异常。
     */
    static Model fromSeed(const std::vector<Vec3>& seed, double spacing, const ObstacleIndex& index,
                          const Bounds& bounds, const GeometryOptions& options, double fraction);
    /**
     * @brief 按当前节点值重解自然三次导数并更新求积缓存。
     * @return 无返回值；要求节点严格递增。
     */
    void resetJets();
    /**
     * @brief 按边界与障碍净空初始化圆截面并更新共享导数。
     * @param index 只读世界障碍索引，未预加机体净空。
     * @param bounds 有限且上下界有序的世界包围盒（米）。
     * @param options 已通过校验的几何及资源选项，长度以米计。
     * @param fraction 零到一之间的半径保留比例。
     * @return 无返回值；半径下限不代表可行，须另行认证。
     */
    void initializeRadii(const ObstacleIndex& index, const Bounds& bounds, const GeometryOptions& options,
                         double fraction);

    /**
     * @brief 求严格位于两个半径界限之间的初始化下限。
     * @param options 已通过校验的几何及资源选项，长度以米计。
     * @return 半径（米），配置须已通过校验。
     */
    static double initialFloor(const GeometryOptions& options) {
        return std::min(1.1 * options.min_radius,
                        options.min_radius + .5 * (options.max_radius - options.min_radius));
    }

    /**
     * @brief 将一个节点的局部截面设为各向同性圆盘。
     * @param node 有效的零基全局节点编号。
     * @param radius 正且有限的半径（米）。
     * @return 无返回值；批量修改后须重构共享导数。
     */
    void setRadius(int node, double radius) {
        x.segment<3>(stateOffset(node) + radiusXX) << radius, 0, radius;
    }

    /**
     * @brief 将初始圆截面向统一下限收缩并更新导数。
     * @param floor 严格高于最小半径的目标下限（米）。
     * @param fraction 零到一之间的半径保留比例。
     * @return 无返回值；仅用于尚未优化的各向同性截面。
     */
    void shrinkRadii(double floor, double fraction) {
        for (int node = 0; node < basis.count; ++node) {
            const double previous = x[stateOffset(node) + radiusXX];
            setRadius(node, floor + fraction * (previous - floor));
        }
        resetJets();
    }

    /**
     * @brief 分配节点存储，给定几何时用极分解恢复截面标架。
     * @param reference_geometry 具有非退化截面和共享一阶导数的世界几何。
     * @return 无返回值；已有几何必须非退化且一阶连续。
     */
    explicit Model(const Geometry& reference_geometry) : Model(reference_geometry.breaks) {
        for (int i = 0; i < basis.count; ++i) {
            const auto s = reference_geometry.section(basis.breaks[i]);
            reference[i] = s.center;
            const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> e(s.shape.transpose() * s.shape);
            const Eigen::Matrix2d root =
                e.eigenvectors() * e.eigenvalues().cwiseSqrt().asDiagonal() * e.eigenvectors().transpose();
            frames[i] = s.shape * root.inverse();
            x.segment<3>(stateOffset(i) + radiusXX) << root(0, 0), root(0, 1), root(1, 1);
            jets[i] = pack(s.first, s.shape_first);
        }
        cacheQuadrature();
    }

    /**
     * @brief 构造固定标架下节点状态到世界通道的雅可比。
     * @param i 有效的零基节点编号。
     * @return 九行六列的常量映射。
     */
    Map jacobian(int i) const {
        return worldMap(frames[i]);
    }

    /**
     * @brief 计算固定参考标架的正向单位法向，不随倾斜变量改变。
     * @param node 有效的零基节点编号。
     * @return 用于两个法向自由度的世界单位向量。
     */
    Vec3 referenceNormal(int node) const {
        const auto& frame = frames[node];
        return frame.col(0).cross(frame.col(1)).normalized();
    }

    /**
     * @brief 合成实际截面；六维全局阶段的法向增量恒为零。
     * @param values 按节点连续存放的六维状态（米）。
     * @param node 有效的零基节点编号。
     * @return 世界截面映射矩阵（米）。
     */
    Mat32 sectionAxes(const Eigen::VectorXd& values, int node) const {
        Mat32 axes = frames[node] * radiusMatrix(values.segment<stateSize>(stateOffset(node)));
        if (!tilts.empty()) {
            axes.noalias() += referenceNormal(node) * tilts[node].transpose();
        }
        return axes;
    }

    /**
     * @brief 合成参考中心、偏移和截面两列轴向量。
     * @param values 按节点连续存放的六维状态（米）。
     * @param i 有效的零基节点编号。
     * @return 世界坐标下九维控制圆盘（米）。
     */
    V9 node(const Eigen::VectorXd& values, int i) const {
        return pack(reference[i] + values.segment<3>(stateOffset(i)), sectionAxes(values, i));
    }

    /**
     * @brief 计算固定共享导数下节点方向的世界变化。
     * @param values 按节点连续存放的六维状态增量（米）。
     * @param i 有效的零基节点编号。
     * @return 九维世界增量（米），不含参考中心。
     */
    V9 nodeDirection(const Eigen::VectorXd& values, int i) const {
        return pack(values.segment<3>(stateOffset(i)),
                    frames[i] * radiusMatrix(values.segment<stateSize>(stateOffset(i))));
    }

    /**
     * @brief 提取单段由共享导数贡献的控制圆盘偏置。
     * @param i 有效的零基节点编号。
     * @return 四个世界偏置（米），两端为零。
     */
    cubic::Curve<3, V9> offsets(int i) const {
        const double h = (basis.breaks[i + 1] - basis.breaks[i]) / 3;
        return {V9::Zero(), V9(h * jets[i]), V9(-h * jets[i + 1]), V9::Zero()};
    }

    /**
     * @brief 从节点值和共享导数构建单段 Bézier 表示。
     * @param values 按节点连续存放的六维状态（米）。
     * @param span 有效的零基片段编号。
     * @return 四个世界控制圆盘（米）。
     */
    cubic::Curve<3, V9> curve(const Eigen::VectorXd& values, int span) const {
        const V9 left = node(values, span), right = node(values, span + 1);
        const double h = (basis.breaks[span + 1] - basis.breaks[span]) / 3;
        return {left, V9(left + h * jets[span]), V9(right - h * jets[span + 1]), right};
    }

    /**
     * @brief 导出分段三次世界几何，不执行可行性检查。
     * @param values 按节点连续存放的六维状态（米）。
     * @return 保持节点及共享一阶导数的几何副本。
     */
    Geometry geometry(const Eigen::VectorXd& values) const {
        Geometry g;
        g.breaks = basis.breaks;
        g.controls.resize(4 * (basis.count - 1));
        V9 left = node(values, 0);
        for (int i = 0; i < basis.count - 1; ++i) {
            const V9 right = node(values, i + 1);
            const double h = (basis.breaks[i + 1] - basis.breaks[i]) / 3;
            g.controls[4 * i] = left;
            g.controls[4 * i + 1] = left + h * jets[i];
            g.controls[4 * i + 2] = right - h * jets[i + 1];
            g.controls[4 * i + 3] = right;
            left = right;
        }
        return g;
    }

    /**
     * @brief 导出分段三次世界几何，不执行可行性检查。
     * @return 保持节点及共享一阶导数的几何副本。
     */
    Geometry geometry() const {
        return geometry(x);
    }

    /**
     * @brief 在非空模型上求截面及关于全局参数的导数。
     * @param values 按节点连续存放的六维状态（米）。
     * @param u 有限的全局归一化参数，范围为零到一。
     * @param[out] span 参数所在片段的编号。
     * @param[out] weights 当前片段左右节点值的插值权重。
     * @return 世界截面（米），内节点取右段，末端取左段。
     */
    Section section(const Eigen::VectorXd& values, double u, int& span, Eigen::Vector2d& weights) const {
        span = std::min(
            basis.count - 2,
            int(std::upper_bound(basis.breaks.begin(), basis.breaks.end(), u) - basis.breaks.begin()) - 1);
        const double width = basis.breaks[span + 1] - basis.breaks[span];
        const auto basis_weights = hermite((u - basis.breaks[span]) / width, width);
        weights = basis_weights.value.head<2>();
        const Curve<3, V9> data{node(values, span), node(values, span + 1), jets[span], jets[span + 1]};
        const V9 y = applyWeights(data, basis_weights.value);
        const V9 dy = applyWeights(data, basis_weights.first);
        const V9 ddy = applyWeights(data, basis_weights.second);
        return {y.head<3>(), dy.head<3>(), ddy.head<3>(), shape(y), shape(dy), shape(ddy)};
    }

    /**
     * @brief 缓存体积求积点处仅依赖共享导数的项。
     * @return 无返回值；局部更新前须已分配全段缓存。
     */
    void cacheQuadrature() {
        quadrature.resize(basis.count - 1);
        cacheQuadrature(0, basis.count - 1);
    }

    /**
     * @brief 缓存体积求积点处仅依赖共享导数的项。
     * @param begin 区间起始索引（含）。
     * @param end 右开区间末端索引。
     * @return 无返回值；局部更新前须已分配全段缓存。
     */
    void cacheQuadrature(int begin, int end) {
        for (int i = begin; i < end; ++i) {
            const double h = basis.breaks[i + 1] - basis.breaks[i];
            for (size_t index = 0; index < volumeRule.size(); ++index) {
                const auto& point = volumeRule[index];
                const auto weights = hermite(point.position, h);
                auto& sample = quadrature[i][index];
                sample.left = weights.value[0];
                sample.derivative = weights.first[0];
                sample.weight = std::acos(-1.) * h * point.weight;
                sample.offset = weights.value[2] * jets[i] + weights.value[3] * jets[i + 1];
                sample.tangent =
                    weights.first[2] * jets[i].head<3>() + weights.first[3] * jets[i + 1].head<3>();
            }
        }
    }
};

/**
 * @brief 对九个世界通道共用一次三对角消元求自然三次导数。
 * @param m 节点与共享导数一致的世界几何模型。
 * @return 每节点关于全局归一化参数的一阶导数（米）。
 */
inline std::vector<V9> naturalJets(const Model& m) {
    const int n = m.basis.count;
    std::vector<V9> y(n), z(n, V9::Zero()), d(n);
    std::vector<double> upper(n, 0);
    for (int i = 0; i < n; ++i) {
        y[i] = m.node(m.x, i);
    }
    for (int i = 1; i < n - 1; ++i) {
        const double a = m.basis.breaks[i] - m.basis.breaks[i - 1],
                     b = m.basis.breaks[i + 1] - m.basis.breaks[i];
        const double diagonal = 2 * (a + b) - a * upper[i - 1];
        upper[i] = b / diagonal;
        z[i] = (6 * ((y[i + 1] - y[i]) / b - (y[i] - y[i - 1]) / a) - a * z[i - 1]) / diagonal;
    }

    // 回代得到节点二阶导，再恢复两侧共用的一阶导数。

    for (int i = n - 2; i > 0; --i) {
        z[i] -= upper[i] * z[i + 1];
    }
    for (int i = 0; i < n - 1; ++i) {
        const double h = m.basis.breaks[i + 1] - m.basis.breaks[i];
        d[i] = (y[i + 1] - y[i]) / h - h * (2 * z[i] + z[i + 1]) / 6;
    }
    const double h = m.basis.breaks[n - 1] - m.basis.breaks[n - 2];
    d[n - 1] = (y[n - 1] - y[n - 2]) / h + h * (z[n - 2] + 2 * z[n - 1]) / 6;
    return d;
}

struct SeedArc {
    const std::vector<Vec3>& seed;
    std::vector<double> arc;
    std::vector<Vec3> moment;

    struct Reversal {
        size_t corner;
        double radius;
        Vec3 along;
    };
    std::vector<Reversal> reversals;

    struct Moment {
        Vec3 displacement, weighted;
    };

    /**
     * @brief 预计算折线的累积弧长和切线一阶矩。
     * @param points 至少含两个点且相邻点不同的世界折线（米）。
     * @return 无返回值；零长边或非有限弧长抛出输入异常。
     */
    explicit SeedArc(const std::vector<Vec3>& points)
        : seed(points), arc(seed.size(), 0), moment(seed.size(), Vec3::Zero()) {
        // 弧长与一阶矩的前缀和用于精确积分三角窗。

        for (size_t index = 1; index < seed.size(); ++index) {
            const Vec3 edge = seed[index] - seed[index - 1];
            arc[index] = arc[index - 1] + edge.norm();
            if (!(arc[index] > arc[index - 1]) || !std::isfinite(arc[index])) {
                throw std::invalid_argument("invalid Hermite seed edge");
            }
            moment[index] = moment[index - 1] + .5 * (arc[index] + arc[index - 1]) * edge;
        }
        constexpr double tolerance2 = 1e-10 * 1e-10;
        for (size_t corner = 1; corner + 1 < seed.size(); ++corner) {
            const Vec3 incoming = seed[corner] - seed[corner - 1];
            const Vec3 outgoing = seed[corner + 1] - seed[corner];
            if (incoming.dot(outgoing) >= 0) {
                continue;
            }
            const Vec3 along = incoming.normalized(), next = outgoing.normalized();
            if ((along + next).squaredNorm() > tolerance2) {
                continue;
            }
            size_t first = corner - 1, last = corner + 1;
            while (first &&
                   ((seed[first] - seed[first - 1]).normalized() - along).squaredNorm() <= tolerance2) {
                --first;
            }
            while (last + 1 < seed.size() &&
                   ((seed[last + 1] - seed[last]).normalized() - next).squaredNorm() <= tolerance2) {
                ++last;
            }
            const double radius = .5 * std::min(arc[corner] - arc[first], arc[last] - arc[corner]);
            reversals.push_back({corner, radius, along});
        }
    }

    /**
     * @brief 按世界弧长查找所在折线边。
     * @param distance 自起点累计的折线弧长（米）。
     * @return 从零开始的边号，端点夹到有效范围。
     */
    int segment(double distance) const {
        const auto right = std::upper_bound(arc.begin(), arc.end(), distance);
        return std::clamp(int(right - arc.begin()) - 1, 0, int(seed.size()) - 2);
    }

    /**
     * @brief 求起点至指定弧长的切线积分及一阶矩。
     * @param distance 自起点累计的折线弧长（米）。
     * @return 截断到路径范围的位移（米）和加权位移（平方米）。
     */
    Moment integral(double distance) const {
        distance = std::clamp(distance, 0., arc.back());
        const int edge = segment(distance);
        const Vec3 displacement =
            (distance - arc[edge]) / (arc[edge + 1] - arc[edge]) * (seed[edge + 1] - seed[edge]);
        return Moment{seed[edge] - seed[0] + displacement,
                      moment[edge] + .5 * (distance + arc[edge]) * displacement};
    }

    /**
     * @brief 按三角窗平均折线切线。
     * @param distance 自起点累计的折线弧长（米）。
     * @param edge 当前弧长所在的有效边号。
     * @param smoothing 非负三角窗半宽（米），零表示不平滑切向。
     * @return 世界单位切向；零窗口或严重折返时回退至所在边方向。
     */
    Vec3 smoothTangent(double distance, int edge, double smoothing) const {
        Vec3 tangent = (seed[edge + 1] - seed[edge]).normalized();
        if (smoothing > 0) {
            const auto left = integral(distance - smoothing);
            const auto center = integral(distance);
            const auto right = integral(distance + smoothing);
            const Vec3 average = (1 - distance / smoothing) * (center.displacement - left.displacement) +
                                 (center.weighted - left.weighted) / smoothing +
                                 (1 + distance / smoothing) * (right.displacement - center.displacement) -
                                 (right.weighted - center.weighted) / smoothing;
            if (average.dot(tangent) > .15 * average.norm()) {
                tangent = average.normalized();
            }
        }
        return tangent;
    }

    /**
     * @brief 给反平行折返生成局部正则初猜；不改种子、弧长或查询域。
     * @param distance 当前节点的原折线弧长（米）。
     * @param reach 正的平滑半窗上限（米）。
     * @param[in,out] center 原参考中心；仅在折返窗内替换（米）。
     * @param[in,out] tangent 原单位切向；替换时与绕行曲线同向。
     * @return 无返回值；离散化及自然导数重建后仍须通过完整认证。
     */
    void roundReversal(double distance, double reach, Vec3& center, Vec3& tangent) const {
        const auto reversal = std::lower_bound(reversals.begin(), reversals.end(), distance,
                                               [&](const Reversal& turn, double position) {
                                                   return arc[turn.corner] + turn.radius < position;
                                               });
        if (reversal == reversals.end()) {
            return;
        }
        const size_t corner = reversal->corner;
        const double window = std::min(reach, reversal->radius);
        const double offset = distance - arc[corner];
        if (std::abs(offset) >= window) {
            return;
        }
        const Vec3& along = reversal->along;

        // 轴向偶多项式在两端接回原边，横向奇多项式在窗心给出非零速度。

        const Vec3 lateral = along.unitOrthogonal();
        const double parameter = offset / window;
        const double squared = parameter * parameter;
        const double axial = (3 + 6 * squared - squared * squared) / 8;
        const double side = parameter * (1 - squared) * (1 - squared);
        const double axialRate = parameter * (3 - squared) / 2;
        const double sideRate = (1 - squared) * (1 - 5 * squared);
        center = seed[corner] + window * (side * lateral - axial * along);
        tangent = (sideRate * lateral - axialRate * along).normalized();
    }
};

/**
 * @brief 沿折线弧长建立参考中心和右手平行移动标架。
 * @param seed 至少两点的有限世界折线（米）。
 * @param spacing 目标最大弧长间距（米），须为正。
 * @param smoothing 非负三角窗半宽（米），零表示不平滑切向。
 * @param breaks 覆盖零至一的严格递增节点，空时均匀剖分。
 * @return 未设半径和导数的模型；退化边、无效节点或容量溢出抛出异常。
 */
inline Model Model::sampleSeed(const std::vector<Vec3>& seed, double spacing, double smoothing,
                               std::vector<double> breaks) {
    if (seed.size() < 2 || !(spacing > 0) || !std::isfinite(spacing) || !(smoothing >= 0) ||
        !std::isfinite(smoothing)) {
        throw std::invalid_argument("invalid Hermite seed parameters");
    }

    // 均匀弧长参数化，显式节点仍需覆盖完整区间。

    const SeedArc path(seed);
    const double length = path.arc.back();
    constexpr int maxNodes = std::numeric_limits<int>::max() / stateSize;
    if (breaks.empty()) {
        if (length / spacing > maxNodes - 1) {
            throw std::length_error("Hermite grid overflow");
        }
        const int segments = std::max(1, int(std::ceil(length / spacing)));
        breaks.reserve(segments + 1);
        for (int index = 0; index <= segments; ++index) {
            breaks.push_back(double(index) / segments);
        }
    }
    if (breaks.front() != 0 || breaks.back() != 1 || breaks.size() > maxNodes ||
        std::adjacent_find(breaks.begin(), breaks.end(), [](double left, double right) {
            const double width = right - left;
            return !(width > 0) || !std::isfinite(12 / (width * width));
        }) != breaks.end()) {
        throw std::invalid_argument("invalid Hermite knots");
    }
    Model out(std::move(breaks));
    // 先消除反平行尖点的零速，再逐节点平行移动右手标架。

    const double reversalReach = 2 * std::max(spacing, smoothing);
    Vec3 previous = Vec3::Zero();
    Vec3 axis = Vec3::Zero();
    for (int node = 0; node < out.basis.count; ++node) {
        const double distance = length * out.basis.breaks[node];
        const int edge = path.segment(distance);
        if (node == 0) {
            out.reference[node] = seed.front();
        } else if (node == out.basis.count - 1) {
            out.reference[node] = seed.back();
        } else {
            const double fraction = (distance - path.arc[edge]) / (path.arc[edge + 1] - path.arc[edge]);
            out.reference[node] = seed[edge] + fraction * (seed[edge + 1] - seed[edge]);
        }
        Vec3 tangent = path.smoothTangent(distance, edge, smoothing);
        path.roundReversal(distance, reversalReach, out.reference[node], tangent);
        if (!node) {
            axis = tangent.unitOrthogonal();
        } else {
            const Vec3 transported = Eigen::Quaterniond::FromTwoVectors(previous, tangent) * axis;
            const Vec3 projected = transported - tangent * tangent.dot(transported);
            axis = projected.normalized();
        }
        out.frames[node].col(0) = axis;
        out.frames[node].col(1) = tangent.cross(axis);
        previous = tangent;
    }

    // 保留端点，按相邻弧长插值消除折角尖峰，直线段不发生漂移。

    const auto centers = out.reference;
    for (int node = 1; node + 1 < out.basis.count; ++node) {
        const auto& knots = out.basis.breaks;
        const double fraction = (knots[node] - knots[node - 1]) / (knots[node + 1] - knots[node - 1]);
        const Vec3 chord = (1 - fraction) * centers[node - 1] + fraction * centers[node + 1];
        out.reference[node] += (chord - centers[node]) / 3;
    }
    return out;
}

/**
 * @brief 原生构造弧长参数化的三次 Hermite 节点和自然共享导数。
 * @param seed 至少两点的有限世界折线（米）。
 * @param spacing 目标最大弧长间距（米），须为正。
 * @param radius 正且有限的半径（米）。
 * @param smoothing 非负三角窗半宽（米），零表示不平滑切向。
 * @param breaks 覆盖零至一的严格递增节点，空时均匀剖分。
 * @return 待覆盖认证的初始模型；非法种子、间距或节点抛出异常。
 */
inline Model Model::fromSeed(const std::vector<Vec3>& seed, double spacing, double radius, double smoothing,
                             std::vector<double> breaks) {
    if (!(radius > 0) || !std::isfinite(radius)) {
        throw std::invalid_argument("invalid Hermite radius");
    }
    Model model = sampleSeed(seed, spacing, smoothing, std::move(breaks));
    for (int node = 0; node < model.basis.count; ++node) {
        model.setRadius(node, radius);
    }
    model.resetJets();
    return model;
}

/**
 * @brief 按当前节点值重解自然三次导数并更新求积缓存。
 * @return 无返回值；要求节点严格递增。
 */
inline void Model::resetJets() {
    jets = naturalJets(*this);
    cacheQuadrature();
}

/**
 * @brief 原生构造弧长参数化的三次 Hermite 节点和自然共享导数。
 * @param seed 至少两点的有限世界折线（米）。
 * @param spacing 目标最大弧长间距（米），须为正。
 * @param index 只读世界障碍索引，未预加机体净空。
 * @param bounds 有限且上下界有序的世界包围盒（米）。
 * @param options 已通过校验的几何及资源选项，长度以米计。
 * @param fraction 零到一之间的半径保留比例。
 * @return 待覆盖认证的初始模型；非法种子、间距或节点抛出异常。
 */
inline Model Model::fromSeed(const std::vector<Vec3>& seed, double spacing, const ObstacleIndex& index,
                             const Bounds& bounds, const GeometryOptions& options, double fraction) {
    Model model = sampleSeed(seed, spacing, options.frame_smoothing, {});
    model.initializeRadii(index, bounds, options, fraction);
    return model;
}

/**
 * @brief 按边界与障碍净空初始化圆截面并更新共享导数。
 * @param index 只读世界障碍索引，未预加机体净空。
 * @param bounds 有限且上下界有序的世界包围盒（米）。
 * @param options 已通过校验的几何及资源选项，长度以米计。
 * @param fraction 零到一之间的半径保留比例。
 * @return 无返回值；半径下限不代表可行，须另行认证。
 */
inline void Model::initializeRadii(const ObstacleIndex& index, const Bounds& bounds,
                                   const GeometryOptions& options, double fraction) {
    const double pad = options.robot_radius + options.safety_margin + options.certificate_margin;
    for (int node = 0; node < basis.count; ++node) {
        const auto& center = reference[node];
        double radius =
            std::min({options.local_range, .9 * options.max_radius,
                      (center - bounds.lower).minCoeff() - pad, (bounds.upper - center).minCoeff() - pad});

        // 查询半径要加回净空，以免漏掉可能收紧半径的障碍。

        const double reach = radius + pad;
        if (reach > 0) {
            const double distance = index.nearestDistance(center, reach);
            if (distance < reach) {
                radius = std::min(radius, distance - pad);
            }
        }

        setRadius(node, std::max(initialFloor(options), fraction * radius));
    }
    resetJets();
}

struct Energy {
    BlockTridiagonal quadratic;
    Eigen::VectorXd linear;

    /**
     * @brief 按物理弧长装配固定共享导数下的弯曲和位移二次型。
     * @param m 节点与共享导数一致的世界几何模型。
     * @param length 正的世界种子折线总弧长（米）。
     * @param settings 已校验的优化配置。
     * @return 无返回值；导数、布局或权重变化后必须重建。
     */
    Energy(const Model& m, double length, const OptimizerSettings& settings)
        : quadratic(m.x.size()), linear(Eigen::VectorXd::Zero(m.x.size())) {
        for (int i = 0; i < m.basis.count - 1; ++i) {
            const double h = m.basis.breaks[i + 1] - m.basis.breaks[i];
            for (const auto& point : bendingRule) {
                const BendingKernel kernel(point, h, length, settings.bending_weight);
                const auto& second = kernel.nodal;
                const double d = second[1];
                Eigen::Matrix<double, 9, 12> a;
                a.leftCols<stateSize>() = -d * m.jacobian(i);
                a.rightCols<stateSize>() = d * m.jacobian(i + 1);
                V9 b = second[2] * m.jets[i] + second[3] * m.jets[i + 1];
                b.head<3>() += d * (m.reference[i + 1] - m.reference[i]);

                // 将物理尺度分摊到平方项，再构造相邻节点的对称块。

                const double factor = .5 * kernel.curvature;
                const double wc = std::sqrt(factor * settings.center_energy),
                             wm = std::sqrt(factor * settings.shape_energy);
                a.topRows<3>() *= wc;
                a.bottomRows<shapeSize>() *= wm;
                b.head<3>() *= wc;
                b.tail<shapeSize>() *= wm;
                const Eigen::Matrix<double, 12, 12> gram = 2 * a.transpose() * a;
                linear.segment<pairSize>(stateOffset(i)).noalias() += 2 * a.transpose() * b;
                quadratic.diagonal[i] += gram.topLeftCorner<6, 6>();
                quadratic.diagonal[i + 1] += gram.bottomRightCorner<6, 6>();
                quadratic.lower[i] += gram.bottomLeftCorner<6, 6>();
            }
        }
        for (int i = 0; i < m.basis.count; ++i) {
            quadratic.diagonal[i].diagonal().head<3>().array() +=
                2 * settings.offset_weight * m.basis.weight(i);
        }
    }
};

/**
 * @brief 用五点高斯公式积分分段有向体积。
 * @param m 节点与共享导数一致的世界几何模型。
 * @param x 按节点连续存放的六维状态（米）。
 * @param[out] gradient 目标对当前变量的梯度，空指针表示不计算。
 * @return 世界扫掠体积（立方米），重叠部分可能重复计入。
 */
inline double sweptVolume(const Model& m, const Eigen::VectorXd& x, Eigen::VectorXd* gradient = nullptr) {
    if (gradient) {
        gradient->setZero(x.size());
    }
    double volume = 0;
    V9 left = m.node(x, 0);
    for (int i = 0; i < m.basis.count - 1; ++i) {
        const V9 right = m.node(x, i + 1);
        V9 gl = V9::Zero(), gr = V9::Zero();
        for (const auto& s : m.quadrature[i]) {
            const V9 y = s.left * left + (1 - s.left) * right + s.offset;
            const Vec3 tangent = s.derivative * (left.head<3>() - right.head<3>()) + s.tangent;
            const Mat32 a = shape(y);
            const Vec3 n = a.col(0).cross(a.col(1));
            volume += s.weight * n.dot(tangent);
            if (gradient) {
                Mat32 mg;
                mg.col(0) = a.col(1).cross(tangent);
                mg.col(1) = tangent.cross(a.col(0));
                const V9 g = pack(Vec3::Zero(), mg);
                gl += s.weight * s.left * g;
                gr += s.weight * (1 - s.left) * g;
                gl.head<3>() += s.weight * s.derivative * n;
                gr.head<3>() -= s.weight * s.derivative * n;
            }
        }
        if (gradient) {
            gradient->segment<stateSize>(stateOffset(i)).noalias() += m.jacobian(i).transpose() * gl;
            gradient->segment<stateSize>(stateOffset(i + 1)).noalias() +=
                m.jacobian(i + 1).transpose() * gr;
        }
        left = right;
    }
    return volume;
}

/**
 * @brief 展开固定共享导数下沿搜索方向的体积变化。
 * @param m 节点与共享导数一致的世界几何模型。
 * @param x 按节点连续存放的六维状态（米）。
 * @param direction 与节点状态同维的搜索方向（米）。
 * @return 依次为一次至三次系数（立方米），不含常数项。
 */
inline Vec3 volumeLine(const Model& m, const Eigen::VectorXd& x, const Eigen::VectorXd& direction) {
    Vec3 out = Vec3::Zero();
    V9 left = m.node(x, 0), dl = m.nodeDirection(direction, 0);
    for (int i = 0; i < m.basis.count - 1; ++i) {

        // 节点及搜索方向在相邻两段之间滚动复用。

        const V9 right = m.node(x, i + 1), dr = m.nodeDirection(direction, i + 1);
        for (const auto& s : m.quadrature[i]) {
            const Mat32 a = shape(s.left * left + (1 - s.left) * right + s.offset),
                        d = shape(s.left * dl + (1 - s.left) * dr);
            const Vec3 tangent = s.derivative * (left.head<3>() - right.head<3>()) + s.tangent;
            const Vec3 dt = s.derivative * (dl.head<3>() - dr.head<3>());
            const Vec3 n = a.col(0).cross(a.col(1)),
                       dn = d.col(0).cross(a.col(1)) + a.col(0).cross(d.col(1)),
                       dd = d.col(0).cross(d.col(1));
            out += s.weight * Vec3(n.dot(dt) + dn.dot(tangent), dn.dot(dt) + dd.dot(tangent), dd.dot(dt));
        }
        left = right;
        dl = dr;
    }
    return out;
}
} // namespace SweepCorridor::internal::h3
