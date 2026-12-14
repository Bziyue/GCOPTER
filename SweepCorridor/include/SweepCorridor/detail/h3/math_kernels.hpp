#pragma once
#include "../GeometryData.hpp"
#include <cmath>
#include <limits>

namespace SweepCorridor::internal::h3 {
using cubic::Curve;
using cubic::pack;
using cubic::shape;
using cubic::V9;
inline constexpr int stateSize = 6, worldSize = 9, spatialSize = 3;
inline constexpr int shapeSize = worldSize - spatialSize;
inline constexpr int tiltSize = 2, jointNodeSize = stateSize + tiltSize;
inline constexpr int pairSize = 2 * stateSize, jointSize = jointNodeSize + worldSize;
inline constexpr int radiusXX = 3, radiusXY = 4, radiusYY = 5;
inline constexpr int worldAxisU = 3, worldAxisV = 6, centerJet = 3;
inline constexpr double boundaryFraction = .99;
using State = Eigen::Matrix<double, stateSize, 1>;
using Block = Eigen::Matrix<double, stateSize, stateSize>;
using Map = Eigen::Matrix<double, worldSize, stateSize>;
using JointNode = Eigen::Matrix<double, jointNodeSize, 1>;
using JointMap = Eigen::Matrix<double, worldSize, jointNodeSize>;
using JointVector = Eigen::Matrix<double, jointSize, 1>;
using JointMatrix = Eigen::Matrix<double, jointSize, jointSize>;

/**
 * @brief 在实际世界标架中用两个二阶正定判据核实半轴界。
 * @param axes 含法向倾斜的两列半轴映射（米）。
 * @param options 已校验的半径上下界（米）。
 * @return 两个奇异值严格在界内才为真；舍入不确定时拒绝。
 */
inline bool validSemiAxes(const Mat32& axes, const GeometryOptions& options) {
    constexpr double roundoff = 64 * std::numeric_limits<double>::epsilon();
    const Eigen::Matrix2d gram = axes.transpose() * axes;
    const double guard = roundoff * gram.trace();
    const double minimum = options.min_radius * options.min_radius + guard;
    const double maximum = options.max_radius * options.max_radius - guard;
    const auto positive = [](const Eigen::Matrix2d& matrix) {
        return matrix(0, 0) > 0 && matrix.determinant() > 0;
    };
    return positive(gram - minimum * Eigen::Matrix2d::Identity()) &&
           positive(maximum * Eigen::Matrix2d::Identity() - gram);
}

/** @brief 定位连续节点状态中的中心首分量。
 * @param node 从零开始的有效节点编号。
 * @return 以标量计的偏移，不检查数组边界。
 */
inline constexpr int stateOffset(int node) {
    return stateSize * node;
}

/** @brief 提取局部正交标架中的对称截面矩阵。
 * @param state 六维节点状态，按中心偏移和 xx、xy、yy 排列（米）。
 * @return 对称矩阵（米），不检查正定性。
 */
inline Eigen::Matrix2d radiusMatrix(const State& state) {
    Eigen::Matrix2d result;
    result << state[radiusXX], state[radiusXY], state[radiusXY], state[radiusYY];
    return result;
}

/** @brief 构造六维状态到世界几何通道的线性映射。
 * @param frame 已乘形状插值权重的世界标架。
 * @param center_weight 中心插值权重，无量纲。
 * @return 九行六列的雅可比矩阵。
 */
inline Map worldMap(const Mat32& frame, double center_weight = 1) {
    Map result = Map::Zero();
    result.topLeftCorner<3, 3>().diagonal().setConstant(center_weight);
    result.block<3, 1>(worldAxisU, radiusXX) = frame.col(0);
    result.block<3, 1>(worldAxisU, radiusXY) = frame.col(1);
    result.block<3, 1>(worldAxisV, radiusXY) = frame.col(0);
    result.block<3, 1>(worldAxisV, radiusYY) = frame.col(1);
    return result;
}

using M9 = Eigen::Matrix<double, worldSize, worldSize>;

/**
 * @brief 计算 HJ，按中心与对称半径三列分别展开，省略标架映射中的零块。
 * @param curvature 世界控制圆盘的九维曲率。
 * @param frame 已含形状权重的截面标架。
 * @param center_weight 中心插值权重。
 * @return 九行六列乘积，不要求标架正交。
 */
inline Map projectColumns(const M9& curvature, const Mat32& frame, double center_weight) {
    Map product;
    product.leftCols<3>() = center_weight * curvature.leftCols<3>();
    product.rightCols<3>().setZero();
    for (int axis = 0; axis < spatialSize; ++axis) {
        product.col(radiusXX) += curvature.col(worldAxisU + axis) * frame(axis, 0);
        product.col(radiusXY) += curvature.col(worldAxisU + axis) * frame(axis, 1);
        product.col(radiusYY) += curvature.col(worldAxisV + axis) * frame(axis, 1);
    }
    for (int axis = 0; axis < spatialSize; ++axis) {
        product.col(radiusXY) += curvature.col(worldAxisV + axis) * frame(axis, 0);
    }
    return product;
}

/**
 * @brief 计算 JᵀP；交叉块的左右标架可以不同。
 * @tparam Nested 是否对应原先不显式存储右乘结果的嵌套乘积。
 * @param frame 已含形状权重的左标架。
 * @param center_weight 左节点中心权重。
 * @param product 右侧映射的九行六列乘积。
 * @return 六维节点块，非对角块不作对称化。
 */
template <bool Nested = false>
inline Block projectRows(const Mat32& frame, double center_weight, const Map& product) {
    Block block;
    block.topRows<3>() = center_weight * product.topRows<3>();
    for (int col = 0; col < stateSize; ++col) {
        const auto first = product.col(col).segment<3>(worldAxisU);
        const auto second = product.col(col).tail<3>();
        const Vec3 xx = frame.col(0).cwiseProduct(first);
        const Vec3 yy = frame.col(1).cwiseProduct(second);
        const Vec3 left = frame.col(1).cwiseProduct(first);
        const Vec3 right = frame.col(0).cwiseProduct(second);
        // 保留稠密乘积的四列分组累加次序，减少近活动约束对舍入误差的放大。

        constexpr int packet_columns = 4;
        block(radiusXX, col) = Nested && col >= packet_columns ? xx[1] + (xx[0] + xx[2])
                                                               : xx[0] + xx[1] + xx[2];
        block(radiusYY, col) = yy[0] + yy[1] + yy[2];
        block(radiusXY, col) = !Nested && col < packet_columns
            ? (left[1] + right[0]) + (left[0] + left[2] + right[1]) + right[2]
            : left[0] + left[1] + left[2] + right[0] + right[1] + right[2];
    }
    return block;
}

struct GaussPoint {
    double position, weight;
};

inline constexpr std::array<GaussPoint, 5> volumeRule{{{.046910077030668, .118463442528095},
                                                       {.230765344947158, .239314335249683},
                                                       {.5, .284444444444444},
                                                       {.769234655052842, .239314335249683},
                                                       {.953089922969332, .118463442528095}}};
inline constexpr std::array<GaussPoint, 2> bendingRule{
    {{.21132486540518713, .5}, {.78867513459481287, .5}}};

struct CubicWeights {
    Eigen::Vector4d value, first, second;
};

/** @brief 计算三次 Bernstein 基及对全局参数的前两阶导数。
 * @param position 段内参数，范围 [0,1]。
 * @param width 正的归一化段宽，取 1 时返回段内导数。
 * @return 按四个控制点排列的权重；调用方保证段宽合法。
 */
inline CubicWeights bernstein(double position, double width) {
    const double rest = 1 - position;
    CubicWeights basis;
    basis.value << rest * rest * rest, 3 * rest * rest * position, 3 * rest * position * position,
        position * position * position;
    basis.first << -3 * rest * rest, 3 * rest * (1 - 3 * position), 3 * position * (2 - 3 * position),
        3 * position * position;
    basis.second << 6 * rest, 18 * position - 12, 6 - 18 * position, 6 * position;
    basis.first /= width;
    basis.second /= width * width;
    return basis;
}

/** @brief 由控制点权重回传两端节点值和共享导数的权重。
 * @param weights 四个 Bernstein 权重或其导数。
 * @param width 正的全局参数段宽。
 * @return 依次为左值、右值、左导数、右导数系数。
 */
inline Eigen::Vector4d hermiteWeights(const Eigen::Vector4d& weights, double width) {
    return {weights[0] + weights[1], weights[2] + weights[3], width * weights[1] / 3,
            -width * weights[2] / 3};
}

/** @brief 计算 Hermite 节点值与共享导数的插值系数。
 * @param position 段内参数，范围 [0,1]。
 * @param width 正的全局参数段宽。
 * @return 值及对全局参数的一、二阶导数权重。
 */
inline CubicWeights hermite(double position, double width) {
    const auto basis = bernstein(position, width);
    return {hermiteWeights(basis.value, width), hermiteWeights(basis.first, width),
            hermiteWeights(basis.second, width)};
}

struct BarrierJet {
    double value = 0;
    Vec3 gradient = Vec3::Zero();
    Eigen::Matrix3d hessian = Eigen::Matrix3d::Zero();
};

/** @brief 累加 -weight log det(matrix) 的对称三参数微分。
 * @param matrix 局部截面矩阵或半径余量（米）。
 * @param weight 非负障碍权重。
 * @param sign 矩阵对状态的符号，上界为 -1，其余为 1。
 * @param[in,out] jet 累加值、xx/xy/yy 梯度和 Hessian。
 * @param cost 是否求值。
 * @param gradient 是否求梯度。
 * @param curvature 是否求 Hessian。
 * @return 非正定时返回假且不写入本项。
 */
inline bool logDetBarrier(const Eigen::Matrix2d& matrix, double weight, double sign, BarrierJet& jet,
                          bool cost = true, bool gradient = true, bool curvature = true) {
    const double determinant = matrix.determinant();
    if (!(matrix(0, 0) > 0 && determinant > 0)) {
        return false;
    }
    if (cost) {
        jet.value -= weight * std::log(determinant);
    }
    if (!gradient && !curvature) {
        return true;
    }

    // 对称矩阵只有三个独立分量，非对角项须合并两次贡献。

    const double xx = matrix(1, 1) / determinant, xy = -matrix(0, 1) / determinant,
                 yy = matrix(0, 0) / determinant;
    if (gradient) {
        jet.gradient -= weight * sign * Vec3(xx, 2 * xy, yy);
    }
    if (!curvature) {
        return true;
    }
    Eigen::Matrix3d second;
    second << xx * xx, 2 * xx * xy, xy * xy, 2 * xx * xy, 2 * (xx * yy + xy * xy), 2 * xy * yy, xy * xy,
        2 * xy * yy, yy * yy;
    jet.hessian += weight * second;
    return true;
}

/** @brief 统一计算截面面积及半径上下界的障碍微分。
 * @param state 六维节点状态（米）。
 * @param options 已校验的几何界限。
 * @param area 面积对数权重。
 * @param mu 上下界障碍权重。
 * @param[in,out] jet 三参数微分累加器，失败时应丢弃。
 * @param cost 是否求值。
 * @param gradient 是否求梯度。
 * @param curvature 是否求 Hessian。
 * @return 任一矩阵不在正定锥内时为假。
 */
inline bool radiusBarrier(const State& state, const GeometryOptions& options, double area, double mu,
                          BarrierJet& jet, bool cost, bool gradient, bool curvature) {
    const auto matrix = radiusMatrix(state);
    const auto identity = Eigen::Matrix2d::Identity();
    return logDetBarrier(matrix, area, 1, jet, cost, gradient, curvature) &&
           logDetBarrier(matrix - options.min_radius * identity, mu, 1, jet, cost, gradient, curvature) &&
           logDetBarrier(options.max_radius * identity - matrix, mu, -1, jet, cost, gradient, curvature);
}

/** @brief 将二阶导积分转换为物理弧长下的二次型曲率权重。
 * @param length 正的种子弧长（米）。
 * @param width 正的归一化段宽。
 * @param weight [0,1] 上的求积权重。
 * @param factor 阶段倍率与通道权重的乘积。
 * @return 2·factor·width·weight/length³；能量使用其一半，梯度和 Hessian 使用全值。
 */
inline double bendingScale(double length, double width, double weight, double factor) {
    return 2 * factor * width * weight / (length * length * length);
}

/** @brief 对三次曲线各世界通道施加插值或微分权重。
 * @param curve 世界控制圆盘（米）。
 * @param weights 对归一化参数的值或导数权重。
 * @return 九通道线性组合（米）。
 */
inline V9 applyWeights(const Curve<3, V9>& curve, const Eigen::Vector4d& weights) {
    return weights[0] * curve[0] + weights[1] * curve[1] + weights[2] * curve[2] + weights[3] * curve[3];
}

struct BendingKernel {
    Eigen::Vector4d second;
    Eigen::Vector4d nodal;
    double curvature;

    /**
     * @brief 缓存单个高斯点的二阶导系数和物理弧长换算。
     * @param point 单位区间二点高斯规则中的一个点。
     * @param width 正的归一化参数段宽。
     * @param length 正的世界种子折线总弧长（米）。
     * @param factor 弯曲能量的有效阶段倍率。
     * @return 无返回值；段宽与种子长度必须为正。
     */
    BendingKernel(const GaussPoint& point, double width, double length, double factor)
        : second(bernstein(point.position, width).second), nodal(hermiteWeights(second, width)),
          curvature(bendingScale(length, width, point.weight, factor)) {
    }

    /**
     * @brief 计算当前高斯点的二阶导平方能量。
     * @param acceleration 世界几何对全局参数的二阶导数（米）。
     * @return 含求积和物理尺度的贡献，不含各通道独立权重。
     */
    double energy(const V9& acceleration) const {
        return .5 * curvature * acceleration.squaredNorm();
    }

    /**
     * @brief 计算弯曲能量对一个插值变量的梯度。
     * @param acceleration 世界几何对全局参数的二阶导数（米）。
     * @param coefficient 所求变量的二阶插值系数。
     * @return 九维梯度，按世界通道排列。
     */
    V9 gradient(const V9& acceleration, double coefficient) const {
        return (curvature * coefficient) * acceleration;
    }

    /**
     * @brief 计算同一世界通道上两个变量的弯曲曲率。
     * @param left 对应变量的二阶插值系数。
     * @param right 对应变量的二阶插值系数。
     * @return 常量二阶偏导，不含通道独立权重。
     */
    double hessian(double left, double right) const {
        return curvature * left * right;
    }
};

/** @brief 用精确两点积分比较局部弯曲能量，省略公共的通道权重及长度因子。
 * @param curve 世界控制圆盘（米）。
 * @param width 正的归一化段宽。
 * @return 二阶导平方积分（平方米）。
 */
inline double patchBending(const Curve<3, V9>& curve, double width) {
    double energy = 0;
    for (const auto& point : bendingRule) {
        const BendingKernel kernel(point, width, 1, 1);
        energy += kernel.energy(applyWeights(curve, kernel.second));
    }
    return energy;
}

/**
 * @brief 缩放多项式后求最小严格正根，避免相消。
 * @param quadratic 二次项系数。
 * @param linear 一次项系数。
 * @param constant 严格为正的常数项。
 * @return 正步长；无正实根或常量约束返回正无穷。
 */
inline double positiveRoot(double quadratic, double linear, double constant) {
    if (quadratic == 0) {
        return linear < 0 ? -constant / linear : INFINITY;
    }
    const double scale = std::max({std::abs(quadratic), std::abs(linear), std::abs(constant)});
    quadratic /= scale;
    linear /= scale;
    constant /= scale;
    const double discriminant = linear * linear - 4 * quadratic * constant;
    if (discriminant < 0) {
        return INFINITY;
    }

    // 先求相加同号的根，再用根的乘积恢复另一根。

    const double numerator = -.5 * (linear + std::copysign(std::sqrt(discriminant), linear));
    double result = INFINITY;
    for (double root : {numerator / quadratic, numerator != 0 ? constant / numerator : INFINITY}) {
        if (root > 0) {
            result = std::min(result, root);
        }
    }
    return result;
}

struct Boundary {
    double quadratic, linear, constant, axis = 1, slope = 0;

    /**
     * @brief 在单位试探区间内收紧二次边界及轴向正性限制。
     * @param limit 现有正步长上限，可为正无穷。
     * @return 首个有效边界或原上限；起点须严格可行。
     */
    double clip(double limit) const {
        const double alpha = std::min(1., limit);
        if ((quadratic * alpha + linear) * alpha + constant > 0 && axis + alpha * slope > 0) {
            return limit;
        }
        if (slope < 0) {
            limit = std::min(limit, -axis / slope);
        }
        return std::min(limit, positiveRoot(quadratic, linear, constant));
    }
};

/**
 * @brief 沿对称方向展开二阶正定矩阵的行列式与首主子式。
 * @param matrix 严格正定的二阶对称矩阵（米）。
 * @param direction 与起点同尺度的对称矩阵增量。
 * @return 二次边界；起点必须正定。
 */
inline Boundary spdBoundary(const Eigen::Matrix2d& matrix, const Eigen::Matrix2d& direction) {
    return {direction.determinant(),
            matrix(0, 0) * direction(1, 1) + matrix(1, 1) * direction(0, 0) -
                2 * matrix(0, 1) * direction(0, 1),
            matrix.determinant(), matrix(0, 0), direction(0, 0)};
}

/**
 * @brief 构造洛伦兹锥的平方松弛和正轴边界。
 * @param value 轴向分量在首位的三维锥坐标。
 * @param direction 同一锥坐标系中的三维增量。
 * @return 二次边界；起点必须位于锥内。
 */
inline Boundary coneBoundary(const Vec3& value, const Vec3& direction) {
    return {direction[0] * direction[0] - direction.tail<2>().squaredNorm(),
            2 * (value[0] * direction[0] - value.tail<2>().dot(direction.tail<2>())),
            value[0] * value[0] - value.tail<2>().squaredNorm(), value[0], direction[0]};
}

/**
 * @brief 展开中心位移球内的平方松弛。
 * @param center 三维中心相对参考的位移（米）。
 * @param direction 世界中心位移增量（米）。
 * @param radius 正且有限的半径（米）。
 * @return 二次边界；起点必须在开球内。
 */
inline Boundary ballBoundary(const Vec3& center, const Vec3& direction, double radius) {
    return {-direction.squaredNorm(), -2 * center.dot(direction), radius * radius - center.squaredNorm()};
}

/** 沿搜索方向缓存二次项和对数障碍项，供回溯时重复使用。 */
struct LineModel {
    struct Term {
        double quadratic, linear, weight;
    };

    std::vector<Term> terms;
    double linear = 0, quadratic = 0, step = 1;

    double limit = INFINITY;

    /**
     * @brief 清空旧方向的可行域和障碍项，保留分配容量。
     * @param constraints 支撑与推进锥行数。
     * @param nodes 参与优化的节点数，每个节点含面积、两侧半径及偏移球。
     */
    void reset(size_t constraints, size_t nodes) {
        constexpr size_t terms_per_node = 4;
        terms.clear();
        terms.reserve(constraints + terms_per_node * nodes);
        limit = INFINITY;
        step = 1;
        linear = 0;
        quadratic = 0;
    }

    /**
     * @brief 按起点松弛归一化对数项，并按需裁剪步长。
     * @param boundary 沿搜索方向的平方松弛及可选轴向约束。
     * @param weight 包含积分区间缩放的非负权重。
     * @param constrain 是否同时收紧步长上限。
     * @return 无返回值；初始常数项必须为正。
     */
    void append(const Boundary& boundary, double weight, bool constrain = true) {
        terms.push_back(
            {boundary.quadratic / boundary.constant, boundary.linear / boundary.constant, weight});
        if (constrain) {
            limit = boundary.clip(limit);
        }
    }

    /**
     * @brief 加入面积、半径上下限及中心偏移球障碍。
     * @param state 严格可行的六维节点状态（米）。
     * @param step 与当前变量同尺度的搜索方向。
     * @param options 已通过校验的几何及资源选项，长度以米计。
     * @param area 已含节点积分权重的面积系数。
     * @param mu 非负的约束障碍系数。
     * @return 无返回值；状态须位于所有约束的严格内部。
     */
    void appendNode(const State& state, const State& step, const GeometryOptions& options, double area,
                    double mu) {
        const auto matrix = radiusMatrix(state), direction = radiusMatrix(step);
        const auto identity = Eigen::Matrix2d::Identity();
        append(spdBoundary(matrix, direction), area, false);
        append(spdBoundary(matrix - options.min_radius * identity, direction), mu);
        append(spdBoundary(options.max_radius * identity - matrix, -direction), mu);
        append(ballBoundary(state.head<3>(), step.head<3>(), options.max_offset), mu);
    }

    /**
     * @brief 将边界步长收缩到可行域内部。
     * @return 无返回值；更新步长上限，最大为一。
     */
    void finish() {
        step = std::min(1., boundaryFraction * limit);
    }

    /**
     * @brief 计算缓存二次项和对数障碍的精确变化。
     * @param alpha 非负的无量纲试探步长。
     * @return 目标增量；松弛非正返回正无穷。
     */
    double delta(double alpha) const {
        double out = alpha * (linear + alpha * quadratic);
        for (const auto& term : terms) {
            const double change = alpha * (term.linear + alpha * term.quadratic);
            if (change <= -1) {
                return INFINITY;
            }
            out -= term.weight * std::log1p(change);
        }
        return out;
    }

    /**
     * @brief 用分段对数下界和舍入保护估算目标变化上界。
     * @param alpha 非负的无量纲试探步长。
     * @return 保守目标增量；松弛非正返回正无穷。
     */
    double upperBound(double alpha) const {
        double out = alpha * (linear + alpha * quadratic);
        double magnitude = std::abs(out);
        for (const auto& term : terms) {
            const double change = alpha * (term.linear + alpha * term.quadratic);
            if (change <= -1) {
                return INFINITY;
            }
            const double lower =
                change >= 0 ? change / (1 + .5 * change) : change * (2 + change) / (2 * (1 + change));
            const double contribution = -term.weight * lower;
            out += contribution;
            magnitude += std::abs(contribution);
        }
        return out + 8 * std::numeric_limits<double>::epsilon() * (terms.size() + 2) * (1 + magnitude);
    }
};
} // namespace SweepCorridor::internal::h3
