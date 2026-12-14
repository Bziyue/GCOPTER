#pragma once
#include "GeometryData.hpp"
#include <cmath>
#include <cstdint>
#include <limits>

namespace SweepCorridor::internal::cubic {

/** 从节点六维变量中提取对称截面矩阵。 */
inline Eigen::Matrix2d shapeMatrix(const Eigen::VectorXd& values, int offset) {
    Eigen::Matrix2d result;
    result << values[offset + 3], values[offset + 4], values[offset + 4], values[offset + 5];
    return result;
}

inline Eigen::Matrix2d matrix(const Eigen::VectorXd& values, int node) {
    return shapeMatrix(values, 6 * node);
}

/** 将世界坐标下的控制圆盘投影为支撑平面的二阶锥约束。 */
struct Support {
    Vec3 normal;
    double bound;
    bool redundant = false;
    std::int8_t axis = -1;
    bool obstacle = false;

    Vec3 project(const V9& disk) const {
        if (axis >= 0) {
            const double scale = normal[axis];
            return Vec3(bound - scale * disk[axis], scale * disk[axis + 3], scale * disk[axis + 6]);
        }
        return Vec3(bound - normal.dot(disk.head<3>()), normal.dot(disk.segment<3>(3)),
                    normal.dot(disk.tail<3>()));
    }

    Vec3 projectDirection(const V9& delta) const {
        if (axis >= 0) {
            const double scale = normal[axis];
            return Vec3(-scale * delta[axis], scale * delta[axis + 3], scale * delta[axis + 6]);
        }
        return Vec3(-normal.dot(delta.head<3>()), normal.dot(delta.segment<3>(3)),
                    normal.dot(delta.tail<3>()));
    }

    void addGradient(const Vec3& values, V9& out) const {
        if (axis >= 0) {
            for (int block = 0; block < 3; ++block)
                out[3 * block + axis] += values[block] * normal[axis];
        } else {
            for (int block = 0; block < 3; ++block)
                out.segment<3>(3 * block) += values[block] * normal;
        }
    }
};

/** 控制圆盘至多依赖两个相邻节点。剪枝后有效平面占据 supports 的前 retained 行。 */
struct SupportGroup {
    int first, count;
    V9 reference;
    std::array<Mat32, 2> maps;
    std::array<double, 2> center_weights;
    std::vector<Support> supports;
    std::size_t retained = 0;

    V9 direction(const Eigen::VectorXd& values) const {
        V9 out = V9::Zero();
        for (int node = 0; node < count; ++node) {
            const auto state = values.segment<6>(first + 6 * node);
            const auto& frame = maps[node];
            out.head<3>() += center_weights[node] * state.head<3>();
            out.segment<3>(3).noalias() += frame * state.segment<2>(3);
            out.tail<3>().noalias() += frame * state.tail<2>();
        }
        return out;
    }

    V9 geometry(const Eigen::VectorXd& values) const {
        return reference + direction(values);
    }

    void accumulateGradient(const V9& gradient, Eigen::VectorXd& out) const {
        for (int node = 0; node < count; ++node) {
            const auto& frame = maps[node];
            const int offset = first + 6 * node;
            out.segment<3>(offset) += center_weights[node] * gradient.head<3>();
            out[offset + 3] += frame.col(0).dot(gradient.segment<3>(3));
            out[offset + 4] += frame.col(1).dot(gradient.segment<3>(3)) + frame.col(0).dot(gradient.tail<3>());
            out[offset + 5] += frame.col(1).dot(gradient.tail<3>());
        }
    }
};

/** 按保留行的顺序累加对数障碍项梯度与 Hessian，遇到不可行截面立即返回。 */
template<bool WithValue>
inline bool exactSupportJets(const SupportGroup& group, const V9& disk, double mu,
                             V9& gradient, Eigen::Matrix<double, 9, 9>& hessian, double& cost) {
    for (std::size_t id = 0; id < group.retained; ++id) {
        const auto& plane = group.supports[id];
        const Vec3 projection = plane.project(disk);
        const double slack = projection[0] * projection[0] - projection.tail<2>().squaredNorm();
        if (projection[0] <= 0 || slack <= 0)
            return false;
        if constexpr (WithValue)
            cost -= mu * std::log(slack);
        const double scale = 2 * mu / slack;
        plane.addGradient(scale * projection, gradient);
        Eigen::Matrix3d curvature = (2 * scale / slack) * projection * projection.transpose();
        curvature(0, 0) -= scale;
        curvature(1, 1) += scale;
        curvature(2, 2) += scale;
        if (plane.axis >= 0) {
            const int axis = plane.axis;
            const double squared = plane.normal[axis] * plane.normal[axis];
            for (int row = 0; row < 3; ++row)
                for (int col = 0; col <= row; ++col)
                    hessian(3 * row + axis, 3 * col + axis) += curvature(row, col) * squared;
        } else {
            const Eigen::Matrix3d outer = plane.normal * plane.normal.transpose();
            for (int row = 0; row < 3; ++row)
                for (int col = 0; col <= row; ++col)
                    hessian.block<3, 3>(3 * row, 3 * col).noalias() += curvature(row, col) * outer;
        }
    }
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < row; ++col)
            hessian.block<3, 3>(3 * col, 3 * row) = hessian.block<3, 3>(3 * row, 3 * col).transpose();
    return true;
}

/** 求二次函数沿搜索方向的最小正根；无正根表示步长不受此项限制。 */
inline double positiveRoot(double quadratic, double linear, double constant) {
    if (quadratic == 0)
        return linear < 0 ? -constant / linear : INFINITY;
    const double scale = std::max({std::abs(quadratic), std::abs(linear), std::abs(constant)});
    quadratic /= scale;
    linear /= scale;
    constant /= scale;
    const double discriminant = linear * linear - 4 * quadratic * constant;
    if (discriminant < 0)
        return INFINITY;
    const double numerator = -.5 * (linear + std::copysign(std::sqrt(discriminant), linear));
    double result = INFINITY;
    for (double root : {numerator / quadratic, numerator != 0 ? constant / numerator : INFINITY})
        if (root > 0)
            result = std::min(result, root);
    return result;
}

/** 沿搜索方向缓存二次项和对数障碍项，供回溯时重复使用。 */
struct LineModel {
    struct Term {
        double quadratic, linear, weight;
    };
    std::vector<Term> terms;
    double linear = 0, quadratic = 0, step = 1;

    double delta(double alpha) const {
        double out = alpha * (linear + alpha * quadratic);
        for (const auto& term : terms) {
            const double change = alpha * (term.linear + alpha * term.quadratic);
            if (change <= -1)
                return INFINITY;
            out -= term.weight * std::log1p(change);
        }
        return out;
    }

    /** 对 log(1+x) 分段取下界，再计入累加舍入误差，得到目标增量的保守上界。 */
    double upperBound(double alpha) const {
        double out = alpha * (linear + alpha * quadratic);
        double magnitude = std::abs(out);
        for (const auto& term : terms) {
            const double change = alpha * (term.linear + alpha * term.quadratic);
            if (change <= -1)
                return INFINITY;
            const double lower = change >= 0 ? change / (1 + .5 * change)
                                             : change * (2 + change) / (2 * (1 + change));
            const double contribution = -term.weight * lower;
            out += contribution;
            magnitude += std::abs(contribution);
        }
        return out + 8 * std::numeric_limits<double>::epsilon() * (terms.size() + 2) * (1 + magnitude);
    }
};
}
