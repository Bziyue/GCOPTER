#pragma once
#include "h3/math_kernels.hpp"
#include <cmath>
#include <cstdint>
#include <limits>

namespace SweepCorridor::internal::cubic {

/** 将世界坐标下的控制圆盘投影为支撑平面的二阶锥约束。 */
struct Support {
    Vec3 normal;
    double bound;
    bool redundant = false;
    std::int8_t axis = -1;
    bool obstacle = false;

    /**
     * @brief 将世界控制圆盘投影到半空间的洛伦兹锥。
     * @param disk 九维世界控制圆盘（米）。
     * @return 间隙与两个轴向投影，单位法向下以米计。
     */
    Vec3 project(const V9& disk) const {
        if (axis >= 0) {
            const double scale = normal[axis];
            return Vec3(bound - scale * disk[axis], scale * disk[axis + h3::worldAxisU],
                        scale * disk[axis + h3::worldAxisV]);
        }
        return Vec3(bound - normal.dot(disk.head<3>()), normal.dot(disk.segment<3>(h3::worldAxisU)),
                    normal.dot(disk.tail<3>()));
    }

    /**
     * @brief 对圆盘增量应用支撑投影的线性部分。
     * @param delta 九维世界控制圆盘增量（米）。
     * @return 三维锥增量，不含平面常数。
     */
    Vec3 projectDirection(const V9& delta) const {
        if (axis >= 0) {
            const double scale = normal[axis];
            return Vec3(-scale * delta[axis], scale * delta[axis + h3::worldAxisU],
                        scale * delta[axis + h3::worldAxisV]);
        }
        return Vec3(-normal.dot(delta.head<3>()), normal.dot(delta.segment<3>(h3::worldAxisU)),
                    normal.dot(delta.tail<3>()));
    }

    /**
     * @brief 将带符号的锥微分沿法向回传到世界通道。
     * @param values 已吸收中心符号的三维锥梯度。
     * @param[in,out] out 已分配且不与输入重叠的梯度累加器。
     * @return 无返回值；按中心、第一轴、第二轴累加。
     */
    void addGradient(const Vec3& values, V9& out) const {
        if (axis >= 0) {
            for (int block = 0; block < 3; ++block) {
                out[h3::spatialSize * block + axis] += values[block] * normal[axis];
            }
        } else {
            for (int block = 0; block < 3; ++block) {
                out.segment<3>(h3::spatialSize * block) += values[block] * normal;
            }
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

    /**
     * @brief 插值一至两个节点的线性状态增量。
     * @param values 依节点排列的状态增量（米）。
     * @return 九维世界变化量（米），不含固定偏置。
     */
    V9 direction(const Eigen::VectorXd& values) const {
        V9 out = V9::Zero();
        for (int node = 0; node < count; ++node) {
            const auto state = values.segment<h3::stateSize>(first + h3::stateOffset(node));
            const auto& frame = maps[node];
            out.head<3>() += center_weights[node] * state.head<3>();
            out.segment<3>(h3::worldAxisU).noalias() += frame * state.segment<2>(h3::radiusXX);
            out.tail<3>().noalias() += frame * state.tail<2>();
        }
        return out;
    }

    /**
     * @brief 从节点状态恢复当前支撑对应的控制圆盘。
     * @param values 按节点连续存放的六维状态（米）。
     * @return 含固定偏置的世界几何通道（米）。
     */
    V9 geometry(const Eigen::VectorXd& values) const {
        return reference + direction(values);
    }

    /**
     * @brief 将控制圆盘梯度拉回相邻节点的六维状态。
     * @param gradient 九维世界控制圆盘梯度。
     * @param[in,out] out 已分配且不与输入重叠的梯度累加器。
     * @return 无返回值；输出须已分配且覆盖关联节点。
     */
    void accumulateGradient(const V9& gradient, Eigen::VectorXd& out) const {
        for (int node = 0; node < count; ++node) {
            const auto& frame = maps[node];
            const int offset = first + h3::stateOffset(node);
            out.segment<3>(offset) += center_weights[node] * gradient.head<3>();
            out[offset + h3::radiusXX] += frame.col(0).dot(gradient.segment<3>(h3::worldAxisU));
            out[offset + h3::radiusXY] += frame.col(1).dot(gradient.segment<3>(h3::worldAxisU)) +
                                          frame.col(0).dot(gradient.tail<3>());
            out[offset + h3::radiusYY] += frame.col(1).dot(gradient.tail<3>());
        }
    }
};

/**
 * @brief 累加保留行的精确锥障碍微分并补齐对称块。
 * @tparam WithValue 是否同时累加对数障碍值。
 * @param supports 同一控制圆盘的支撑行序列。
 * @param count 参与计算的前缀长度，不得大于数组大小。
 * @param disk 九维世界控制圆盘（米）。
 * @param mu 非负的约束障碍系数。
 * @param[in,out] gradient 已分配的梯度累加器。
 * @param[in,out] hessian 已分配的曲率累加器，锚点项须同时请求梯度。
 * @param[in,out] cost 目标值累加器，关闭计值时不变。
 * @param[in,out] pressure 可选的障碍支撑压力累加器。
 * @return 全部行严格可行时为真，失败须丢弃本轮累加结果。
 */
template <bool WithValue>
inline bool exactSupportJets(const std::vector<Support>& supports, std::size_t count, const V9& disk,
                             double mu, V9& gradient, Eigen::Matrix<double, 9, 9>& hessian, double& cost,
                             double* pressure = nullptr) {
    for (std::size_t id = 0; id < count; ++id) {
        const auto& plane = supports[id];
        const Vec3 projection = plane.project(disk);
        const double slack = projection[0] * projection[0] - projection.tail<2>().squaredNorm();
        if (!(projection[0] > 0 && slack > 0) || !std::isfinite(slack)) {
            return false;
        }
        if constexpr (WithValue) {
            cost -= mu * std::log(slack);
        }

        // 在锥坐标中形成梯度及曲率，再投影到世界通道。

        const double scale = 2 * mu / slack;
        if (pressure && plane.obstacle) {
            *pressure = std::max(*pressure, scale * projection[0]);
        }
        plane.addGradient(scale * projection, gradient);
        Eigen::Matrix3d curvature = (2 * scale / slack) * projection * projection.transpose();
        curvature(0, 0) -= scale;
        curvature(1, 1) += scale;
        curvature(2, 2) += scale;
        if (plane.axis >= 0) {
            const int axis = plane.axis;
            const double squared = plane.normal[axis] * plane.normal[axis];
            for (int row = 0; row < 3; ++row) {
                for (int col = 0; col <= row; ++col) {
                    hessian(h3::spatialSize * row + axis, h3::spatialSize * col + axis) +=
                        curvature(row, col) * squared;
                }
            }
        } else {
            const Eigen::Matrix3d outer = plane.normal * plane.normal.transpose();
            for (int row = 0; row < 3; ++row) {
                for (int col = 0; col <= row; ++col) {
                    hessian.block<3, 3>(h3::spatialSize * row, h3::spatialSize * col).noalias() +=
                        curvature(row, col) * outer;
                }
            }
        }
    }
    for (int row = 0; row < 3; ++row) {

        // 转置写回前求独立副本，避免重叠表达式混叠。

        for (int col = 0; col < row; ++col) {
            const Eigen::Matrix3d opposite =
                hessian.block<3, 3>(h3::spatialSize * row, h3::spatialSize * col).transpose();
            hessian.block<3, 3>(h3::spatialSize * col, h3::spatialSize * row) = opposite;
        }
    }
    return true;
}

} // namespace SweepCorridor::internal::cubic
