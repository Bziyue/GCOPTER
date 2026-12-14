#pragma once
// SPDX-License-Identifier: MIT
#include "SupportPrimitives.hpp"
#include <Eigen/Eigenvalues>
#include <algorithm>

namespace SweepCorridor::internal::cubic {
/** 同一问题内复用凸包存储，临时标记和支撑副本不得跨组生效。 */
struct PruningWorkspace {
    struct Point {
        Eigen::Vector2d projected;
        Vec3 world;
        int id;
    };
    std::vector<Point> points, hull;
    std::vector<unsigned char> vertex;
    std::vector<Support> redundant;
    bool cached = false;
    Mat32 last_map, last_basis;
};

/**
 * @brief 将投影凸组合的剩余法向拉回三维，给出原变量域上的充分证明。
 * @param group 含固定形状偏置的控制圆盘支撑组。
 * @param residual 未被两个保留平面解释的极向量（每米）。
 * @param shift 参考中心相对证明原点的位移（米）。
 * @param sum 两个非负组合系数之和，至多为一。
 * @param max_offset 中心位移上限（米）。
 * @param max_radius 截面半径上限（米）。
 * @return 计入舍入保护后仍严格冗余时为真，否则保留该约束。
 */
inline bool provesRedundancy(const SupportGroup& group, const Vec3& residual, const Vec3& shift, double sum,
                             double max_offset, double max_radius) {
    double reach = (shape(group.reference).transpose() * residual).norm();
    for (int k = 0; k < group.count; ++k) {
        const Eigen::Vector2d v = group.maps[k].transpose() * residual;
        const double norm = v.norm();
        reach += max_offset * std::abs(group.center_weights[k]) * residual.norm() + max_radius * norm;
    }
    const double upper = sum + residual.dot(shift) + reach;
    const double guard = 1e-10 * (1 + sum + residual.cwiseAbs().dot(shift.cwiseAbs()) + reach);
    return upper < 1 - guard;
}

/**
 * @brief 以投影凸包提出候选并在原三维可达域内证明冗余。
 * @param[in,out] group 待标记的控制圆盘支撑组，须含固定导数偏置。
 * @param x 按节点连续存放的六维状态（米）。
 * @param max_offset 正的参考中心偏移上限（米）。
 * @param max_radius 正的截面半径上限（米）。
 * @param[in,out] work 本次构造独占的工作区。
 * @return 无返回值；仅标记可证冗余行，退化或证据不足时保留原行。
 */
inline void pruneProjectedSupports(SupportGroup& group, const Eigen::VectorXd& x, double max_offset,
                                   double max_radius, PruningWorkspace& work) {
    if (group.supports.size() < 4) {
        return;
    }
    // 相邻单节点组共用同一标架，复用完全相同的特征基，避免改变凸包择边次序。

    Mat32 basis;
    if (group.count == 1 && work.cached && group.maps[0] == work.last_map) {
        basis = work.last_basis;
    } else {
        Eigen::Matrix3d gram = Eigen::Matrix3d::Zero();
        for (int index = 0; index < group.count; ++index) {
            gram.noalias() += group.maps[index] * group.maps[index].transpose();
        }
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen(gram);
        basis = eigen.eigenvectors().rightCols<2>();
        if (group.count == 1) {
            work.cached = true;
            work.last_map = group.maps[0];
            work.last_basis = basis;
        }
    }
    const Vec3 proof_center = group.geometry(x).head<3>();
    const Vec3 shift = group.reference.head<3>() - proof_center;

    using Point = PruningWorkspace::Point;
    auto& points = work.points;
    points.clear();
    points.reserve(group.supports.size() + 1);
    for (const auto& p : group.supports) {
        const double gap = p.bound - p.normal.dot(proof_center);
        // 极坐标表示要求证明原点严格位于每个半空间内部。

        if (gap <= 0) {
            return;
        }
        const Vec3 q = p.normal / gap;
        points.push_back({basis.transpose() * q, q, static_cast<int>(points.size())});
    }

    // 加入极点原点，构造下、上两条单调凸链。

    points.push_back({Eigen::Vector2d::Zero(), Vec3::Zero(), -1});
    std::sort(points.begin(), points.end(), [](const Point& a, const Point& b) {
        return std::make_tuple(a.projected[0], a.projected[1], a.id) <
               std::make_tuple(b.projected[0], b.projected[1], b.id);
    });
    auto cross = [](const Eigen::Vector2d& a, const Eigen::Vector2d& b) {
        return a[0] * b[1] - a[1] * b[0];
    };
    auto& hull = work.hull;
    hull.clear();
    hull.reserve(points.size() * 2);
    for (const auto& p : points) {
        while (hull.size() > 1 && cross(hull.back().projected - hull[hull.size() - 2].projected,
                                        p.projected - hull.back().projected) <= 0) {
            hull.pop_back();
        }
        hull.push_back(p);
    }
    const auto lower = hull.size();
    for (int j = int(points.size()) - 2; j >= 0; --j) {
        const auto& p = points[j];
        while (hull.size() > lower && cross(hull.back().projected - hull[hull.size() - 2].projected,
                                            p.projected - hull.back().projected) <= 0) {
            hull.pop_back();
        }
        hull.push_back(p);
    }
    if (hull.size() < 4) {
        return;
    }
    hull.pop_back();
    auto& vertex = work.vertex;
    vertex.assign(group.supports.size(), false);
    for (const auto& p : hull) {
        if (p.id >= 0) {
            vertex[p.id] = true;
        }
    }

    // 只使用永久保留的凸包顶点作为证据，禁止循环依赖。

    for (const auto& p : points) {
        if (p.id < 0 || vertex[p.id]) {
            continue;
        }
        for (size_t edge = 0; edge < hull.size(); ++edge) {
            const auto& a = hull[edge];
            const auto& b = hull[(edge + 1) % hull.size()];
            const double determinant = cross(a.projected, b.projected);
            if (determinant == 0) {
                continue;
            }
            const double left = cross(p.projected, b.projected) / determinant;
            const double right = cross(a.projected, p.projected) / determinant;
            if (!(left >= 0 && right >= 0 && left + right <= 1)) {
                continue;
            }
            const Vec3 residual = p.world - left * a.world - right * b.world;
            if (provesRedundancy(group, residual, shift, left + right, max_offset, max_radius)) {
                group.supports[p.id].redundant = true;
                break;
            }
        }
    }
}

/** @brief 单组独立剪枝，使用临时工作区。 */
inline void pruneProjectedSupports(SupportGroup& group, const Eigen::VectorXd& state, double max_offset,
                                   double max_radius) {
    PruningWorkspace work;
    pruneProjectedSupports(group, state, max_offset, max_radius, work);
}
} // namespace SweepCorridor::internal::cubic
