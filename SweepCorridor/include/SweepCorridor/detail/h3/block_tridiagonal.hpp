// SPDX-License-Identifier: MIT
#pragma once
#include "math_kernels.hpp"
#include <Eigen/Cholesky>
#include <vector>

namespace SweepCorridor::internal::h3 {
// 冻结共享导数后，仅需存储相邻节点间的六维块。

struct BlockTridiagonal {
    std::vector<Block> diagonal, lower;
    std::vector<Block> scaled_lower, transfer;
    std::vector<Eigen::LLT<Block>> factors;
    std::vector<State> scaling;
    int n = 0;
    /**
     * @brief 构造只存储对角块及下邻块的对称矩阵。
     * @return 无返回值；默认空矩阵须先赋值再分解。
     */
    BlockTridiagonal() = default;

    /**
     * @brief 构造只存储对角块及下邻块的对称矩阵。
     * @param size 正的标量维数，须为节点维数的倍数。
     * @return 无返回值；默认空矩阵须先赋值再分解。
     */
    explicit BlockTridiagonal(int size)
        : diagonal(size / stateSize, Block::Zero()), lower(size / stateSize - 1, Block::Zero()), n(size) {
    }

    /**
     * @brief 复制块三对角系数并复用工作区。
     * @param q 具有相同块布局的源矩阵。
     * @return 无返回值；求解前须重新分解。
     */
    void assign(const BlockTridiagonal& q) {
        n = q.n;
        diagonal = q.diagonal;
        lower = q.lower;
    }

    /**
     * @brief 向带内累加标量并维护对称性。
     * @param i 合法的标量行号。
     * @param j 合法的标量列号。
     * @param v 待累加的系数。
     * @return 无返回值；行列仅允许属于相同或相邻节点。
     */
    void add(int i, int j, double v) {
        if (i < j) {
            std::swap(i, j);
        }
        if (i / stateSize == j / stateSize) {
            auto& b = diagonal[i / stateSize];
            b(i % stateSize, j % stateSize) += v;
            if (i != j) {
                b(j % stateSize, i % stateSize) += v;
            }
        } else {
            lower[j / stateSize](i % stateSize, j % stateSize) += v;
        }
    }

    /**
     * @brief 累加一个完整的下三角带内块。
     * @param row 从零开始的块行或列号。
     * @param col 从零开始的块行或列号。
     * @param b 待累加的节点块。
     * @return 无返回值；对角块须对称，不检查索引。
     */
    void addBlock(int row, int col, const Block& b) {
        if (row == col) {
            diagonal[row] += b;
        } else {
            lower[col] += b;
        }
    }

    /**
     * @brief 读取对称矩阵指定元素。
     * @param i 合法的标量行号。
     * @param j 合法的标量列号。
     * @return 指定标量值，带外为零。
     */
    double get(int i, int j) const {
        if (i < j) {
            std::swap(i, j);
        }
        if (i / stateSize == j / stateSize) {
            return diagonal[i / stateSize](i % stateSize, j % stateSize);
        }
        return i / stateSize == j / stateSize + 1 ? lower[j / stateSize](i % stateSize, j % stateSize) : 0.;
    }

    /**
     * @brief 按对角及相邻块计算矩阵向量积。
     * @param x 与矩阵列数相同的向量。
     * @return 与输入等长的新向量，不改变分解缓存。
     */
    Eigen::VectorXd multiply(const Eigen::VectorXd& x) const {
        Eigen::VectorXd y(n);
        for (int i = 0; i < n / stateSize; ++i) {
            y.segment<stateSize>(stateOffset(i)).noalias() =
                diagonal[i] * x.segment<stateSize>(stateOffset(i));
        }
        for (int i = 0; i < n / stateSize - 1; ++i) {
            y.segment<stateSize>(stateOffset(i + 1)).noalias() +=
                lower[i] * x.segment<stateSize>(stateOffset(i));
            y.segment<stateSize>(stateOffset(i)).noalias() +=
                lower[i].transpose() * x.segment<stateSize>(stateOffset(i + 1));
        }
        return y;
    }

    /**
     * @brief 对非空矩阵逐块均衡并分解舒尔补。
     * @param damping 均衡后对角线上增加的非负阻尼。
     * @return 所有块正定时为真；失败后须加阻尼重试。
     */
    bool factor(double damping = 0) {
        const int count = n / stateSize;
        scaling.resize(count);
        factors.resize(count);
        transfer.resize(count - 1);
        scaled_lower.resize(count - 1);
        for (int i = 0; i < count; ++i) {
            scaling[i] = diagonal[i].diagonal().cwiseMax(1e-30).cwiseSqrt().cwiseInverse();
        }

        // 用相同的对角尺度均衡上下相邻块。

        for (int i = 0; i < count - 1; ++i) {
            scaled_lower[i] = scaling[i + 1].asDiagonal() * lower[i] * scaling[i].asDiagonal();
        }
        for (int i = 0; i < count; ++i) {
            Block schur = scaling[i].asDiagonal() * diagonal[i] * scaling[i].asDiagonal();
            schur.diagonal().array() += damping;
            if (i) {
                schur.noalias() -= scaled_lower[i - 1] * transfer[i - 1];
            }
            factors[i].compute(schur);
            if (factors[i].info() != Eigen::Success) {
                return false;
            }
            if (i + 1 < count) {
                transfer[i] = factors[i].solve(scaled_lower[i].transpose());
            }
        }
        return true;
    }

    /**
     * @brief 使用最近一次成功分解执行前消和回代。
     * @param rhs 与已分解系统等长的右端向量。
     * @param[out] answer 解向量，按需调整尺寸。
     * @return 无返回值；右端维数必须与矩阵一致。
     */
    void solveInto(const Eigen::VectorXd& rhs, Eigen::VectorXd& answer) const {
        answer.resize(n);
        for (int i = 0; i < n / stateSize; ++i) {
            State b = rhs.segment<stateSize>(stateOffset(i)).cwiseProduct(scaling[i]);
            if (i) {
                b.noalias() -= scaled_lower[i - 1] * answer.segment<stateSize>(stateOffset(i - 1));
            }
            answer.segment<stateSize>(stateOffset(i)) = factors[i].solve(b);
        }

        // 反向回代后撤销均衡，恢复物理变量。

        for (int i = n / stateSize - 2; i >= 0; --i) {
            answer.segment<stateSize>(stateOffset(i)).noalias() -=
                transfer[i] * answer.segment<stateSize>(stateOffset(i + 1));
        }
        for (int i = 0; i < n / stateSize; ++i) {
            answer.segment<stateSize>(stateOffset(i)).array() *= scaling[i].array();
        }
    }
};

struct VolumeSolve {
    const BlockTridiagonal& system;
    const Eigen::VectorXd& gradient;
    Eigen::VectorXd& inverse;
    double denominator;

    /**
     * @brief 缓存对数体积秩一曲率的逆向量与修正分母。
     * @param factor 已成功分解的块三对角矩阵。
     * @param direction 对数体积的梯度，维度须与系统相同。
     * @param[out] buffer 缓存逆矩阵乘梯度的独立工作向量。
     * @return 无返回值；矩阵已成功分解，引用须在求解期间有效。
     */
    VolumeSolve(const BlockTridiagonal& factor, const Eigen::VectorXd& direction, Eigen::VectorXd& buffer)
        : system(factor), gradient(direction), inverse(buffer) {
        system.solveInto(gradient, inverse);
        denominator = 1 + gradient.dot(inverse);
    }

    /**
     * @brief 用秩一逆更新求解含体积曲率的牛顿系统。
     * @param rhs 与已分解系统等长的右端向量。
     * @param[out] answer 解向量，按需调整尺寸。
     * @return 无返回值；输出不可覆盖内部缓存。
     */
    void operator()(const Eigen::VectorXd& rhs, Eigen::VectorXd& answer) const {
        system.solveInto(rhs, answer);
        const double correction = gradient.dot(answer) / denominator;
        answer -= correction * inverse;
    }
};
} // namespace SweepCorridor::internal::h3
