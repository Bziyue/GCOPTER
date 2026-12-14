// SPDX-License-Identifier: MIT
#pragma once
#include "ObstacleSeparation.hpp"
#include <memory>

namespace SweepCorridor::internal::cubic {
/** 按包下界延迟计算实体度量；同分时按原障碍编号确定顺序。 */
class LazyMetricOrder {
    struct Entry {
        double score;
        int obstacle, block;
        unsigned version;
    };

    struct Later {
        bool operator()(const Entry& first, const Entry& second) const {
            if (first.score != second.score) {
                return first.score > second.score;
            }
            if (first.obstacle != second.obstacle) {
                return first.obstacle > second.obstacle;
            }
            return first.block > second.block;
        }
    };

public:
    /** 单次覆盖独占，按需扩容；不在相邻片段间复用任何几何或优先级。 */
    struct Workspace {
        std::vector<detail::ObstacleGroups::Block> blocks;
        std::vector<Entry> heap;
        std::unique_ptr<double[]> scores;
        std::size_t capacity = 0;
        std::vector<unsigned> versions;
        std::vector<unsigned char> evaluated;
    };

private:
    Workspace& work;
    const std::vector<int>& ids;
    const ObstacleIndex& map;
    Eigen::Matrix3d metric;
    Vec3 center;
    double inverse_scale, pad;
    bool uniform;
    std::size_t remaining = 0;

public:
    std::size_t evaluations = 0;

    /**
     * @brief 根据当前包的包围盒构建最小堆，工作区须独占至本片段处理完毕。
     * @param storage 已复制本片段候选包的工作区。
     * @param obstacle_ids 与包区间一一对应的原障碍编号。
     * @param obstacles 原始实体空间索引。
     * @param transform 椭球度量的世界到局部变换。
     * @param origin 度量中心（米）。
     * @param scale 严格为正的最小轴尺度（米）。
     * @param padding 原始障碍外的附加净空（米）。
     * @param equal_radius 所有候选外接球是否等半径。
     */
    LazyMetricOrder(Workspace& storage, const std::vector<int>& obstacle_ids, const ObstacleIndex& obstacles,
                    const Eigen::Matrix3d& transform, const Vec3& origin, double scale, double padding,
                    bool equal_radius)
        : work(storage), ids(obstacle_ids), map(obstacles), metric(transform), center(origin),
          inverse_scale(1 / scale), pad(padding), uniform(equal_radius) {
        if (ids.size() > work.capacity) {
            work.scores.reset(new double[ids.size()]);
            work.capacity = ids.size();
        }
        work.versions.assign(work.blocks.size(), 0);
        work.evaluated.assign(work.blocks.size(), 0);
        auto& heap = work.heap;
        heap.clear();
        heap.reserve(work.blocks.size());
        const auto absolute = metric.cwiseAbs().eval();
        constexpr double tolerance = 64 * std::numeric_limits<double>::epsilon();
        for (std::size_t index = 0; index < work.blocks.size(); ++index) {
            const auto& block = work.blocks[index];
            if (!block.alive) {
                continue;
            }
            const Vec3 midpoint = metric * (block.center - center);
            const Vec3 extent = absolute * block.half;
            const double squared = (midpoint.cwiseAbs() - extent).cwiseMax(0.).squaredNorm();
            const double guard = tolerance * std::max(1., midpoint.squaredNorm() + extent.squaredNorm());
            double lower = std::max(0., squared - guard);
            if (!uniform) {
                lower = std::sqrt(lower) - (block.max_radius + pad) * inverse_scale;
            }
            heap.push_back({lower, -1, int(index), 0});
        }
        remaining = heap.size();
        std::make_heap(heap.begin(), heap.end(), Later{});
    }

    /**
     * @brief 有效位减少后刷新包内最小值；包清空时仅使旧堆项失效。
     * @param index 刚删除候选的包编号，清空后不得重复通知。
     */
    void changed(int index) {
        auto& block = work.blocks[index];
        if (!block.alive) {
            --remaining;
            ++work.versions[index];
            block.nearest = -1;
            return;
        }
        if (!work.evaluated[index]) {
            return;
        }
        // 未删除当前最小值时，堆顶仍有效，其他元素的删除不改变顺序。

        if (block.nearest >= 0 && (block.alive & (1ull << (block.nearest - block.begin)))) {
            return;
        }
        const auto* scores = work.scores.get();
        int nearest = -1;
        for (auto bits = block.alive; bits; bits &= bits - 1) {
            const int candidate = block.begin + __builtin_ctzll(bits);
            if (nearest < 0 || scores[candidate] < scores[nearest] ||
                (scores[candidate] == scores[nearest] && ids[candidate] < ids[nearest])) {
                nearest = candidate;
            }
        }
        block.nearest = nearest;
        auto& heap = work.heap;
        heap.push_back({scores[nearest], ids[nearest], index, ++work.versions[index]});
        std::push_heap(heap.begin(), heap.end(), Later{});
    }

    /**
     * @brief 查看当前最小候选，仅在包下界成为堆顶时求包内精确优先级。
     * @return 候选在 ids 中的下标；所有包均已清空时返回 -1。
     */
    int next() {
        auto& heap = work.heap;
        while (remaining && !heap.empty()) {
            const auto entry = heap.front();
            auto& block = work.blocks[entry.block];
            const bool current = entry.version == work.versions[entry.block] && block.alive;
            if (current && work.evaluated[entry.block]) {
                return block.nearest;
            }
            std::pop_heap(heap.begin(), heap.end(), Later{});
            heap.pop_back();
            if (!current) {
                continue;
            }

            // 有效位只会减少；首次求值后所有仍可读取的分数均已写入。

            for (auto bits = block.alive; bits; bits &= bits - 1) {
                const int candidate = block.begin + __builtin_ctzll(bits);
                const auto& sphere = map.obstacles()[ids[candidate]];
                double distance = (metric * (sphere.center - center)).squaredNorm();
                if (!uniform) {
                    distance = std::sqrt(distance) - (sphere.radius + pad) * inverse_scale;
                }
                work.scores[candidate] = distance;
                ++evaluations;
            }
            work.evaluated[entry.block] = 1;
            changed(entry.block);
        }
        return -1;
    }
};
} // namespace SweepCorridor::internal::cubic
