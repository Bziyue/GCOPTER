// SPDX-License-Identifier: MIT
#pragma once
#include <cmath>
#include <SweepCorridor.hpp>

namespace gcopter::direct {
using SweepCorridor::Vec3;
using SweepCorridor::Bounds;
using SweepCorridor::Sphere;
using SweepCorridor::ObstacleIndex;

/**
 * @brief 用搜索路径的局部框对角线设定半径和偏移上限，与冻结实验一致。
 * @param seed 已通过逐边检查的非空路径。
 * @param bounds 世界边界，单位为米。
 * @param[in,out] options 启动时已校验的配置，仅在调整后仍合法时更新。
 * @return 切分可推进、框数未超限且最终配置有效时为真。
 */
inline bool configureLocalLimits(const std::vector<Vec3>& seed, const Bounds& bounds,
                                 SweepCorridor::Options& options) {
    if (seed.size() < 2) {
        return false;
    }
    const double pad = options.robot_radius + options.safety_margin + options.certificate_margin;
    Vec3 next = seed.front();
    double diagonal = 0;
    std::size_t boxes = 0;
    for (std::size_t index = 1; index < seed.size();) {
        if (++boxes > options.max_local_boxes) {
            return false;
        }
        const Vec3 start = next;
        if ((start - seed[index]).norm() > options.local_progress) {
            next = start + (seed[index] - start).normalized() * options.local_progress;
            if (next == start) {
                return false;
            }
        } else {
            next = seed[index++];
        }
        const Vec3 lower = (start.cwiseMin(next) - Vec3::Constant(options.local_range))
                               .cwiseMax(bounds.lower + Vec3::Constant(pad));
        const Vec3 upper = (start.cwiseMax(next) + Vec3::Constant(options.local_range))
                               .cwiseMin(bounds.upper - Vec3::Constant(pad));
        diagonal = std::max(diagonal, (upper - lower).norm());
    }
    auto adjusted = options;
    adjusted.max_radius = .5 * diagonal + .001;
    adjusted.max_offset = diagonal + .001;
    if (!adjusted.isValid()) {
        return false;
    }
    options = adjusted;
    return true;
}

/** Read-only adapter for GCOPTER's OMPL search. The reference clearance is
 * reserved during search only; the corridor uses the physical padding itself.
 * All closed search edges are checked against the declared obstacle geometry.
 */
class SearchMap {
 public:
  SearchMap(const ObstacleIndex& index, Bounds bounds, double padding)
      : index_(index), bounds_(std::move(bounds)), padding_(padding) {}

  bool query(const Vec3& p) const { return !segmentFree(p, p); }
  bool segmentFree(const Vec3& a, const Vec3& b) const {
    if (!a.allFinite() || !b.allFinite() || !std::isfinite(padding_) ||
        padding_ < 0)
      return false;
    for (const auto& p : {a, b})
      if ((p.array() <= bounds_.lower.array() + padding_).any() ||
          (p.array() >= bounds_.upper.array() - padding_).any())
        return false;
    return index_.segmentFree(a,b,padding_);
  }

 private:
  const ObstacleIndex& index_;
  Bounds bounds_;
  double padding_;
};
}  // namespace gcopter::direct
