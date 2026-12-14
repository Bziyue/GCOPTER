// SPDX-License-Identifier: MIT
#pragma once
#include <SweepCorridor.hpp>
#include "TrajectoryOptComponents/SFCCommonTypes.hpp"
namespace demo_comparison {
using Vec3=SweepCorridor::Vec3;
struct FiriCorridor {
  traj_opt_components::PolyhedraH polys;
  std::vector<Vec3> triangles,edges;
  double milliseconds=0;
};
FiriCorridor buildFiri(const std::vector<Vec3>& seed,const SweepCorridor::ObstacleIndex& map,
                      const SweepCorridor::Bounds& bounds,const SweepCorridor::Options& options);
} // namespace demo_comparison
