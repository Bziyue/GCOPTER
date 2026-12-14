// SPDX-License-Identifier: MIT
#include "demo_comparison.hpp"
#include "corridor_benchmark_common.hpp"
namespace demo_comparison {
FiriCorridor buildFiri(const std::vector<Vec3>& seed,const SweepCorridor::ObstacleIndex& map,
                      const SweepCorridor::Bounds& bounds,const SweepCorridor::Options& options) {
  std::vector<Vec3> points;points.reserve(map.obstacles().size());
  for(const auto& s:map.obstacles())points.push_back(s.center);
  auto raw=generateFiri(seed,points,bounds,map.obstacles().front().radius,
                       options.robot_radius+options.safety_margin,options.local_range,
                       options.local_progress,options.certificate_margin,options.budget_ms);
  FiriCorridor result;result.polys=std::move(raw.polys);result.milliseconds=raw.total_ms;
  for(const auto& h:result.polys) {
    Eigen::Matrix3Xd vertices;
    if(!geo_utils::enumerateVs(h,vertices)||vertices.cols()<4)
      throw std::runtime_error("FIRI polytope has no interior");
    quickhull::QuickHull<double> hull;
    const auto mesh=hull.getConvexHull(vertices.data(),vertices.cols(),false,true);
    const auto& indices=mesh.getIndexBuffer();
    for(size_t i=0;i<indices.size();i+=3) {
      for(int k=0;k<3;++k)result.triangles.push_back(vertices.col(indices[i+k]));
    }
    // Draw true polytope edges; omit the diagonals used to triangulate faces.
    for(int i=0;i<vertices.cols();++i)for(int j=i+1;j<vertices.cols();++j) {
      int shared=0;
      for(int k=0;k<h.rows();++k)
        if(std::abs(h.row(k).head<3>().dot(vertices.col(i))+h(k,3))<1e-5 &&
           std::abs(h.row(k).head<3>().dot(vertices.col(j))+h(k,3))<1e-5)++shared;
      if(shared>=2){result.edges.push_back(vertices.col(i));result.edges.push_back(vertices.col(j));}
    }
  }
  return result;
}
} // namespace demo_comparison
