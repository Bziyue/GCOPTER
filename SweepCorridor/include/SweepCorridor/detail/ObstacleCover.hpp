// SPDX-License-Identifier: MIT
#pragma once
#include "Certificates.hpp"
#include "ObstacleSeparation.hpp"
#include "LazyObstacles.hpp"
#include "Runtime.hpp"
#include "SolverMetrics.hpp"
#include "Types.hpp"
#include <memory>
#include <chrono>

namespace SweepCorridor::internal::cubic {
using detail::QueryCache;
using detail::ObstacleGroups;
using detail::obstacleGroups;
using detail::metricSphereNormal;
using detail::Failure;
using M2=Eigen::Matrix2d;
using V2=Eigen::Vector2d;
template<int D> struct GeometryPatch {
  int span;double begin=0,end=1;Curve<D,V9> controls;
  std::pair<GeometryPatch,GeometryPatch> halves() const {
    auto p=split<D>(controls);double mid=.5*(begin+end);
    return {{span,begin,mid,p.first},{span,mid,end,p.second}};
  }
};
// Valid for one seed/knots/bounds/options tuple. The generator owns a fresh
// layout per knot refinement, while changing geometry reuses these intervals.
// Dynamic support tests and separation planes are still computed each pass.
struct CoverLayout {
    struct Part {
        double begin, end;
        Bounds bounds;
    };
    struct Span {
        std::size_t begin, end;
        Vec3 lower, upper;
    };
    std::vector<Span> spans;
    std::vector<Part> parts;

    /**
     * @brief 按种子弧长切分局部框并映射到各段，推进停滞、超容量或超时即失败。
     * @param deadline 可选的生成预算，建框和分段共用。
     */
    CoverLayout(const std::vector<double>& breaks, const std::vector<Vec3>& seed, const Bounds& bounds,
                const GeometryOptions& options, const Deadline* deadline = nullptr) {
        constexpr std::size_t max_boxes = GeometryOptions::max_local_boxes;
        const double pad = options.robot_radius + options.safety_margin + options.certificate_margin;
        std::vector<detail::LocalBox> boxes;
        double length = 0;
        Vec3 next = seed.front();
        for (std::size_t index = 1; index < seed.size();) {
            if (deadline && boxes.size() % 1024 == 0) {
                deadline->check();
            }
            const Vec3 start = next;
            const double remaining = (start - seed[index]).norm();
            if (remaining > options.local_progress) {
                next = start + (seed[index] - start).normalized() * options.local_progress;
            } else {
                next = seed[index++];
            }
            const double end = length + (next - start).norm();
            if (!(end > length) || !std::isfinite(end)) {
                throw Failure{Status::InvalidInput, "local cover cannot advance"};
            }
            if (boxes.size() >= max_boxes ||
                remaining > options.local_progress * (max_boxes - boxes.size())) {
                throw Failure{Status::Capacity, "too many local cover boxes"};
            }
            const Vec3 lower = (start.cwiseMin(next) - Vec3::Constant(options.local_range))
                                   .cwiseMax(bounds.lower + Vec3::Constant(pad));
            const Vec3 upper = (start.cwiseMax(next) + Vec3::Constant(options.local_range))
                                   .cwiseMin(bounds.upper - Vec3::Constant(pad));
            boxes.push_back({length, end, {lower, upper}});
            length = end;
        }
        spans.resize(breaks.size() - 1);
        parts.reserve(spans.size() + boxes.size());
        std::size_t first_box = 0;
        for (std::size_t index = 0; index < spans.size(); ++index) {
            if (deadline && index % 1024 == 0) {
                deadline->check();
            }
            auto& span = spans[index];
            span.begin = parts.size();
            span.lower = Vec3::Constant(INFINITY);
            span.upper = -span.lower;
            const double start = breaks[index] * length;
            const double end = breaks[index + 1] * length;
            const double width = end - start;
            while (first_box < boxes.size() && boxes[first_box].end <= start) {
                ++first_box;
            }
            for (std::size_t part = first_box; part < boxes.size() && boxes[part].begin < end; ++part) {
                const auto& box = boxes[part];
                const double from = std::clamp((box.begin - start) / width, 0., 1.);
                const double to = std::clamp((box.end - start) / width, 0., 1.);
                if (to <= from) {
                    continue;
                }
                parts.push_back({from, to, box.bounds});
                span.lower = span.lower.cwiseMin(box.bounds.lower);
                span.upper = span.upper.cwiseMax(box.bounds.upper);
            }
            span.end = parts.size();
        }
    }
};
// The sphere separator uses the production BVH, metricSphereNormal and spatial
// packets. Only the polynomial control count and emission of raw planes differ.
template<int D> struct MapCover {
  using Patch=GeometryPatch<D>;
  const ObstacleIndex& map;const Bounds& bounds;const GeometryOptions& options;
  QueryCache& query_cache;CoverMetrics& timings;CoverMetrics::Primitives& metrics;
  Deadline& deadline;
  bool profile;
  const double voxel_half_width;
  double longitudinal_floor=0;
  double group_axis_limit=INFINITY;
  bool prefer_faces=false;
  std::vector<detail::SupportPlane> planes;
  LazyMetricOrder::Workspace workspace;
  std::vector<int> query_scratch;
  MapCover(const ObstacleIndex& m,const Bounds& b,const GeometryOptions& o,QueryCache& cache,
           CoverMetrics& t,Deadline& budget,bool profiling)
    :map(m),bounds(b),options(o),query_cache(cache),timings(t),metrics(t.primitives),deadline(budget),profile(profiling),voxel_half_width(m.voxelHalfWidth()){}
  void add(const Patch& p,const Vec3& n,double h,bool obstacle=false) {planes.push_back({p.span,p.begin,p.end,n,h,obstacle});}
  void limit(const Patch& p,const Vec3& n,double h,int depth=0) {
    if(supportBound<D>(p.controls,n,h)<=1e-9){add(p,n,h);return;}
    if(depth==options.certificate_depth)throw Failure{Status::InsufficientClearance,"continuous local/world bounds failed"};
    const auto halves=p.halves();limit(halves.first,n,h,depth+1);limit(halves.second,n,h,depth+1);
  }
  void pairCuts(const Patch& p, const std::vector<int>& ids,
                int depth) {
    if (ids.empty()) {
      ++metrics.certificate_leaves;
      return;
    }
    if(depth)deadline.check(); // The outer span already checked depth zero.
    Curve<D,Vec3> c;
    Curve<D,Mat32> m;
    for(int j=0;j<=D;++j){c[j]=p.controls[j].template head<3>();m[j]=shape(p.controls[j]);}
    const Vec3 cm = value<D>(c,.5);
    const Mat32 mm = value<D>(m,.5);
    Eigen::SelfAdjointEigenSolver<M2> eig(mm.transpose() * mm);
    const V2 lambda = eig.eigenvalues();
    if (eig.info() != Eigen::Success || !lambda.allFinite() ||
        lambda[0] <= 1e-24)
      throw Failure{Status::DegeneratePath,
                    "degenerate section in separator metric"};
    const M2 u = eig.eigenvectors();
    const Eigen::Matrix<double, 2, 3> transform = u.transpose() * mm.transpose();
    const Vec3 normal = mm.col(0).cross(mm.col(1)).normalized();
    const double short_axis=std::sqrt(lambda[0]);
    // Limit only the extra length supplied by a group of spans. The patch's
    // own chord always sets a geometric lower bound in the whitening metric.
    const double longitudinal =
        std::max({.5 * (c[D] - c[0]).norm(),options.min_radius,std::min(longitudinal_floor,group_axis_limit*short_axis)});
    const double min_scale = std::min(short_axis,longitudinal);
    const double pad = options.robot_radius + options.safety_margin +
                       options.certificate_margin;
    // Whitening is constant over this patch. Hoist all divisions out of the
    // obstacle loop. Equal-radius spheres have the same additive priority
    // offset, so ordering by the squared metric needs neither sqrt nor radius
    // division. These scores affect order only, never geometric acceptance.
    Eigen::Matrix3d metric;
    metric.topRows<2>() = lambda.cwiseInverse().asDiagonal() * transform;
    metric.row(2) = normal.transpose() / longitudinal;
    Eigen::Matrix3d rotation;
    rotation.topRows<2>() = lambda.cwiseSqrt().cwiseInverse().asDiagonal() *
                           transform;
    rotation.row(2) = normal.transpose();
    const Vec3 axes2(lambda[0], lambda[1], longitudinal * longitudinal);
    Vec3 face_scale=Vec3::Zero();
    if(prefer_faces) {
      face_scale=(mm.rowwise().squaredNorm().array()+
                  longitudinal*longitudinal*normal.array().square()).sqrt().inverse();
    }
    // 空间包按下界延迟排序，只有跨界包需要逐个核验实体。

    constexpr int block_size = ObstacleGroups::block_size;
    ObstacleGroups temporary;
    const ObstacleGroups* grouped;
    if (depth == 0 && query_cache.spans[p.span] >= 0)
      grouped = &query_cache.groups[query_cache.spans[p.span]];
    else {
      temporary = obstacleGroups(ids, map);
      grouped = &temporary;
    }
    // 子片段只在父段候选耗尽后处理，递归时仅 failed 列表需要独立存储。

    auto& blocks = workspace.blocks;
    blocks = grouped->blocks;
    const bool uniform_radius = grouped->uniform_radius;
    LazyMetricOrder lazy(workspace, ids, map, metric, cm, min_scale, pad, uniform_radius);
    int next = lazy.next();
    std::vector<int> failed;
    while (next >= 0) {
      deadline.obstacle();
      const int selected_block=next/block_size;
      auto& selected = blocks[selected_block];
      selected.alive &= ~(1ull << (next - selected.begin));
      lazy.changed(selected_block);
      const int id = ids[next];
      const auto& sphere = map.obstacles()[id];
      const Vec3 delta = sphere.center - cm;
      Vec3 n;
      double h, voxel_support=0;
      auto separate = [&](const Vec3& direction) {
        const double length = direction.norm();
        if (length <= 1e-12) return false;
        n = direction / length;
        voxel_support = voxel_half_width>0 ? map.supportExtent(id,n) : 0.;
        h = n.dot(sphere.center) - (voxel_half_width>0 ? voxel_support : sphere.radius) - pad;
        double support = -INFINITY;
        for (int j = 0; j <= D; ++j)
          support =
              std::max(support, n.dot(c[j]) + (m[j].transpose() * n).norm());
        return support < h - 1e-10;
      };
      const Vec3 radial=rotation.transpose()*metricSphereNormal(rotation*delta,axes2,sphere.radius+pad);
      bool separated=false;
      if(prefer_faces && radial.squaredNorm()>1e-24) {
        // Compare admissible homothetic growth of the metric ellipsoid. Flat
        // voxel faces often support a whole wall with one plane.
        Eigen::Index axis;
        const double face_radius=voxel_half_width>0?voxel_half_width:sphere.radius;
        const double face=((delta.cwiseAbs().array()-face_radius-pad)*
                           face_scale.array()).maxCoeff(&axis);
        const Vec3 face_normal=std::copysign(1.,delta[axis])*Vec3::Unit(axis);
        const double extent=std::sqrt((mm.transpose()*radial).squaredNorm()+
                                      std::pow(longitudinal*normal.dot(radial),2));
        const double radial_support=map.supportExtent(id,radial);
        const double gap=radial.dot(delta)-radial_support-pad*radial.norm();
        constexpr double face_preference = .98;
        const bool face_first = face * extent >= face_preference * gap;
        separated = face_first ? separate(face_normal) || separate(radial)
                               : separate(radial) || separate(face_normal);
      } else separated=separate(radial);
      if (!separated) {
        const V2 rhs = transform * delta;
        V2 v = rhs.cwiseQuotient(lambda);
        if (v.squaredNorm() > 1) {
          if (lambda[1] < 1.001 * lambda[0]) {
            v.normalize();
          } else {
            double lo = 0, hi = rhs.norm();
            for (int it = 0; it < 18; ++it) {
              const double t = .5 * (lo + hi);
              if ((rhs.array() / (lambda.array() + t)).matrix().squaredNorm() > 1)
                lo = t;
              else
                hi = t;
            }
            v = (rhs.array() / (lambda.array() + hi)).matrix();
          }
        }
        separated = separate(delta - mm * (u * v));
      }
      ++metrics.obstacle_pairs;
      next = -1;
      if (separated) {
        add(p, n, h, true);
        const Vec3 absolute = n.cwiseAbs();
        for (size_t block_id=0;block_id<blocks.size();++block_id) {
          auto& b=blocks[block_id];
          if (!b.alive) continue;
          const auto before=b.alive;
          const double projection = n.dot(b.center), extent = absolute.dot(b.half);
          // Only a whole-group exclusion needs this accumulated roundoff
          // allowance; ambiguous groups use the original sphere predicate.
          const double guard = 1e-10 + 32 * std::numeric_limits<double>::epsilon() *
              (absolute.dot(b.center.cwiseAbs() + b.half) + b.max_radius + pad + std::abs(h));
          const double max_support=voxel_half_width>0 ? voxel_support : b.max_radius;
          const double min_support=voxel_half_width>0 ? voxel_support : b.min_radius;
          if (projection - extent - max_support - pad >= h + guard) {
            b.alive = 0;
            b.nearest = -1;
            lazy.changed(int(block_id));
            continue;
          }
          if (projection + extent - min_support - pad >= h - guard) {
              // 跨界包仍逐个检查原始实体，只合并已证实位于分离面外的位掩码。

              unsigned long long removed = 0;
              for (auto bits = b.alive; bits; bits &= bits - 1) {
                  const int index = b.begin + __builtin_ctzll(bits);
                  const auto& other = map.obstacles()[ids[index]];
                  ++metrics.obstacle_pairs;
                  const double support = voxel_half_width > 0 ? voxel_support : other.radius;
                  const bool outside = n.dot(other.center) - support - pad >= h;
                  removed |= outside ? bits & -bits : 0;
              }
              b.alive &= ~removed;
          }
          if(before!=b.alive)lazy.changed(int(block_id));
        }
      } else {
        failed.push_back(id);
      }
      next=lazy.next();
    }
    timings.priority_evaluations+=lazy.evaluations;
    ++metrics.certificate_leaves;
    if (!failed.empty()) {
      if (depth >= options.certificate_depth)
        throw Failure{Status::InsufficientClearance,
                      "polynomial patch cannot be separated from an inflated obstacle"};
      const auto halves = p.halves();
      pairCuts(halves.first, failed, depth + 1);
      pairCuts(halves.second, failed, depth + 1);
    }
  }
  void boundsForSpan(const Patch& p,const CoverLayout& layout) {
    const double pad=options.robot_radius+options.safety_margin+options.certificate_margin;
    for(int axis=0;axis<3;++axis){limit(p,Vec3::Unit(axis),bounds.upper[axis]-pad);limit(p,-Vec3::Unit(axis),-bounds.lower[axis]-pad);}
    const auto& span=layout.spans[p.span];
    for(size_t j=span.begin;j<span.end;++j) {
      const auto& box=layout.parts[j];
      const Patch part{p.span,box.begin,box.end,restrictCurve<D>(p.controls,box.begin,box.end)};
      for(int axis=0;axis<3;++axis){limit(part,Vec3::Unit(axis),box.bounds.upper[axis]);limit(part,-Vec3::Unit(axis),-box.bounds.lower[axis]);}
    }
  }
    void obstaclesForSpan(const Patch& patch, const CoverLayout& layout) {
        const auto& span = layout.spans[patch.span];
        const double pad = options.robot_radius + options.safety_margin + options.certificate_margin;
        ++timings.reused_cover_spans;
        StageTimer timer(profile);
        const auto& ids = query_cache.query(patch.span, span.lower - Vec3::Constant(pad),
                                            span.upper + Vec3::Constant(pad), map, query_scratch);
        timings.query_ms += timer.elapsed();
        timer.restart();
        pairCuts(patch, ids, 0);
        timings.separation_ms += timer.elapsed();
    }
  void build(const Geometry& g,const CoverLayout& layout) {
    StageTimer total(profile);
    for(int i=0;i<int(g.pieces());++i) {
      deadline.check();const Patch p{i,0,1,g.curve(i)};
      boundsForSpan(p,layout);
      obstaclesForSpan(p,layout);
    }
    timings.total_ms+=total.elapsed();
  }
};
inline std::vector<detail::SupportPlane> mapCover(const Geometry& g,const ObstacleIndex& map,
    const Bounds& bounds,const GeometryOptions& options,QueryCache& cache,CoverMetrics& metrics,
    Deadline& deadline,const CoverLayout& layout,bool profile=false) {
  MapCover<3> c(map,bounds,options,cache,metrics,deadline,profile);c.build(g,layout);return c.planes;
}
}
