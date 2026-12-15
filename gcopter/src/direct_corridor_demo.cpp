// SPDX-License-Identifier: MIT
#include <ompl/util/RandomNumbers.h>
#include <unistd.h>

#include <Eigen/Eigenvalues>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <geometry_msgs/msg/point_stamped.hpp>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <iomanip>
#include <nav_msgs/msg/path.hpp>
#include "demo_comparison.hpp"
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <sstream>
#include <std_msgs/msg/empty.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <std_msgs/msg/string.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include "gcopter/direct_search_map.hpp"
#include "gcopter/sfc_gen.hpp"
#include "gcopter/voxel_map.hpp"
#include <SweepCorridor.hpp>
#include <SmoothUnion/SmoothUnion.hpp>
#include "smooth_union_mesh.hpp"

using namespace SweepCorridor;
using namespace gcopter::direct;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;
using Marker = visualization_msgs::msg::Marker;
using Markers = visualization_msgs::msg::MarkerArray;
namespace {
namespace sc = SweepCorridor;
void writeNative(const sc::Corridor& c,const fs::path& path) {
  std::ofstream f(path);f<<std::setprecision(17)<<"degree,u0,u1,cx,cy,cz,m00,m10,m20,m01,m11,m21\n";
  for(std::size_t i=0;i<c.controls().size();++i){f<<c.degree<<','<<c.knots()[i/(c.degree+1)]<<','<<c.knots()[i/(c.degree+1)+1];
    for(double v:c.controls()[i]) { f<<','<<v; }
    f<<'\n';}
}
double milliseconds(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
geometry_msgs::msg::Point point(const Vec3& p) {
  geometry_msgs::msg::Point m;
  m.x = p.x();
  m.y = p.y();
  m.z = p.z();
  return m;
}
void writePoints(const fs::path& path, const std::vector<Vec3>& p) {
  std::ofstream out(path);
  out << std::setprecision(17);
  for (const auto& v : p) out << v.transpose() << '\n';
  out.close();
  if (!out) throw std::runtime_error("snapshot write failed");
}

/**
 * @brief 复核侵蚀后的首尾多面体是否仍包含种子端点。
 * @param firi 已归一化半空间的 FIRI 走廊。
 * @param seed 已通过搜索检查的非空折线（米）。
 * @return 首尾端点到所有对应平面的有向距离均不超过容差时为真。
 */
bool coversEndpoints(const demo_comparison::FiriCorridor& firi, const std::vector<Vec3>& seed) {
    const auto contains = [](const Eigen::MatrixX4d& poly, const Vec3& point) {
        constexpr double tolerance = 1e-5;
        return poly.rows() > 0 && ((poly.leftCols<3>() * point + poly.col(3)).array() <= tolerance).all();
    };
    return !firi.polys.empty() && contains(firi.polys.front(), seed.front()) &&
           contains(firi.polys.back(), seed.back());
}

/** @brief 对齐本次请求的几何约束和单次预算，保留 W 的独立探索参数。 */
SmoothUnion::Options smoothOptions(const sc::Options& options) {
    SmoothUnion::Options smooth;
    smooth.robot_radius = options.robot_radius;
    smooth.safety_margin = options.safety_margin;
    smooth.certificate_margin = options.certificate_margin;
    smooth.local_range = options.local_range;
    smooth.local_progress = options.local_progress;
    smooth.budget_ms = options.budget_ms;
    return smooth;
}

/** @brief 将生成器异常转换为该算法独立的失败结果，保留本次耗时。 */
template <typename Generate>
auto generateSafely(Generate generate) {
    const auto start = Clock::now();
    try {
        return generate();
    } catch (const std::exception& error) {
        decltype(generate()) failed;
        failed.status = decltype(failed.status)::NumericalFailure;
        failed.message = error.what();
        failed.metrics.total_ms = milliseconds(start);
        return failed;
    }
}

/**
 * @brief 判断初始样条阶数是否为受支持的 3、5、7 阶。
 * @param order 待校验的多项式阶数。
 * @return 为 3、5 或 7 时返回真。
 */
bool isSupportedSplineOrder(int order) {
    return order == 3 || order == 5 || order == 7;
}

/**
 * @brief 将受支持的样条阶数（3、5、7）映射为固定槽位下标（0、1、2）。
 * @param order 合法的多项式阶数（3、5 或 7）。
 * @return 对应的数组下标；非法阶数回退返回五阶槽位 1。
 */
std::size_t splineOrderSlot(int order) {
    if (order == 3) {
        return 0;
    }
    if (order == 7) {
        return 2;
    }
    return 1;
}

/**
 * @brief 按指定阶数采样通过双认证的初始样条，接缝只输出一次。
 * @tparam Order 多项式次数，支持 3、5、7。
 * @param[in] corridor 与地图同一世界系的只读走廊。
 * @return 自有世界坐标点列（米），初始化失败或未获证时返回主单元保护折线，空走廊返回空列。
 */
template <int Order>
std::vector<Vec3> sampleInitialSpline(const SmoothUnion::Corridor& corridor) {
    if (corridor.empty()) {
        return {};
    }

    // 初始化失败或未通过连续认证时，回退至主单元保护折线以保证可视化不消失。
    std::vector<Vec3> guide{corridor.cells().front().first};
    const auto initial = SmoothUnion::initializeSpline<Order>(corridor);
    if (!initial || !initial.feasible) {
        for (std::size_t index = 0; index < corridor.primaryCellCount(); ++index) {
            guide.push_back(corridor.cells()[index].last);
        }
        return guide;
    }

    // 按弦长控制显示密度，段末使用精确航点避免求值舍入偏移。
    constexpr double spacing_m = 0.1;
    constexpr double min_steps = 8;
    constexpr double max_steps = 128;
    for (const auto piece : initial.spline.polynomial()) {
        const auto index = piece.index();
        const auto& end = initial.waypoints[index + 1];
        const double length_m = (end - initial.waypoints[index]).norm();
        const int steps = static_cast<int>(std::clamp(std::ceil(length_m / spacing_m), min_steps, max_steps));
        for (int step = 1; step < steps; ++step) {
            guide.push_back(piece.evaluateLocal(piece.duration() * (static_cast<double>(step) / steps)));
        }
        guide.push_back(end);
    }
    return guide;
}
}  // namespace

class DirectDemo final : public rclcpp::Node {
 public:
  /** @brief 读取并校验主库配置及演示节点特有的搜索、地图和高度参数。 */
  DirectDemo() : Node("direct_demo") {
    frame_ = declare_parameter<std::string>("frame", "odom");
    resolution_ = declare_parameter<double>("resolution", .25);
    const auto b = declare_parameter<std::vector<double>>(
        "bounds", {-25, -25, 0, 25, 25, 5});
    if (b.size() != 6)
      throw std::invalid_argument("bounds needs lower xyz, upper xyz");
    bounds_ = {Vec3(b[0], b[1], b[2]), Vec3(b[3], b[4], b[5])};
    options_.robot_radius = declare_parameter<double>("robot_radius", .2);
    options_.safety_margin = declare_parameter<double>("safety_margin", .05);
    options_.certificate_margin = declare_parameter<double>("certificate_margin", .002);
    options_.min_radius = declare_parameter<double>("min_radius", .03);
    options_.max_radius = declare_parameter<double>("max_radius", 1.5);
    options_.control_spacing = declare_parameter<double>("control_spacing", .4);
    options_.max_offset = declare_parameter<double>("max_offset", 1.5);
    options_.local_range = declare_parameter<double>("local_range", 3.);
    options_.local_progress = declare_parameter<double>("local_progress", 7.);
    options_.frame_smoothing=1.5;
    options_.certificate_depth = declare_parameter<int>("certificate_depth", 9);
    options_.budget_ms = declare_parameter<double>("corridor_budget_ms", 1000.);
    reference_clearance_ = declare_parameter<double>("reference_clearance", .2);
    search_timeout_ = declare_parameter<double>("search_timeout", .5);
    search_range_ = declare_parameter<double>("search_range", 2.);
    height_mode_ = declare_parameter<std::string>("height_mode", "fixed");
    height_ = declare_parameter<double>("height", 2.5);
    spline_order_ = declare_parameter<int>("spline_order", 5);
    if (!bounds_.lower.allFinite() || !bounds_.upper.allFinite() ||
        (bounds_.upper.array() <= bounds_.lower.array()).any() ||
        !std::isfinite(resolution_) || resolution_ <= 0 ||
        !options_.isValid() || options_.local_progress < 1e-6 ||
        !std::isfinite(reference_clearance_) || reference_clearance_ < 0 ||
        !std::isfinite(search_timeout_) || search_timeout_ <= 0 ||
        !std::isfinite(search_range_) || search_range_ <= 0 ||
        !std::isfinite(height_) ||
        (height_mode_ != "fixed" && height_mode_ != "arrow"))
      throw std::invalid_argument(
          "invalid demo geometry/search/height parameters");
    if (!isSupportedSplineOrder(spline_order_)) {
      throw std::invalid_argument("spline_order must be 3, 5, or 7");
    }
    const Vec3 dimensions =
        ((bounds_.upper - bounds_.lower) / resolution_).array().ceil().matrix();
    if (dimensions.prod() > 10000000)
      throw std::invalid_argument("map exceeds ten million voxels");
    dims_ = dimensions.cast<int>();
    const auto seed = declare_parameter<int>("search_seed", 7);
    if (seed <= 0) throw std::invalid_argument("search_seed must be positive");
    ompl::RNG::setSeed(seed);
    const std::string root = declare_parameter<std::string>(
        "output_dir", "/tmp/gcopter_direct_demo");
    const auto stamp =
        std::chrono::system_clock::now().time_since_epoch().count();
    session_ = fs::path(root) / ("run_" + std::to_string(stamp) + "_" +
                                 std::to_string(getpid()));
    fs::create_directories(session_);
    declare_parameter<std::string>("session_dir", session_.string());
    const auto qos = rclcpp::QoS(1).reliable().transient_local();
    firi_pub_=create_publisher<Markers>("~/firi_corridor",qos);
    comparison_pub_=create_publisher<std_msgs::msg::String>("~/comparison",qos);
    corridor_pub_ = create_publisher<Markers>("~/corridor", qos);
    smooth_pub_ = create_publisher<Markers>("~/smooth_union_corridor", qos);
    guide_pub_ = create_publisher<nav_msgs::msg::Path>("~/smooth_union_guide", qos);
    spline_pubs_[0] = create_publisher<nav_msgs::msg::Path>("~/smooth_union_spline_3", qos);
    spline_pubs_[1] = create_publisher<nav_msgs::msg::Path>("~/smooth_union_spline_5", qos);
    spline_pubs_[2] = create_publisher<nav_msgs::msg::Path>("~/smooth_union_spline_7", qos);
    param_cb_ = add_on_set_parameters_callback(
        [this](const std::vector<rclcpp::Parameter>& params) {
            return onParametersSet(params);
        });
    sections_pub_ = create_publisher<Markers>("~/cross_sections", qos);
    map_surface_pub_ = create_publisher<Markers>("~/map_surface", qos);
    selection_pub_ = create_publisher<Markers>("~/selection", qos);
    seed_pub_ = create_publisher<nav_msgs::msg::Path>("~/seed", qos);
    reference_pub_ = create_publisher<nav_msgs::msg::Path>("~/reference", qos);
    controls_pub_ =
        create_publisher<std_msgs::msg::Float64MultiArray>("~/controls", qos);
    status_pub_ = create_publisher<std_msgs::msg::String>("~/status", qos);
    metrics_pub_ = create_publisher<std_msgs::msg::String>("~/metrics", qos);
    map_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        "/voxel_map", rclcpp::QoS(1),
        [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) {
          onMap(msg);
        });
    goal_sub_ = create_subscription<geometry_msgs::msg::PoseStamped>(
        "/move_base_simple/goal", 10,
        [this](geometry_msgs::msg::PoseStamped::ConstSharedPtr msg) {
          select(msg->header.frame_id, posePoint(msg->pose), false);
        });
    start_sub_ =
        create_subscription<geometry_msgs::msg::PoseWithCovarianceStamped>(
            "/initialpose", 10,
            [this](geometry_msgs::msg::PoseWithCovarianceStamped::ConstSharedPtr
                       msg) {
              select(msg->header.frame_id, posePoint(msg->pose.pose), true);
            });
    click_sub_ = create_subscription<geometry_msgs::msg::PointStamped>(
        "/clicked_point", 10,
        [this](geometry_msgs::msg::PointStamped::ConstSharedPtr msg) {
          select(msg->header.frame_id,
                 Vec3(msg->point.x, msg->point.y, msg->point.z), false);
        });
    reset_sub_ = create_subscription<std_msgs::msg::Empty>(
        "~/reset", 10, [this](std_msgs::msg::Empty::ConstSharedPtr) {
          endpoints_.clear();
          clearOutput();
          status(map_ ? "WAITING_FOR_START" : "WAITING_FOR_MAP");
        });
    status("WAITING_FOR_MAP");
    comparisonState("EMPTY");
    RCLCPP_INFO(get_logger(), "session_dir=%s", session_.c_str());
    RCLCPP_INFO(get_logger(), "H3 / W / FIRI; local_range=%.2f m", options_.local_range);
  }

 private:
  Vec3 posePoint(const geometry_msgs::msg::Pose& pose) const {
    double z = height_;
    if (height_mode_ == "arrow") {
      const double inset = options_.robot_radius + options_.safety_margin +
                           reference_clearance_ + resolution_;
      z = bounds_.lower.z() + inset +
          std::clamp(std::abs(pose.orientation.z), 0., 1.) *
              (bounds_.upper.z() - bounds_.lower.z() - 2 * inset);
    }
    return {pose.position.x, pose.position.y, z};
  }
  Marker baseMarker(const std::string& name, int id, int type) const {
    Marker m;
    m.header.frame_id = frame_;
    m.header.stamp = now();
    m.ns = name;
    m.id = id;
    m.type = type;
    m.action = Marker::ADD;
    m.pose.orientation.w = 1;
    return m;
  }
  /** @brief 状态话题始终发布 JSON，完成时与本次请求的指标文件一致。 */
  void status(const std::string& state, const std::string& report = {}) {
    std_msgs::msg::String out;
    out.data = report.empty() ? "{\"status\":\"" + state + "\",\"request\":" +
                                    std::to_string(request_) + "}" : report;
    status_pub_->publish(out);
    RCLCPP_INFO(get_logger(), "%s request=%d", state.c_str(), request_);
    Markers markers;
    Marker clear;
    clear.action = Marker::DELETEALL;
    markers.markers.push_back(clear);
    for (std::size_t i = 0; i < endpoints_.size(); ++i) {
      auto m = baseMarker("selection", i, Marker::SPHERE);
      m.pose.position = point(endpoints_[i]);
      m.scale.x = m.scale.y = m.scale.z = .55;
      m.color.a = 1;
      m.color.r = i == 0 ? .10 : .91;
      m.color.g = i == 0 ? .63 : .34;
      m.color.b = i == 0 ? .46 : .29;
      markers.markers.push_back(m);
      auto pin = baseMarker("pins", i, Marker::LINE_LIST);
      pin.scale.x = .025;
      pin.color = m.color;
      pin.color.a = .65;
      Vec3 ground = endpoints_[i];
      ground.z() = bounds_.lower.z() + .03;
      pin.points = {point(ground), point(endpoints_[i])};
      markers.markers.push_back(pin);
      auto foot = baseMarker("footprints", i, Marker::CYLINDER);
      foot.pose.position = point(ground);
      foot.scale.x = foot.scale.y = .8;
      foot.scale.z = .035;
      foot.color = m.color;
      foot.color.a = .4;
      markers.markers.push_back(foot);
      auto label = baseMarker("endpoint_labels", i, Marker::TEXT_VIEW_FACING);
      label.pose.position = point(endpoints_[i] + Vec3(0, 0, .75));
      label.scale.z = .38;
      label.color = m.color;
      label.text = i == 0 ? "START" : "GOAL";
      markers.markers.push_back(label);
    }
    selection_pub_->publish(markers);
  }
  /**
   * @brief 独立执行一路发布或清理，捕获消息构造、传输和文件操作异常。
   * @param channel 日志中的输出名称。
   * @param action 本次输出操作。
   * @return 操作完整执行时为真，失败不阻断其他通道。
   */
  template <typename Action>
  bool publishSafely(const char* channel, Action action) {
    try {
        action();
        return true;
    } catch (const std::exception& error) {
        RCLCPP_WARN(get_logger(), "%s: %s", channel, error.what());
    } catch (...) {
        RCLCPP_WARN(get_logger(), "%s: unknown exception", channel);
    }
    return false;
  }

  /**
   * @brief 清除单个持久化 Marker 话题，不触碰其他走廊。
   * @param publisher 需要撤销结果的发布器。
   * @return 无返回值；清理异常仅记录日志。
   */
  void clearMarkers(const rclcpp::Publisher<Markers>::SharedPtr& publisher) {
    publishSafely("clear markers", [&] {
        Markers markers;
        auto& clear = markers.markers.emplace_back();
        clear.header.frame_id = frame_;
        clear.header.stamp = now();
        clear.action = Marker::DELETEALL;
        publisher->publish(markers);
    });
  }

  void clearOutput() {
    comparisonState("EMPTY");
    clearMarkers(corridor_pub_);
    clearMarkers(smooth_pub_);
    clearMarkers(firi_pub_);
    clearMarkers(sections_pub_);
    const auto empty = pathMessage({});
    seed_pub_->publish(empty);
    reference_pub_->publish(empty);
    publishSafely("clear W guide", [&] {
        guide_pub_->publish(empty);
        for (const auto& publisher : spline_pubs_) {
            publisher->publish(empty);
        }
        last_smooth_splines_ = {};
    });
    controls_pub_->publish(std_msgs::msg::Float64MultiArray());
    metrics_pub_->publish(std_msgs::msg::String());
  }
  void publishMapSurface(const voxel_map::VoxelMap& voxels) {
    // Render only exposed voxel faces, without box edges or internal faces.
    // Planning continues to use every occupied voxel in the original map.
    Markers out;
    Marker clear;
    clear.action = Marker::DELETEALL;
    out.markers.push_back(clear);
    std::array<Marker, 6> faces;
    const std::array<double, 6> shade{{.96, .92, .98, .94, 1.04, .90}};
    for (int f = 0; f < 6; ++f) {
      faces[f] = baseMarker("environment", f, Marker::TRIANGLE_LIST);
      faces[f].scale.x = faces[f].scale.y = faces[f].scale.z = 1;
      faces[f].color.r = .78 * shade[f];
      faces[f].color.g = .82 * shade[f];
      faces[f].color.b = .87 * shade[f];
      faces[f].color.a = 1;
    }
    const auto& cells = voxels.getVoxels();
    const std::array<int, 3> stride{{1, dims_.x(), dims_.x() * dims_.y()}};
    const double half = .5 * resolution_;
    for (std::size_t k = 0; k < cells.size(); ++k) {
      if (!cells[k]) continue;
      const int z = k / stride[2], rest = k - z * stride[2];
      const Eigen::Vector3i ijk(rest % dims_.x(), rest / dims_.x(), z);
      const Vec3 center = voxels.posI2D(ijk);
      for (int axis = 0; axis < 3; ++axis) {
        const int u = (axis + 1) % 3, v = (axis + 2) % 3;
        for (int side = 0; side < 2; ++side) {
          const int sign = side == 0 ? 1 : -1;
          const int neighbor = ijk[axis] + sign;
          if (neighbor >= 0 && neighbor < dims_[axis] &&
              cells[static_cast<std::ptrdiff_t>(k) + sign * stride[axis]])
            continue;
          Vec3 face = center;
          face[axis] += sign * half;
          const Vec3 du = Vec3::Unit(u) * half, dv = Vec3::Unit(v) * half;
          std::array<Vec3, 4> corners{{face - du - dv, face + du - dv,
                                       face + du + dv, face - du + dv}};
          if (sign < 0) std::swap(corners[1], corners[3]);
          auto& points = faces[2 * axis + side].points;
          for (int j : {0, 1, 2, 0, 2, 3}) points.push_back(point(corners[j]));
        }
      }
    }
    for (auto& face : faces) {
      // Vertex colors use unlit shading in RViz. Opaque exterior faces avoid
      // both black lighting bands and stacked transparent voxel contours.
      face.colors.assign(face.points.size(), face.color);
      out.markers.push_back(std::move(face));
    }
    map_surface_pub_->publish(out);
  }
  void onMap(sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) {
    // mockamap republishes an immutable map at 1 Hz. Identical payloads must
    // not rebuild the BVH, reset selection or erase a displayed result.
    if (last_map_ && msg->header.frame_id == last_map_->header.frame_id &&
        msg->width == last_map_->width && msg->height == last_map_->height &&
        msg->point_step == last_map_->point_step &&
        msg->row_step == last_map_->row_step &&
        msg->is_bigendian == last_map_->is_bigendian &&
        msg->fields == last_map_->fields && msg->data == last_map_->data)
      return;
    endpoints_.clear();
    clearOutput();
    map_.reset();
    smooth_map_.reset();
    last_map_.reset();
    const auto start = Clock::now();
    try {
      if (msg->header.frame_id != frame_ || msg->is_bigendian ||
          msg->width == 0 || msg->height == 0 || msg->point_step == 0 ||
          std::uint64_t(msg->row_step) * msg->height != msg->data.size() ||
          std::uint64_t(msg->width) * msg->point_step != msg->row_step ||
          std::uint64_t(msg->width) * msg->height > 4000000)
        throw std::runtime_error("map frame/layout/size invalid");
      for (const std::string name : {"x", "y", "z"}) {
        auto f =
            std::find_if(msg->fields.begin(), msg->fields.end(),
                         [&](const auto& field) { return field.name == name; });
        if (f == msg->fields.end() ||
            f->datatype != sensor_msgs::msg::PointField::FLOAT32 ||
            f->count != 1 || std::uint64_t(f->offset) + 4 > msg->point_step)
          throw std::runtime_error("map requires FLOAT32 xyz");
      }
      voxel_map::VoxelMap voxels(dims_, bounds_.lower, resolution_);
      sensor_msgs::PointCloud2ConstIterator<float> x(*msg, "x"), y(*msg, "y"),
          z(*msg, "z");
      for (; x != x.end(); ++x, ++y, ++z) {
        Vec3 p(*x, *y, *z);
        if (p.allFinite() && (p.array() >= bounds_.lower.array()).all() &&
            (p.array() < bounds_.upper.array()).all())
          voxels.setOccupied(p);
      }
      std::vector<Vec3> centers;
      const auto& cells = voxels.getVoxels();
      for (std::size_t k = 0; k < cells.size(); ++k)
        if (cells[k]) {
          const int z = k / (dims_.x() * dims_.y()),
                    rest = k - z * dims_.x() * dims_.y();
          const Vec3 p = voxels.posI2D(
              Eigen::Vector3i(rest % dims_.x(), rest / dims_.x(), z));
          centers.push_back(p);
        }
      if (centers.empty()) throw std::runtime_error("empty occupied map");
      map_ = std::make_shared<ObstacleIndex>(
          ObstacleIndex::fromOccupiedVoxels(centers, resolution_));
      smooth_map_ = std::make_shared<SmoothUnion::ObstacleMap>(
          SmoothUnion::ObstacleMap::fromOccupiedVoxels(centers, resolution_));
      ++map_version_;
      map_ms_ = milliseconds(start);
      writePoints(session_ / ("map_" + std::to_string(map_version_) + ".xyz"),
                  centers);
      last_map_ = std::move(msg);
      publishMapSurface(voxels);
      status("WAITING_FOR_START");
    } catch (const std::exception& e) {
      map_.reset();
      smooth_map_.reset();
      Markers clear;
      clear.markers.resize(1);
      clear.markers.front().action = Marker::DELETEALL;
      map_surface_pub_->publish(clear);
      RCLCPP_WARN(get_logger(), "Invalid map: %s", e.what());
      status("INVALID_MAP");
    }
  }
  void select(const std::string& frame, const Vec3& p, bool explicit_start) {
    if (!map_) {
      status("WAITING_FOR_MAP");
      return;
    }
    clearOutput();
    if (explicit_start || endpoints_.size() == 2) endpoints_.clear();
    SearchMap search(
        *map_, bounds_,
        options_.robot_radius + options_.safety_margin + reference_clearance_);
    if (frame != frame_ || search.query(p)) {
      status("INVALID_POINT");
      return;
    }
    if (endpoints_.size() == 1 && (p - endpoints_.front()).norm() < 1e-5) {
      status("INVALID_POINT");
      return;
    }
    endpoints_.push_back(p);
    if (endpoints_.size() == 1) {
      status("WAITING_FOR_GOAL");
      return;
    }
    plan(search);
  }
  nav_msgs::msg::Path pathMessage(const std::vector<Vec3>& points) const {
    nav_msgs::msg::Path path;
    path.header.frame_id = frame_;
    path.header.stamp = now();
    for (const auto& p : points) {
      geometry_msgs::msg::PoseStamped pose;
      pose.header = path.header;
      pose.pose.position = point(p);
      pose.pose.orientation.w = 1;
      path.poses.push_back(pose);
    }
    return path;
  }
  /** @brief 搜索种子并复核自动调整后的配置，仅对合法请求生成和比较走廊。 */
  void plan(const SearchMap& search) {
    const auto begin = Clock::now();
    const auto id = ++request_;
    const fs::path dir = session_ / ("request_" + std::to_string(id));
    fs::create_directories(dir);
    status("SEARCHING");
    std::vector<Vec3> seed;
    const double cost = sfc_gen::planPath(
        endpoints_[0], endpoints_[1], bounds_.lower, bounds_.upper, &search,
        search_timeout_, seed,
        [&](const Vec3& a, const Vec3& b) { return search.segmentFree(a, b); },
        search_range_);
    const double search_ms = milliseconds(begin);
    std::string outcome = "SEARCH_FAILED";
    bool valid_seed = std::isfinite(cost) && seed.size() >= 2 &&
                      (seed.front() - endpoints_[0]).norm() < 1e-7 &&
                      (seed.back() - endpoints_[1]).norm() < 1e-7;
    for (std::size_t index = 1; valid_seed && index < seed.size(); ++index) {
        if (!search.segmentFree(seed[index - 1], seed[index])) {
            outcome = "SEARCH_EDGE_COLLISION";
            valid_seed = false;
        }
    }
    sc::Options request_options = options_;
    sc::Result result;
    SmoothUnion::Result smooth;
    std::string w_status = "NOT_RUN";
    demo_comparison::FiriCorridor firi;
    std::string firi_status = "NOT_RUN";
    if (valid_seed) {
        status("GENERATING");
        seed_pub_->publish(pathMessage(seed));
        if (configureLocalLimits(seed, bounds_, request_options)) {
            result = generateSafely([&] {
                return sc::Generator(request_options).generate(seed, *map_, bounds_);
            });
        } else {
            result.status = sc::Status::InvalidInput;
            result.message = "invalid automatic corridor limits";
        }
        outcome = result ? "PASS" : sc::statusName(result.status);
        if (!result) {
            RCLCPP_WARN(get_logger(), "H3: %s", result.message.c_str());
        }

        smooth = generateSafely([&] {
            const SmoothUnion::Bounds world{bounds_.lower, bounds_.upper};
            return SmoothUnion::Generator(smoothOptions(request_options)).generate(seed, *smooth_map_, world);
        });
        w_status = SmoothUnion::statusName(smooth.status);
        if (!smooth) {
            RCLCPP_WARN(get_logger(), "W: %s", smooth.message.c_str());
        }

        const auto firi_start = Clock::now();
        try {
            firi = demo_comparison::buildFiri(seed, *map_, bounds_, request_options);
            if (firi.milliseconds > request_options.budget_ms) {
                firi_status = "TIMEOUT";
            } else if (firi.polys.empty() || firi.triangles.empty()) {
                firi_status = "EMPTY";
            } else {
                firi_status = coversEndpoints(firi, seed) ? "SUCCESS" : "ENDPOINT_OUTSIDE";
            }
        } catch (const std::exception& error) {
            firi.milliseconds = milliseconds(firi_start);
            firi_status = "FAILED";
            RCLCPP_WARN(get_logger(), "FIRI: %s", error.what());
        }
    }
    double length = 0;
    int turns = 0;
    double lowz = 1e9, highz = -1e9;
    for (std::size_t k = 0; k < seed.size(); ++k) {
      lowz = std::min(lowz, seed[k].z());
      highz = std::max(highz, seed[k].z());
      if (k) length += (seed[k] - seed[k - 1]).norm();
      if (k > 1) {
        Vec3 a = seed[k - 1] - seed[k - 2], b = seed[k] - seed[k - 1];
        if (a.norm() > 1e-8 && b.norm() > 1e-8 &&
            a.normalized().dot(b.normalized()) < std::cos(std::acos(-1.) / 6))
          ++turns;
      }
    }
    double min_axis = 0, median_minor = 0, median_major = 0;
    const auto rendering_start = Clock::now();
    bool firi_ready = false;
    if (firi_status == "SUCCESS") {
        firi_ready = publishSafely("FIRI surface", [&] { publishFiri(firi); });
        if (!firi_ready) {
            firi_status = "RENDER_FAILED";
            clearMarkers(firi_pub_);
        }
    }
    std::size_t w_triangles = 0;
    double w_mesh_ms = 0;
    if (smooth) {
        const auto mesh_start = Clock::now();
        const bool published = publishSafely("W surface/guide", [&] {
            auto mesh = smooth_mesh::extract(smooth.corridor);
            w_mesh_ms = milliseconds(mesh_start);
            if (mesh.points.empty()) {
                throw std::runtime_error("empty zero isosurface");
            }
            // 同步采样 3/5/7 阶初始样条供 RViz 同屏对比，主 guide 话题输出当前选中阶数。
            std::array<std::vector<Vec3>, 3> sampled_splines{
                sampleInitialSpline<3>(smooth.corridor),
                sampleInitialSpline<5>(smooth.corridor),
                sampleInitialSpline<7>(smooth.corridor)};
            const auto& guide = sampled_splines[splineOrderSlot(spline_order_)];
            writePoints(dir / "w_guide.xyz", guide);
            auto path = pathMessage(guide);
            mesh.header = path.header;
            Markers surface;
            surface.markers.push_back(std::move(mesh));
            smooth_pub_->publish(surface);
            guide_pub_->publish(path);
            for (std::size_t slot = 0; slot < spline_pubs_.size(); ++slot) {
                spline_pubs_[slot]->publish(pathMessage(sampled_splines[slot]));
            }
            last_smooth_splines_ = std::move(sampled_splines);
            w_triangles = surface.markers.front().points.size() / 3;
        });
        if (!published) {
            if (w_mesh_ms == 0) {
                w_mesh_ms = milliseconds(mesh_start);
            }
            w_status = "RENDER_FAILED";
            clearMarkers(smooth_pub_);
            publishSafely("clear W guide", [&] {
                const auto empty = pathMessage({});
                guide_pub_->publish(empty);
                for (const auto& publisher : spline_pubs_) {
                    publisher->publish(empty);
                }
                last_smooth_splines_ = {};
            });
            publishSafely("remove W guide", [&] { fs::remove(dir / "w_guide.xyz"); });
        }
    }
    const bool w_ready = w_triangles > 0;
    if (result) {
      writeNative(result.corridor,dir/"cubic_controls.csv");
      const auto& c = result.corridor;
      const int samples = std::min(1200, std::max(240, int(c.pieces() * 6)));
      constexpr int angles = 48;
      std::vector<Vec3> reference;
      std::vector<double> minor, major;
      auto wire = baseMarker("wire", 0, Marker::LINE_LIST);
      wire.scale.x = .022;
      wire.color.r = .70;
      wire.color.g = .12;
      wire.color.b = .20;
      wire.color.a = .75;
      auto mesh = baseMarker("surface", 1, Marker::TRIANGLE_LIST);
      mesh.scale.x = mesh.scale.y = mesh.scale.z = 1;
      mesh.color.r = .94;
      mesh.color.g = .24;
      mesh.color.b = .25;
      mesh.color.a = .45;
      // Cross-section density follows distance, independent of spline knots.
      const double ring_spacing = std::max(2.5, length / 28.);
      double ring_distance = 0;
      std::array<Vec3, angles> previous{};
      for (int i = 0; i <= samples; ++i) {
        const auto s = c.section(double(i) / samples);
        if (i) ring_distance += (s.center - reference.back()).norm();
        const bool show_ring = i == 0 || i == samples || ring_distance >= ring_spacing;
        if (show_ring) ring_distance = 0;
        reference.push_back(s.center);
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eigen(
            s.shape.transpose() * s.shape);
        minor.push_back(std::sqrt(eigen.eigenvalues()[0]));
        major.push_back(std::sqrt(eigen.eigenvalues()[1]));
        std::array<Vec3, angles> ring{};
        for (int j = 0; j < angles; ++j) {
          const double a = 2 * std::acos(-1.) * j / angles;
          ring[j] = s.point({std::cos(a), std::sin(a)});
        }
        for (int j = 0; j < angles; ++j) {
          int k = (j + 1) % angles;
          if (show_ring) {
            wire.points.push_back(point(ring[j]));
            wire.points.push_back(point(ring[k]));
          }
          if (i)
            for (const auto& p : {previous[j], previous[k], ring[k],
                                  previous[j], ring[k], ring[j]})
              mesh.points.push_back(point(p));
          if (i == 0 || i == samples) {
            mesh.points.push_back(point(s.center));
            mesh.points.push_back(point(i == 0 ? ring[k] : ring[j]));
            mesh.points.push_back(point(i == 0 ? ring[j] : ring[k]));
          }
        }
        previous = ring;
      }
      std::sort(minor.begin(), minor.end());
      std::sort(major.begin(), major.end());
      min_axis = minor.front();
      median_minor = minor[minor.size() / 2];
      median_major = major[major.size() / 2];
      Markers markers;
      mesh.colors.assign(mesh.points.size(), mesh.color);
      markers.markers.push_back(std::move(mesh));
      corridor_pub_->publish(markers);
      Markers sections;
      sections.markers.push_back(std::move(wire));
      sections_pub_->publish(sections);
      reference_pub_->publish(pathMessage(reference));
      std_msgs::msg::Float64MultiArray controls;
      controls.layout.dim.resize(2);
      controls.layout.dim[0].label = "cubic_bezier_controls_v3";
      controls.layout.dim[0].size = c.controls().size();
      controls.layout.dim[0].stride = c.controls().size() * 11;
      controls.layout.dim[1].label = "u0_u1_cx_cy_cz_m00_m10_m20_m01_m11_m21";
      controls.layout.dim[1].size = 11;
      controls.layout.dim[1].stride = 11;
      std::ofstream coefficients(dir / "controls.csv");
      coefficients << std::setprecision(17)
                   << "u0,u1,cx,cy,cz,m00,m10,m20,m01,m11,m21\n";
      for (std::size_t k = 0; k < c.controls().size(); ++k) {
        coefficients << c.knots()[k / (c.degree+1)] << ',' << c.knots()[k / (c.degree+1) + 1] << ',';
        controls.data.push_back(c.knots()[k / (c.degree+1)]);
        controls.data.push_back(c.knots()[k / (c.degree+1) + 1]);
        const sc::Vec3 center = c.controls()[k].head<3>();
        const sc::Mat32 m = Eigen::Map<const sc::Mat32>(c.controls()[k].data()+3);
        for (int j = 0; j < 3; ++j) {
          if (j) coefficients << ',';
          coefficients << center[j];
          controls.data.push_back(center[j]);
        }
        for (int col = 0; col < 2; ++col)
          for (int row = 0; row < 3; ++row) {
            coefficients << ',' << m(row, col);
            controls.data.push_back(m(row, col));
          }
        coefficients << '\n';
      }
      controls_pub_->publish(controls);
      writePoints(dir / "reference.xyz", reference);
    }
    writePoints(dir / "seed.xyz", seed);
    const double render_ms = milliseconds(rendering_start),
                 total_ms = milliseconds(begin);
    auto jsonPoint = [](const Vec3& p) {
      std::ostringstream s;
      s << std::setprecision(17) << '[' << p.x() << ',' << p.y() << ',' << p.z()
        << ']';
      return s.str();
    };
    std::ostringstream metric;
    metric << std::setprecision(12) << "{\"request\":" << id
           << ",\"map_version\":" << map_version_ << ",\"status\":\"" << outcome
           << "\",\"start\":" << jsonPoint(endpoints_[0])
           << ",\"goal\":" << jsonPoint(endpoints_[1])
           << ",\"bounds_lower\":" << jsonPoint(bounds_.lower)
           << ",\"bounds_upper\":" << jsonPoint(bounds_.upper)
           << ",\"resolution\":" << resolution_
           << ",\"robot_radius\":" << options_.robot_radius
           << ",\"safety_margin\":" << options_.safety_margin
           << ",\"certificate_margin\":" << options_.certificate_margin
           << ",\"reference_clearance\":" << reference_clearance_
           << ",\"control_spacing\":" << options_.control_spacing
           << ",\"min_radius\":" << options_.min_radius
           << ",\"max_radius\":" << request_options.max_radius
           << ",\"max_offset\":" << request_options.max_offset
           << ",\"local_range\":" << request_options.local_range
           << ",\"local_progress\":" << request_options.local_progress
           << ",\"shape_mode\":\"h3\",\"obstacle_model\":\"solid_voxels\""
           << ",\"firi_obstacle_model\":\"enclosing_spheres\",\"continuity\":1"
           << ",\"jet_updates\":" << result.metrics.jet_updates
           << ",\"joint_steps\":" << result.metrics.joint_steps
           << ",\"end_steps\":" << result.metrics.end_steps
           << ",\"refreshed_spans\":" << result.metrics.refreshed_spans
           << ",\"coarse_start_used\":" << (result.metrics.coarse_start_used ? "true" : "false")
           << ",\"shared_obstacle_spans\":" << result.metrics.shared_obstacle_spans
           << ",\"area_selected_spans\":" << result.metrics.area_selected_spans
           << ",\"intermediate_radius_used\":" << (result.metrics.intermediate_radius_used ? "true" : "false")
           << ",\"core_smoothed\":" << (result.metrics.core_smoothed ? "true" : "false")
           << ",\"search_timeout\":" << search_timeout_
           << ",\"search_range\":" << search_range_
           << ",\"corridor_budget_ms\":" << options_.budget_ms
           << ",\"obstacles\":" << map_->obstacles().size()
           << ",\"map_build_ms\":" << map_ms_ << ",\"search_ms\":" << search_ms
           << ",\"corridor_ms\":" << result.metrics.total_ms
           << ",\"w_ready\":" << (w_ready ? "true" : "false")
           << ",\"w_ms\":" << smooth.metrics.total_ms
           << ",\"w_status\":\"" << w_status << "\""
           << ",\"w_cells\":" << smooth.corridor.cellCount()
           << ",\"w_primary_cells\":" << smooth.metrics.main_cells
           << ",\"w_faces\":" << smooth.metrics.total_faces
           << ",\"w_blend_width\":" << smooth.metrics.blend_width
           << ",\"w_triangles\":" << w_triangles
           << ",\"w_mesh_ms\":" << w_mesh_ms
           << ",\"firi_ms\":" << firi.milliseconds
           << ",\"firi_ready\":" << (firi_ready ? "true" : "false")
           << ",\"firi_status\":\"" << firi_status << "\""
           << ",\"render_export_ms\":" << render_ms
           << ",\"total_ms\":" << total_ms << ",\"seed_points\":" << seed.size()
           << ",\"seed_length\":" << length << ",\"turns_over_30deg\":" << turns
           << ",\"height_span\":" << (seed.empty() ? 0 : highz - lowz)
           << ",\"representation\":\"hermite_cubic_v3\",\"trajectory_optimization\":false"
           << ",\"nodes\":" << result.metrics.controls
           << ",\"controls\":" << result.metrics.controls
           << ",\"constraints\":" << result.metrics.constraints
           << ",\"refinements\":" << result.metrics.refinements
           << ",\"min_axis\":" << min_axis
           << ",\"median_minor\":" << median_minor
           << ",\"median_major\":" << median_major;
    metric << '}';
    std_msgs::msg::String metrics;
    metrics.data = metric.str();
    std::ofstream(dir / "metrics.json") << metrics.data << '\n';
    metrics_pub_->publish(metrics);
    status(outcome, metrics.data);
    RCLCPP_INFO(get_logger(), "H3 %.2f ms, W %.2f ms (%zu triangles, mesh %.2f ms), FIRI %.2f ms",
                result.metrics.total_ms, smooth.metrics.total_ms, w_triangles, w_mesh_ms, firi.milliseconds);
    const int ready = static_cast<bool>(result) + w_ready + firi_ready;
    comparisonState(ready == 3 ? "READY" : ready ? "PARTIAL" : "UNAVAILABLE");
  }
  void comparisonState(const char* state) {
    std_msgs::msg::String msg;
    msg.data = std::string("{\"state\":\"") + state + "\",\"request\":" +
               std::to_string(request_) + ",\"shape_mode\":\"h3\"}";
    comparison_pub_->publish(msg);
  }
  void publishFiri(const demo_comparison::FiriCorridor& firi) {
    Markers markers;
    auto mesh=baseMarker("firi_surface",0,Marker::TRIANGLE_LIST);
    mesh.scale.x=mesh.scale.y=mesh.scale.z=1;
    mesh.color.r=.08;mesh.color.g=.48;mesh.color.b=.9;mesh.color.a=.10;
    for(const auto& p:firi.triangles)mesh.points.push_back(point(p));
    mesh.colors.assign(mesh.points.size(),mesh.color);markers.markers.push_back(std::move(mesh));
    auto edges=baseMarker("firi_edges",1,Marker::LINE_LIST);edges.scale.x=.018;
    edges.color.r=.08;edges.color.g=.38;edges.color.b=.78;edges.color.a=.65;
    for(const auto& p:firi.edges)edges.points.push_back(point(p));
    markers.markers.push_back(std::move(edges));firi_pub_->publish(markers);
  }
  /**
   * @brief 运行期校验并响应 spline_order 参数变更，合法切换后立即刷新主 guide 话题。
   * @param[in] params 待设置的 ROS 2 参数列表。
   * @return 校验结果；spline_order 不为 3、5、7 时拒绝修改。
   */
  rcl_interfaces::msg::SetParametersResult onParametersSet(
      const std::vector<rclcpp::Parameter>& params) {
    rcl_interfaces::msg::SetParametersResult result;
    result.successful = true;
    int next_order = spline_order_;
    bool order_changed = false;
    for (const auto& param : params) {
      if (param.get_name() != "spline_order") {
        continue;
      }
      if (param.get_type() != rclcpp::ParameterType::PARAMETER_INTEGER) {
        result.successful = false;
        result.reason = "spline_order must be an integer (3, 5, or 7)";
        return result;
      }
      const int candidate = static_cast<int>(param.as_int());
      if (!isSupportedSplineOrder(candidate)) {
        result.successful = false;
        result.reason = "spline_order must be 3, 5, or 7";
        return result;
      }
      next_order = candidate;
      order_changed = true;
    }

    // 已有缓存样条时直接按新阶数重发主话题，无需重新点击起终点。
    if (order_changed) {
      spline_order_ = next_order;
      const auto& cached = last_smooth_splines_[splineOrderSlot(spline_order_)];
      if (!cached.empty()) {
        publishSafely("republish W guide", [&] {
          guide_pub_->publish(pathMessage(cached));
        });
      }
    }
    return result;
  }

  rclcpp::Publisher<Markers>::SharedPtr smooth_pub_, firi_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr guide_pub_;
  std::array<rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr, 3> spline_pubs_;
  std::array<std::vector<Vec3>, 3> last_smooth_splines_;
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr param_cb_;
  int spline_order_ = 5;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr comparison_pub_;
  std::string frame_, height_mode_;
  double resolution_, height_, reference_clearance_, search_timeout_,
      search_range_, map_ms_ = 0;
  Bounds bounds_;
  Eigen::Vector3i dims_;
  sc::Options options_;
  fs::path session_;
  int map_version_ = 0, request_ = 0;
  std::shared_ptr<ObstacleIndex> map_;
  std::shared_ptr<SmoothUnion::ObstacleMap> smooth_map_;
  sensor_msgs::msg::PointCloud2::ConstSharedPtr last_map_;
  std::vector<Vec3> endpoints_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr map_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr goal_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr
      start_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PointStamped>::SharedPtr click_sub_;
  rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr reset_sub_;
  rclcpp::Publisher<Markers>::SharedPtr corridor_pub_, sections_pub_,
      map_surface_pub_, selection_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr seed_pub_, reference_pub_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr controls_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_, metrics_pub_;
};
int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<DirectDemo>());
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
