// SPDX-License-Identifier: MIT
#pragma once
#include <Eigen/Core>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace SweepCorridor::internal {
namespace detail {
struct SupportPlane;
}

using Vec3 = Eigen::Vector3d;
using Mat32 = Eigen::Matrix<double, 3, 2>;

/** 世界坐标系中的闭实心球，单位为米。 */
struct Sphere {
    Vec3 center = Vec3::Zero();
    double radius = 0;
};

/** 有限世界边界，生成时扣除机体净空。 */
struct Bounds {
    Vec3 lower, upper;
};

/** 只读障碍层次索引，支持并发查询；实体体素仅在粗筛时使用外接球。 */
class ObstacleIndex {
public:
    /**
     * @brief 为实体障碍构造只读包围体层次索引。
     * @param obstacles 有限世界实体球或体素外接球（米），半径非负。
     * @return 无返回值；非法球、坐标溢出或障碍过多时抛出输入异常。
     */
    explicit ObstacleIndex(std::vector<Sphere> obstacles);
    /**
     * @brief 将有限世界坐标点视为零半径障碍。
     * @param points 有限世界点序列（米）。
     * @return 构建的点障碍索引；非法输入抛出异常。
     */
    static ObstacleIndex fromPoints(const std::vector<Vec3>& points);
    /**
     * @brief 从轴对齐的实心立方体构造索引。
     * @param centers 有限世界体素中心（米）。
     * @param resolution 正且有限的统一体素边长（米）。
     * @return 以外接球粗筛、以实体精查的索引；非法输入抛出异常。
     */
    static ObstacleIndex fromOccupiedVoxels(const std::vector<Vec3>& centers, double resolution);

    /**
     * @brief 读取索引中的统一体素半边长。
     * @return 半边长（米）；球或点索引返回零。
     */
    double voxelHalfWidth() const {
        return voxel_half_width_;
    }

    /**
     * @brief 计算点到指定实体的欧氏净空。
     * @param id 索引内有效的障碍编号。
     * @param point 有限世界坐标点（米）。
     * @return 非负距离（米），实体内为零。
     */
    double pointDistance(int id, const Vec3& point) const;
    /**
     * @brief 计算障碍相对其中心的定向支撑值。
     * @param id 索引内有效的障碍编号。
     * @param direction 有限世界投影向量，无须归一化。
     * @return 沿给定向量的投影半宽，单位方向下以米计。
     */
    double supportExtent(int id, const Vec3& direction) const;
    /**
     * @brief 检查世界闭线段与膨胀障碍的分离性。
     * @param a 有限的世界线段端点（米）。
     * @param b 有限的世界线段端点（米）。
     * @param padding 非负的附加净空（米）。
     * @return 整段无碰撞时为真。
     */
    bool segmentFree(const Vec3& a, const Vec3& b, double padding) const;

    /**
     * @brief 读取索引使用的包围球。
     * @return 只读球列表，实体体素以外接球表示，寿命随索引。
     */
    const std::vector<Sphere>& obstacles() const {
        return obstacles_;
    }

    /**
     * @brief 查询与世界轴对齐包围盒相交的候选障碍。
     * @param lower 有序世界包围盒的对应顶点（米）。
     * @param upper 有序世界包围盒的对应顶点（米）。
     * @param[out] ids 与查询盒相交的候选障碍编号。
     * @return 无返回值；覆盖原索引列表，允许粗筛假阳性。
     */
    void query(const Vec3& lower, const Vec3& upper, std::vector<int>& ids) const;

    /**
     * @brief 在给定距离上限内查找最近实体，不生成候选编号列表。
     * @param point 有限世界坐标点（米）。
     * @param limit 非负搜索距离上限（米）。
     * @return 最近实体距离与上限中的较小值，空索引返回上限。
     */
    double nearestDistance(const Vec3& point, double limit) const;

private:
    struct Node {
        Vec3 lower, upper;
        int begin = 0, end = 0, left = -1, right = -1;
    };

    /**
     * @brief 递归划分非空的障碍编号区间。
     * @param begin 区间起始索引（含）。
     * @param end 右开区间末端索引。
     * @return 新建子树的根节点编号。
     */
    int build(int begin, int end);
    /**
     * @brief 为实体障碍构造只读包围体层次索引。
     * @param obstacles 有限世界实体球或体素外接球（米），半径非负。
     * @param voxel_half_width 实心体素半边长（米），零表示球索引。
     * @return 无返回值；非法球、坐标溢出或障碍过多时抛出输入异常。
     */
    ObstacleIndex(std::vector<Sphere> obstacles, double voxel_half_width);
    /**
     * @brief 重排体素编号以提高相邻查询的局部性。
     * @return 无返回值；不改变对外障碍编号。
     */
    void orderVoxels();
    std::vector<Sphere> obstacles_;
    std::vector<int> order_;
    std::vector<Node> nodes_;
    double voxel_half_width_ = 0; // 球索引为零。
};

/** 世界几何截面，不表示带时间或动力学约束的轨迹。 */
struct Section {
    Vec3 center, first, second;
    Mat32 shape, shape_first, shape_second;

    /**
     * @brief 将单位圆盘局部坐标映射到截面。
     * @param v 二维局部圆盘坐标，盘内点的范数不超过一。
     * @return 世界位置（米）；不执行径向裁剪。
     */
    Vec3 point(const Eigen::Vector2d& v) const {
        return center + shape * v;
    }
};

struct Differential {
    double value = 0;
    Eigen::Vector4d gradient = Eigen::Vector4d::Zero(); // 全局参数和世界坐标分量。
    Eigen::Matrix4d hessian = Eigen::Matrix4d::Zero();
    double plane_residual = 0; // 米；仅径向值非正不能证明点位于截面内。
};

// 几何与资源配置。长度为米，时间预算为毫秒。

struct GeometryOptions {
    /** 每条种子的局部框硬上限，生成器与适配层共用。 */
    static constexpr std::size_t max_local_boxes = 65536;

    double control_spacing = 0.4;
    double min_radius = 0.03;
    double max_radius = 1.5;
    double robot_radius = 0.2;
    double safety_margin = 0.05;
    double certificate_margin = 0.002; // 额外的度量裕量。
    double budget_ms = 1000;
    double max_offset = 1.5; // 三维中心位移上限。
    // 局部查询框按范围膨胀；过长的种子边按推进距离拆分。

    double local_range = 3.0;
    double local_progress = 7;
    double frame_smoothing = 1.5; // 切向平滑弧长，零表示不滤波。
    int certificate_depth = 9;
    int max_refinements = 6;
    std::size_t max_controls = 20000; // 细网格 Hermite 节点数，含两端。

    /**
     * @brief 检查以米和毫秒表示的几何及资源参数，不依赖地图或路径。
     * @return 数值有限、范围合法且至少能容纳一段时为真。
     */
    bool isValid() const {
        for (double positive : {control_spacing, min_radius, max_radius, max_offset, local_range,
                                local_progress, budget_ms}) {
            if (!std::isfinite(positive) || positive <= 0) {
                return false;
            }
        }

        // 允许零安全附加量和零平滑窗，但不允许负值。

        for (double nonnegative : {robot_radius, safety_margin, certificate_margin, frame_smoothing}) {
            if (!std::isfinite(nonnegative) || nonnegative < 0) {
                return false;
            }
        }
        const double offset_squared = max_offset * max_offset;
        return offset_squared > 0 && std::isfinite(offset_squared) && max_radius > min_radius &&
               max_controls >= 2 && max_refinements >= 0 &&
               max_refinements <= 20 && certificate_depth >= 0 && certificate_depth <= 20 &&
               std::isfinite(robot_radius + safety_margin + certificate_margin);
    }
};
enum class Status {
    Success,
    InvalidInput,
    SeedCollision,
    InsufficientClearance,
    DegeneratePath,
    Capacity,
    Timeout,
    VerificationFailed,
    InitializationFailed,
    NumericalFailure
};

/**
 * @brief 查询状态对应的稳定诊断字符串。
 * @param s 生成状态枚举。
 * @return 静态字符串，未知枚举按数值失败处理。
 */
inline const char* statusName(Status s) {
    switch (s) {
    case Status::Success:
        return "SUCCESS";
    case Status::InvalidInput:
        return "INVALID_INPUT";
    case Status::SeedCollision:
        return "SEED_COLLISION";
    case Status::InsufficientClearance:
        return "INSUFFICIENT_CLEARANCE";
    case Status::DegeneratePath:
        return "DEGENERATE_PATH";
    case Status::Capacity:
        return "CAPACITY";
    case Status::Timeout:
        return "TIMEOUT";
    case Status::VerificationFailed:
        return "VERIFICATION_FAILED";
    case Status::InitializationFailed:
        return "INITIALIZATION_FAILED";
    case Status::NumericalFailure:
        return "NUMERICAL_FAILURE";
    }
    return "NUMERICAL_FAILURE";
}

} // namespace SweepCorridor::internal
