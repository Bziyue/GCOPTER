#pragma once

#include <Eigen/Geometry>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace SmoothUnion {

using Vec3 = Eigen::Vector3d;

/** @brief 世界坐标下的球形实体，零半径表示点。 */
struct Sphere {
    Vec3 center = Vec3::Zero();
    double radius = 0;
};

/** @brief 世界轴对齐边界（米）。 */
struct Bounds {
    Vec3 lower;
    Vec3 upper;
};

/** @brief 单次构造的终止状态。 */
enum class Status {
    Success,
    InvalidInput,
    SeedCollision,
    InsufficientClearance,
    Capacity,
    Timeout,
    VerificationFailed,
    NumericalFailure
};

/** @brief 获取诊断名称。 @param status 构造状态。 @return 静态诊断字符串。 */
inline const char* statusName(Status status) {
    switch (status) {
    case Status::Success:
        return "SUCCESS";
    case Status::InvalidInput:
        return "INVALID_INPUT";
    case Status::SeedCollision:
        return "SEED_COLLISION";
    case Status::InsufficientClearance:
        return "INSUFFICIENT_CLEARANCE";
    case Status::Capacity:
        return "CAPACITY";
    case Status::Timeout:
        return "TIMEOUT";
    case Status::VerificationFailed:
        return "VERIFICATION_FAILED";
    case Status::NumericalFailure:
        return "NUMERICAL_FAILURE";
    }
    return "NUMERICAL_FAILURE";
}

namespace detail {
inline constexpr std::size_t box_faces = 2 * Vec3::RowsAtCompileTime;
}

/** @brief 世界坐标下的平滑并集生成参数；容量含辅助单元及每体六个框面。 */
struct Options {
    double robot_radius = 0.2;        ///< 机体球半径（米）。
    double safety_margin = 0.05;      ///< 额外安全距离（米）。
    double certificate_margin = 0.002; ///< 分离证书附加净空（米）。
    double local_range = 3.0;         ///< 保护段各侧名义视野（米），大于一米时另外补偿圆角损失。
    double local_progress = 7.0;      ///< 单个主单元保护段长度上限（米）。
    double budget_ms = 1000.0;        ///< 单次生成的时间预算（毫秒）。
    int explore_rays = 4;             ///< 每段横向射线数，零关闭全部辅助探索。
    std::size_t max_cells = 512;      ///< 主辅单元总数上限。
    std::size_t max_faces_per_cell = 512; ///< 每个单元的半空间数上限。

    /**
     * @brief 检查参数、总净空和计数范围，不依赖地图或种子。
     * @return 长度和预算为正、净空非负且有限、编号与附加两条轴向射线不溢出时为真。
     */
    bool isValid() const {
        for (double positive : {local_range, local_progress, budget_ms}) {
            if (!std::isfinite(positive) || positive <= 0) {
                return false;
            }
        }
        for (double margin : {robot_radius, safety_margin, certificate_margin}) {
            if (!std::isfinite(margin) || margin < 0) {
                return false;
            }
        }

        // 见证编号为 int，临时存储按实际数量增长，不按配置上限预分配。

        constexpr int index_limit = std::numeric_limits<int>::max();
        constexpr int axial_rays = 2;
        return std::isfinite(robot_radius + safety_margin + certificate_margin) &&
               explore_rays >= 0 && explore_rays <= index_limit - axial_rays &&
               max_cells > 0 && max_cells <= index_limit &&
               max_faces_per_cell >= detail::box_faces && max_faces_per_cell <= index_limit;
    }
};

/** @brief 世界坐标标量场的一阶微分；值以米计但不等于欧氏距离，梯度无量纲。 */
struct FieldJet {
    double value = 0;
    Vec3 gradient = Vec3::Zero();
};

/** @brief 世界半空间 normal·x ≤ bound；生成器输出单位外法向，截距以米计。 */
struct Face {
    Vec3 normal = Vec3::Zero();
    double bound = 0;

    /**
     * @brief 计算有向平面距离，不执行法向归一化。
     * @param point 有限世界坐标（米）。
     * @return 单位法向下的距离（米），半空间内非正。
     */
    double signedDistance(const Vec3& point) const {
        return normal.x() * point.x() + (normal.y() * point.y() + normal.z() * point.z()) - bound;
    }
};

/** @brief 主辅单元共享的世界框和保护段。 */
struct Geometry {
    Vec3 lower = Vec3::Zero(); ///< 局部框下角（米）。
    Vec3 upper = Vec3::Zero(); ///< 局部框上角（米）。
    Vec3 first = Vec3::Zero(); ///< 保护段起点（米）。
    Vec3 last = Vec3::Zero();  ///< 保护段终点（米）；辅助单元两端均为视点。
    double face_width = 0;     ///< 面最大值的紧支撑带宽（米）。
    bool is_primary = false;
    double cap_width = 0;      ///< 同框共用的六面圆角封顶带宽（米）。

    /**
     * @brief 利用六个框面计算单元场的保守下界。
     * @param point 有限世界坐标（米）。
     * @return 框面最大有向距离（米）；对有完整框面的单元不大于平滑最大值。
     */
    double lowerBound(const Vec3& point) const {
        return (lower - point).cwiseMax(point - upper).maxCoeff();
    }
};

namespace detail {

/** @brief 同一单元连续四个障碍面按系数分列；尾包空槽的距离为负无穷。 */
struct alignas(32) Planes {
    Eigen::Array4d normal_x = Eigen::Array4d::Zero();
    Eigen::Array4d normal_y = Eigen::Array4d::Zero();
    Eigen::Array4d normal_z = Eigen::Array4d::Zero();
    Eigen::Array4d bound = Eigen::Array4d::Constant(std::numeric_limits<double>::infinity());

    /**
     * @brief 一次计算同一单元的四个距离，避免筛选后重算点积。
     * @param point 有限世界点（米）。
     * @return 四个有向距离（米），尾部空槽为负无穷。
     */
    Eigen::Array4d distances(const Vec3& point) const {
        return normal_x * point.x() + (normal_y * point.y() + normal_z * point.z()) - bound;
    }
};

/** @brief 临时裁面多面体，发布前将所有障碍面压入同一张只读系数表。 */
struct Draft : Geometry {
    std::vector<Face> faces;
    double protected_slack = std::numeric_limits<double>::infinity(); ///< 中间种子顶点的封顶后余量（米）。

    /** @brief 取当前总面数。 @return 框面与障碍面的数量。 */
    std::size_t faceCount() const {
        return faces.size();
    }

    /** @brief 读取临时裁面。 @param index 有效面编号。 @return 对应的世界面。 */
    const Face& face(std::size_t index) const {
        return faces[index];
    }
};

} // namespace detail

/** @brief 认证凸体，共享面系数表，单独复制单元也保持有效。 */
class Cell : public Geometry {
    friend class Corridor;
    std::shared_ptr<const std::vector<detail::Planes>> planes_;
    std::size_t first_block_ = 0;
    std::size_t count_ = 0;

public:
    /** @brief 读取面数。 @return 包含六个框面的总数。 */
    std::size_t faceCount() const {
        return count_;
    }

    /**
     * @brief 按需解码同一张系数表，前六项从世界框直接恢复。
     * @param index 面编号，框面按各轴正、负顺序排列。
     * @return 单位外法向与截距，越界时抛出 std::out_of_range。
     */
    Face face(std::size_t index) const {
        if (index >= count_) {
            throw std::out_of_range("invalid face index");
        }
        if (index < detail::box_faces) {
            const auto axis = static_cast<int>(index / 2);
            if (index % 2 == 0) {
                return {Vec3::Unit(axis), upper[axis]};
            }
            return {-Vec3::Unit(axis), -lower[axis]};
        }
        const auto offset = index - detail::box_faces;
        const auto& block = (*planes_)[first_block_ + offset / 4];
        const auto slot = offset % 4;
        return {{block.normal_x[slot], block.normal_y[slot], block.normal_z[slot]}, block.bound[slot]};
    }
};

/** @brief 单次生成的计时和成功导出的几何规模；失败时仅保留耗时。 */
struct Metrics {
    double total_ms = 0; ///< 含预检的生成时间（毫秒），不含独立审计。
    std::size_t main_cells = 0;
    std::size_t auxiliary_cells = 0;
    std::size_t total_faces = 0;
    double blend_width = 0; ///< 单元间融合带宽（米）。
    std::size_t max_cell_faces = 0;
};

} // namespace SmoothUnion
