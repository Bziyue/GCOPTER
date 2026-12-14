// SPDX-License-Identifier: MIT
#pragma once
#include "SweepCorridor/detail/h3/generator.hpp"
#include <utility>

namespace SweepCorridor {
using Vec3 = internal::Vec3;
using Mat32 = internal::Mat32;
using Sphere = internal::Sphere;
using Bounds = internal::Bounds;
using Section = internal::Section;
using Differential = internal::Differential;
using ObstacleIndex = internal::ObstacleIndex;
using SupportPlane = internal::detail::SupportPlane;

struct FirstSection {
    Vec3 center, first;
    Mat32 shape, shape_first;
};

struct FirstDifferential {
    double value = 0, plane_residual = 0;
    Eigen::Vector4d gradient = Eigen::Vector4d::Zero();
};

using Control = Eigen::Matrix<double, 9, 1>;

/** 继承统一的几何默认值与 isValid()，仅附加分阶段计时开关。 */
struct Options : internal::GeometryOptions {
    bool profile = false;
};

using Status = internal::Status;
using internal::statusName;

namespace detail {
/**
 * @brief 对非退化仿射圆盘的径向隐函数精确求导。
 * @param s 含关于归一化参数两阶导数的非退化截面。
 * @param x 有限的世界查询点（米）。
 * @return 径向值、按全局参数和世界坐标排列的微分及平面残差（米）。
 */
inline Differential differential(const Section& s, const Vec3& x) {
    const auto& m = s.shape;
    const auto& d = s.shape_first;
    const auto& dd = s.shape_second;
    const Eigen::Matrix2d g = m.transpose() * m;
    const Eigen::Matrix2d gd = d.transpose() * m + m.transpose() * d;
    const Eigen::Matrix2d gdd = dd.transpose() * m + 2 * d.transpose() * d + m.transpose() * dd;
    const Eigen::Matrix2d inverse = g.inverse();
    const Eigen::Matrix2d id = -inverse * gd * inverse;
    const Eigen::Matrix2d idd = 2 * inverse * gd * inverse * gd * inverse - inverse * gdd * inverse;
    const Eigen::Matrix<double, 2, 3> p = inverse * m.transpose();
    const Eigen::Matrix<double, 2, 3> pd = id * m.transpose() + inverse * d.transpose();
    const Eigen::Matrix<double, 2, 3> pdd =
        idd * m.transpose() + 2 * id * d.transpose() + inverse * dd.transpose();

    // 将世界偏移拉回单位圆盘，按全局参数和位置求导。

    const Vec3 r = x - s.center;
    const Eigen::Vector2d z = p * r, zu = pd * r - p * s.first;
    const Eigen::Vector2d zuu = pdd * r - 2 * pd * s.first - p * s.second;
    Differential out;
    out.value = z.squaredNorm() - 1;
    out.gradient[0] = 2 * z.dot(zu);
    out.gradient.tail<3>() = 2 * p.transpose() * z;
    out.hessian(0, 0) = 2 * (zu.squaredNorm() + z.dot(zuu));
    const Vec3 mixed = 2 * (pd.transpose() * z + p.transpose() * zu);
    out.hessian.block<3, 1>(1, 0) = mixed;
    out.hessian.block<1, 3>(0, 1) = mixed.transpose();
    out.hessian.bottomRightCorner<3, 3>() = 2 * p.transpose() * p;
    out.plane_residual = r.dot(m.col(0).cross(m.col(1)).normalized());
    return out;
}
} // namespace detail
class Generator;

// 走廊生成后不可变，调用方保证非空且所有查询参数有限。

class Corridor {
    std::vector<double> knots_;
    std::vector<Control> controls_;
    friend class Generator;

public:
    static constexpr int degree = 3;

    /**
     * @brief 读取三次走廊的分段数量。
     * @return 空走廊为零，否则为节点数减一。
     */
    std::size_t pieces() const {
        return knots_.empty() ? 0 : knots_.size() - 1;
    }

    /**
     * @brief 检查走廊是否可供截面查询。
     * @return 无有效片段时为真。
     */
    bool empty() const {
        return pieces() == 0;
    }

    /**
     * @brief 读取归一化分段节点。
     * @return 对象持有的只读节点序列，空走廊返回空序列。
     */
    const std::vector<double>& knots() const {
        return knots_;
    }

    /**
     * @brief 读取世界坐标下按段排列的控制圆盘。
     * @return 每段四个九维控制量（米）的只读引用，寿命随走廊。
     */
    const std::vector<Control>& controls() const {
        return controls_;
    }

    /**
     * @brief 在非空走廊上求指定截面。
     * @param u 有限的全局归一化参数，范围为零到一。
     * @return 世界截面及关于归一化参数的两阶导数；内部节点取右极限。
     */
    Section section(double u) const {
        const auto i =
            std::min(pieces() - 1,
                     std::size_t(std::upper_bound(knots_.begin(), knots_.end(), u) - knots_.begin() - 1));
        const double h = knots_[i + 1] - knots_[i];
        internal::cubic::Curve<3, Control> p;
        std::copy_n(controls_.begin() + 4 * i, 4, p.begin());
        return internal::cubic::evaluate<3>(p, (u - knots_[i]) / h, h);
    }

    /**
     * @brief 在非空走廊上计算指定点相对截面的径向隐函数。
     * @param u 有限的全局归一化参数，范围为零到一。
     * @param x 有限的世界查询点（米）。
     * @return 值、梯度、二阶导数及平面残差（米）；须同时检查平面残差。
     */
    Differential evaluate(double u, const Vec3& x) const {
        return detail::differential(section(u), x);
    }
};

// 缓存拥有系数和可变游标，各线程应使用独立实例。

class Query {
    struct Piece {
        std::array<Control, 4> power;
        double inverse_width;
    };

    std::vector<double> knots_;
    std::vector<Piece> pieces_;
    mutable std::size_t cursor_ = 0;
    bool uniform_ = true;

    /**
     * @brief 查找归一化参数所属片段并更新线程私有游标。
     * @param u 有限的全局归一化参数，范围为零到一。
     * @return 从零开始的片段编号，末端归入最后一段。
     */
    std::size_t locate(double u) const {
        if (!(u >= knots_[cursor_] &&
              (u < knots_[cursor_ + 1] || (u == 1 && cursor_ + 1 == pieces_.size())))) {
            if (uniform_) {
                cursor_ = std::min(pieces_.size() - 1, std::size_t(u * pieces_.size()));
                if (u < knots_[cursor_]) {
                    --cursor_;
                } else if (cursor_ + 1 < pieces_.size() && u >= knots_[cursor_ + 1]) {
                    ++cursor_;
                }
            } else {
                cursor_ = std::min(
                    pieces_.size() - 1,
                    std::size_t(std::upper_bound(knots_.begin(), knots_.end(), u) - knots_.begin() - 1));
            }
        }
        return cursor_;
    }

public:
    /**
     * @brief 复制走廊并缓存幂基系数，每个线程应单独构造。
     * @param corridor 已生成的非空分段三次走廊。
     * @return 无返回值；空走廊抛出输入异常。
     */
    explicit Query(const Corridor& corridor) : knots_(corridor.knots()), pieces_(corridor.pieces()) {
        if (corridor.empty()) {
            throw std::invalid_argument("empty corridor query");
        }
        for (std::size_t i = 0; i < pieces_.size(); ++i) {
            uniform_ &= std::abs(knots_[i] - double(i) / pieces_.size()) < 1e-12;
            auto& p = pieces_[i];
            p.inverse_width = 1 / (knots_[i + 1] - knots_[i]);

            // 将每段四个控制圆盘转换为局部幂基系数。

            const auto* b = corridor.controls().data() + 4 * i;
            p.power[0] = b[0];
            p.power[1] = -3 * b[0];
            p.power[1] += 3 * b[1];
            p.power[2] = 3 * b[0];
            p.power[2] -= 6 * b[1];
            p.power[2] += 3 * b[2];
            p.power[3] = -b[0];
            p.power[3] += 3 * b[1];
            p.power[3] -= 3 * b[2];
            p.power[3] += b[3];
        }
    }

    /**
     * @brief 在非空走廊上求指定截面。
     * @param u 有限的全局归一化参数，范围为零到一。
     * @return 世界截面及关于归一化参数的两阶导数；内部节点取右极限。
     */
    Section section(double u) const {
        locate(u);
        const auto& p = pieces_[cursor_];
        const double t = (u - knots_[cursor_]) * p.inverse_width;
        const Control y = ((p.power[3] * t + p.power[2]) * t + p.power[1]) * t + p.power[0];
        const Control d = ((3 * p.power[3] * t + 2 * p.power[2]) * t + p.power[1]) * p.inverse_width;
        const Control dd = (6 * p.power[3] * t + 2 * p.power[2]) * (p.inverse_width * p.inverse_width);
        return {y.head<3>(),
                d.head<3>(),
                dd.head<3>(),
                internal::cubic::shape(y),
                internal::cubic::shape(d),
                internal::cubic::shape(dd)};
    }

    /**
     * @brief 读取归一化分段节点。
     * @return 对象持有的只读节点序列，空走廊返回空序列。
     */
    const std::vector<double>& knots() const {
        return knots_;
    }

    /**
     * @brief 使用幂基缓存求截面的一阶数据。
     * @param u 有限的全局归一化参数，范围为零到一。
     * @return 世界中心、截面轴及关于全局参数的一阶导数（米）。
     */
    FirstSection first(double u) const {
        const auto i = locate(u);
        const auto& p = pieces_[i];
        const double t = (u - knots_[i]) * p.inverse_width;
        const Control y = ((p.power[3] * t + p.power[2]) * t + p.power[1]) * t + p.power[0];
        const Control d = ((3 * p.power[3] * t + 2 * p.power[2]) * t + p.power[1]) * p.inverse_width;
        return {y.head<3>(), d.head<3>(), internal::cubic::shape(y), internal::cubic::shape(d)};
    }

    /**
     * @brief 求径向隐函数值与一阶微分。
     * @param u 有限的全局归一化参数，范围为零到一。
     * @param x 有限的世界查询点（米）。
     * @return 径向值、按参数和世界坐标排列的梯度及平面残差（米）。
     */
    FirstDifferential evaluateFirst(double u, const Vec3& x) const {
        const auto s = first(u);
        const auto& m = s.shape;
        const auto& md = s.shape_first;
        const Eigen::Matrix2d inverse = (m.transpose() * m).inverse();
        const Eigen::Matrix<double, 2, 3> dual = inverse * m.transpose();
        const Vec3 r = x - s.center;
        const Eigen::Vector2d z = dual * r;
        const Eigen::Vector2d zu = inverse * (md.transpose() * r - m.transpose() * s.first -
                                              (md.transpose() * m + m.transpose() * md) * z);
        FirstDifferential out;
        out.value = z.squaredNorm() - 1;
        out.gradient[0] = 2 * z.dot(zu);
        out.gradient.tail<3>() = 2 * dual.transpose() * z;
        out.plane_residual = r.dot(m.col(0).cross(m.col(1)).normalized());
        return out;
    }

    /**
     * @brief 在非空走廊上计算指定点相对截面的径向隐函数。
     * @param u 有限的全局归一化参数，范围为零到一。
     * @param x 有限的世界查询点（米）。
     * @return 值、梯度、二阶导数及平面残差（米）；须同时检查平面残差。
     */
    Differential evaluate(double u, const Vec3& x) const {
        return detail::differential(section(u), x);
    }
};

/** H3 生成统计。分阶段计时由 Options::profile 控制，计数始终有效。 */
struct Metrics {
    using Solver = internal::cubic::OptimizerMetrics;
    Solver solver;
    double total_ms = 0;
    std::size_t controls = 0;
    std::size_t constraints = 0;
    int iterations = 0;
    int refinements = 0;
    int jet_updates = 0;
    int joint_steps = 0;
    int end_steps = 0;
    int refreshed_spans = 0;
    int shared_obstacle_spans = 0;
    int area_selected_spans = 0;
    bool coarse_start_used = false;
    bool intermediate_radius_used = false;
    bool core_smoothed = false;
};

struct Result {
    Status status = Status::InvalidInput;
    std::string message;
    Corridor corridor;
    std::vector<SupportPlane> support_planes;
    Metrics metrics;

    /**
     * @brief 检查生成结果是否可供查询。
     * @return 状态为成功时返回真。
     */
    explicit operator bool() const {
        return status == Status::Success;
    }
};

/** 从无碰撞种子生成分段三次、节点一阶连续的 Hermite 走廊。 */
class Generator {
    Options options_;

public:
    /**
     * @brief 保存几何和资源配置，不持有障碍索引。
     * @param options 待校验的生成配置，长度以米计，预算以毫秒计。
     * @return 无返回值；配置合法性在生成入口检查。
     */
    explicit Generator(Options options = {}) : options_(std::move(options)) {
    }

    /**
     * @brief 从无碰撞世界折线生成共享一阶导数的三次走廊。
     * @param seed 至少两点的有限世界折线（米）。
     * @param map 只读世界障碍索引，未预加机体净空。
     * @param bounds 有限且上下界有序的世界包围盒（米）。
     * @return 生成状态与统计；失败只保留诊断，不导出中间几何。
     */
    Result generate(const std::vector<Vec3>& seed, const ObstacleIndex& map, const Bounds& bounds) const {
        internal::h3::OptimizerSettings settings;
        settings.profile = options_.profile;
        auto generated = internal::h3::generate(seed, map, bounds, options_, settings);
        Result out;
        out.status = generated.status;
        out.message = std::move(generated.message);

        auto& metrics = out.metrics;
        metrics.total_ms = generated.total_ms;
        metrics.controls = generated.optimizer.controls;
        metrics.constraints = generated.optimizer.constraints;
        metrics.iterations = generated.optimizer.steps;
        metrics.refinements = generated.refinements;
        metrics.solver = std::move(generated.optimizer);
        metrics.jet_updates = generated.jets.accepted;
        metrics.joint_steps = generated.jets.joint_steps;
        metrics.end_steps = generated.jets.end_steps;
        metrics.refreshed_spans = generated.jets.refresh_spans;
        metrics.shared_obstacle_spans = generated.cover_metrics.shared_obstacle_spans;
        metrics.area_selected_spans = generated.jets.area_selected_spans;
        metrics.coarse_start_used = generated.coarse_start_used;
        metrics.intermediate_radius_used = generated.intermediate_radius_used;
        metrics.core_smoothed = generated.jets.core_smoothed;

        // 仅转移成功的几何与支撑，失败时仍保留统计。

        if (out) {
            out.corridor.knots_ = std::move(generated.corridor.breaks);
            out.corridor.controls_ = std::move(generated.corridor.controls);
            out.support_planes = std::move(generated.cover);
        }
        return out;
    }
};

using Certificate = internal::cubic::Certificate;

/**
 * @brief 复核连续支撑和全圆盘逐点 Jacobian 裕量，不重建地图覆盖。
 * @param corridor 非空走廊，世界坐标以米计，参数 u 归一化至 [0,1]。
 * @param planes 与该走廊分段对应的世界支撑平面。
 * @param seed_length 有限非负种子弧长（米）；正值额外要求中心沿单位截面法向的
 *        推进速度每单位 u 大于弧长的 2%，零不检查该项。
 * @return 含失败段数及相对下界的证书；任一要求未证实时 safe() 为假。
 */
inline Certificate certify(const Corridor& corridor, const std::vector<SupportPlane>& planes,
                           double seed_length = 0) {
    if (!std::isfinite(seed_length) || seed_length < 0) {
        Certificate failed;
        failed.jacobian = false;
        failed.jacobian_failed = 1;
        return failed;
    }
    internal::cubic::Geometry geometry;
    geometry.breaks = corridor.knots();
    geometry.controls = corridor.controls();
    return internal::cubic::certify(geometry, planes, 9,
                                    internal::h3::OptimizerSettings{}.regularity(seed_length));
}
} // namespace SweepCorridor
