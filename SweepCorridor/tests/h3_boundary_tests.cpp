#include <SweepCorridor/InverseQuery.hpp>
#include <cassert>
#include <limits>

namespace sc = SweepCorridor;
namespace cubic = sc::internal::cubic;
namespace h3 = sc::internal::h3;

namespace {
const std::vector<sc::Vec3> seed{{0, 0, 0}, {2, 0, 0}};
const sc::Bounds bounds{{-30, -30, -30}, {30, 30, 30}};
const sc::ObstacleIndex empty_map({});

/** @brief 区分浮点停滞、可推进但超容量以及布局构造时的超时。 */
void coverLimits() {
    sc::Options options;
    options.local_progress = 1e-20;
    const auto stalled = sc::Generator(options).generate({{1, 0, 0}, {2, 0, 0}}, empty_map, bounds);
    assert(stalled.status == sc::Status::InvalidInput);
    options.local_progress = 1e-12;
    assert(sc::Generator(options).generate(seed, empty_map, bounds).status == sc::Status::Capacity);
    options.local_progress = 1;
    const cubic::Deadline expired(1, cubic::Clock::now() - std::chrono::seconds(1));
    try {
        cubic::CoverLayout layout({0, 1}, seed, bounds, options, &expired);
        assert(false);
    } catch (const cubic::DeadlineExceeded&) {
    }
}

/** @brief 零净空时拦截投影有舍入误差的共线点，不拦截明确分离的点。 */
void closedSegment() {
    const auto points = sc::ObstacleIndex::fromPoints({{15, 0, 0}});
    const sc::Vec3 start(0, 0, 0);
    const sc::Vec3 end(22, 0, 0);
    assert(!points.segmentFree(start, end, 0));
    assert(!points.segmentFree(end, start, 0));
    assert(points.segmentFree(start, {22, 1e-6, 0}, 0));
    sc::Options options;
    options.robot_radius = 0;
    options.safety_margin = 0;
    assert(sc::Generator(options).generate({start, end}, points, bounds).status == sc::Status::SeedCollision);
}

/** @brief 超长有限预算应可生成；非法段号、平面、区间或推进长度必须拒绝。 */
void certificateInputs() {
    sc::Options options;
    options.budget_ms = 1e14;
    const auto result = sc::Generator(options).generate(seed, empty_map, bounds);
    assert(result);
    const auto& corridor = result.corridor;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double infinity = std::numeric_limits<double>::infinity();
    const sc::Vec3 normal = sc::Vec3::UnitX();
    assert(sc::certify(corridor, {{0, 0, 0, normal, 10}}).safe());
    for (int span : {-1, static_cast<int>(corridor.pieces()), std::numeric_limits<int>::max()}) {
        const auto report = sc::certify(corridor, {{span, 0, 1, normal, 10}});
        assert(!report.safe() && !report.support && report.support_failed == 1);
    }
    for (double invalid : {nan, infinity, -infinity}) {
        assert(!sc::certify(corridor, {{0, 0, 1, normal, invalid}}).safe());
        assert(!sc::certify(corridor, {{0, 0, 1, {invalid, 0, 0}, 10}}).safe());
        assert(!sc::certify(corridor, {{0, invalid, 1, normal, 10}}).safe());
        assert(!sc::certify(corridor, {{0, 0, invalid, normal, 10}}).safe());
        assert(!sc::certify(corridor, result.support_planes, invalid).safe());
    }
    assert(!sc::certify(corridor, result.support_planes, -1).safe());
    assert(!sc::certify(corridor, {{0, -.1, 1, normal, 10}}).safe());
    assert(!sc::certify(corridor, {{0, .6, .5, normal, 10}}).safe());
    assert(!sc::certify(corridor, {{0, 0, 1.1, normal, 10}}).safe());
    auto curve = h3::Model::fromSeed(seed, 1, .4, 0).geometry().curve(0);
    curve[1][0] = nan;
    cubic::Certificate report;
    assert(!cubic::supportCertificate<3>(curve, normal, 10, 9, report));
    assert(report.support_residual == infinity && report.support_depth == 0);
}

/** @brief 大坐标相减再相加不能恢复末点；极窄段的二阶导数必须可表示。 */
void hermiteLimits() {
    const std::vector<sc::Vec3> far{{1e16, 0, 0}, {1, 0, 0}};
    const auto model = h3::Model::fromSeed(far, 1e16, .4, 0);
    assert(model.reference.front() == far.front() && model.reference.back() == far.back());
    for (double width : {1e-154, 1e-200}) {
        try {
            h3::Model::fromSeed(seed, 1, .4, 0, {0, width, 1});
            assert(false);
        } catch (const std::invalid_argument&) {
        }
    }
    h3::OptimizerSettings settings;
    settings.inflation_iterations = std::numeric_limits<int>::max();
    assert(!settings.isValid());
    assert(h3::generate(seed, empty_map, bounds, {}, settings).status == sc::Status::InvalidInput);
    settings.coarse_start = false;
    assert(settings.isValid());
}

/** @brief 检查全局、联合和端部中心障碍在间隙平方下溢时的微分。 */
void offsetCurvature() {
    sc::Options options;
    for (double invalid : {1e-200, 1e200}) {
        options.max_offset = invalid;
        assert(!options.isValid());
    }
    options.max_offset = 1e-100;
    assert(options.isValid());
    auto model = h3::Model::fromSeed(seed, 1, .4, 0);
    model.x[h3::stateOffset(1)] = .5 * options.max_offset;
    const h3::OptimizerSettings settings;
    const h3::Problem problem(model, {}, 2, options, settings);
    constexpr double mu = 1e-5;
    Eigen::VectorXd gradient;
    h3::BlockTridiagonal hessian;
    assert(std::isfinite(problem.objective(model.x, mu, &gradient, &hessian)));
    assert(gradient.allFinite() && hessian.diagonal[1].allFinite());
    const auto geometry = model.geometry();
    const h3::JointPatch joint(model, geometry, 1, 2, options, settings.jointBending(), {});
    h3::JointVector joint_gradient;
    h3::JointMatrix joint_hessian;
    assert(std::isfinite(joint.objective(h3::JointVector::Zero(), h3::sweptVolume(model, model.x), mu,
                                         &joint_gradient, &joint_hessian)));
    assert(joint_gradient.allFinite() && joint_hessian.allFinite());
    const h3::CenterBlock block(model, 0, model.basis.count, options, 2, settings.endBending(), *problem.geometry);
    assert(std::isfinite(block.objective(Eigen::VectorXd::Zero(block.size), mu, &gradient, &hessian)));
    assert(gradient.allFinite() && hessian.diagonal[1].allFinite());
}

/** @brief 倾斜可使长轴越界，即使两列长度及面内正定矩阵仍各自合法。 */
void tiltedAxes() {
    sc::Options options;
    options.min_radius = .2;
    options.max_radius = .5;
    auto model = h3::Model::fromSeed(seed, 1, .4, 0);
    const auto geometry = model.geometry();
    const h3::JointPatch patch(model, geometry, 1, 2, options, 1., {});
    h3::JointVector delta = h3::JointVector::Zero();
    delta.segment<h3::tiltSize>(h3::stateSize) << .2, .2;
    assert(patch.validNode(delta));
    delta.segment<h3::tiltSize>(h3::stateSize) << .25, .25;
    const sc::Mat32 axes = model.sectionAxes(model.x, 1) + h3::shape(patch.nodeDirection(delta));
    assert(axes.colwise().norm().maxCoeff() < options.max_radius);
    assert(!patch.validNode(delta));
    delta.setZero();
    delta[h3::radiusXX] = -.21;
    assert(!patch.validNode(delta));
    assert(!h3::validSemiAxes(sc::Mat32::Zero(), options));
    assert(!h3::validSemiAxes(sc::Mat32::Constant(std::numeric_limits<double>::quiet_NaN()), options));
}

/** @brief 对比局部候选与重建几何；长短轴合法的倾斜也可能使盘边倒退。 */
void tiltedCertificates() {
    constexpr double length = 2;
    constexpr double regularTilt = .2;
    constexpr double foldedTilt = .8;
    const sc::Options options;
    const auto requirement = h3::OptimizerSettings{}.regularity(length);
    const auto model = h3::Model::fromSeed(seed, 1, .4, 0);
    const auto geometry = model.geometry();
    const h3::JointPatch patch(model, geometry, 1, length, options, 1., {});
    for (double inclination : {regularTilt, foldedTilt}) {
        h3::JointVector delta = h3::JointVector::Zero();
        delta[h3::stateSize] = inclination;
        assert(patch.validNode(delta));
        auto candidate = model;
        candidate.tilts.assign(model.basis.count, Eigen::Vector2d::Zero());
        candidate.tilts[1][0] = inclination;
        const auto rebuilt = candidate.geometry();
        bool regular = true;
        for (int span = patch.patch.begin; span < patch.patch.end; ++span) {
            const auto local = patch.curve(span, delta);
            for (std::size_t index = 0; index < local.size(); ++index) {
                assert((local[index] - rebuilt.curve(span)[index]).norm() < 1e-14);
            }
            cubic::Certificate certificate;
            const double width = rebuilt.breaks[span + 1] - rebuilt.breaks[span];
            regular &= cubic::jacobianCertificate<3>(local, certificate, requirement.onSpan(width));
        }
        assert(regular == (inclination == regularTilt));
        assert(regular == cubic::certify(rebuilt, {}, options.certificate_depth, requirement).safe());
    }
}

/** @brief 对两个转动端面逐分量检查三重积微分、度量投影及试探后真实间隙。 */
void tiltedCaps() {
    constexpr double differenceStep = 1e-6;
    const sc::Options options;
    auto model = h3::Model::fromSeed(seed, 1, .4, 0);
    model.tilts.assign(model.basis.count, Eigen::Vector2d(.04, -.02));
    for (int end : {0, 1}) {
        const int node = end ? model.basis.count - 1 : 0;
        const sc::Vec3 offset(end ? .05 : -.05, .03, -.02);
        model.x.segment<3>(h3::stateOffset(node)) = offset;
        const auto geometry = model.geometry();
        const h3::JointPatch patch(model, geometry, node, 2, options, 1., {});
        const sc::Mat32 axes = model.sectionAxes(model.x, node);
        const sc::Vec3 area = axes.col(0).cross(axes.col(1));
        h3::JointNode derivative;
        const double slack = patch.capSlack(axes, offset, &derivative);
        assert(slack > 0 && std::abs(slack / area.norm() - h3::inwardCapNormal(model, end).dot(offset)) < 1e-13);
        for (int column = 0; column < h3::jointNodeSize; ++column) {
            const h3::V9 increment = patch.nodeDirection(differenceStep * h3::JointVector::Unit(column));
            const double plus = patch.capSlack(axes + h3::shape(increment), offset + increment.head<3>());
            const double minus = patch.capSlack(axes - h3::shape(increment), offset - increment.head<3>());
            assert(std::abs((plus - minus) / (2 * differenceStep) - derivative[column]) < 1e-10);
        }

        // 未投影方向越过端面；投影只保证一阶间隙为零。

        h3::JointVector gradient = h3::JointVector::Zero();
        gradient.head<h3::jointNodeSize>() = derivative;
        assert(!patch.validNode(-gradient));
        h3::JointVector step;
        assert(h3::jointDirection(patch, gradient, h3::JointMatrix::Identity(), step));
        assert(std::abs(slack + gradient.dot(step)) < 1e-13);
    }
}

/** @brief 非轴向原路折返可由不同参数命中同一锚点，并通过带推进要求的导出认证。 */
void reversedSeed() {
    const sc::Vec3 start(1, -2, 3);
    const sc::Vec3 travel(3, 2, 1);
    const std::vector<sc::Vec3> reversed{start, start + travel, start};
    const sc::Options options;
    const auto result = sc::Generator(options).generate(reversed, empty_map, bounds);
    assert(result);
    const auto certificate = sc::certify(result.corridor, result.support_planes, 2 * travel.norm());
    assert(certificate.safe() && certificate.cone_relative_margin >= h3::OptimizerSettings::default_jacobian_margin);
    sc::InverseQuery inverse(result.corridor);
    const auto first = inverse(start, 0);
    inverse.reset();
    const auto last = inverse(start, 1);
    assert(first.valid && last.valid && first.u < last.u);
    assert(std::abs(first.plane) < 1e-8 && std::abs(last.plane) < 1e-8);
    assert(result.corridor.evaluate(first.u, start).value < 1);
    assert(result.corridor.evaluate(last.u, start).value < 1);
    for (double knot : result.corridor.knots()) {
        assert(h3::validSemiAxes(result.corridor.section(knot).shape, options));
    }
}

/** @brief 首锚点可解而尾锚点在盘外或反解逆序时，不提交缓存也不读取缺失反馈。 */
void failedAnchors() {
    const sc::Options options;
    const h3::OptimizerSettings settings;
    cubic::Deadline deadline(10000);
    h3::Result result;
    const h3::GenerationContext context{seed, empty_map, bounds, options, settings, 2, deadline, result};
    h3::GridRun grid(context, h3::Model::fromSeed(seed, 1, .4, 0));
    auto& model = grid.model;
    model.anchor_parameters = {.125, .875};
    const auto original = model.anchor_parameters;
    model.x[h3::stateOffset(2) + 1] = .8;
    model.cacheQuadrature();
    const h3::Problem::Constraints constraints;
    h3::JointFeedback feedback;
    assert(!h3::optimizeJointJets(model, 2, options, settings, result.jets, deadline, constraints,
                                  nullptr, &feedback));
    assert(feedback.nodes.empty());
    assert(model.tilts.empty());
    grid.refine(constraints);
    h3::optimizeEnds(model, options, 2, settings, constraints, result.jets, deadline);
    assert(model.anchor_parameters == original);
    for (int count : {0, model.basis.count - 1, model.basis.count + 1}) {
        feedback.nodes.resize(count);
        for (auto& node : feedback.nodes) {
            node.pressure = 1;
        }
        const auto spans = h3::pressureSpans(model, settings, feedback);
        assert(spans == std::vector<unsigned char>(model.basis.count - 1, 0));
        h3::refineLocal(model, grid.cover, 2, empty_map, bounds, options, settings, grid.cache,
                        result.cover_metrics, grid.layout, result.jets, deadline, feedback);
        assert(grid.cover.empty() && result.jets.refresh_spans == 0);
    }
    model.x[h3::stateOffset(2) + 1] = 0;
    model.x[0] = 2;
    model.x[h3::stateOffset(2)] = -2;
    model.resetJets();
    h3::optimizeEnds(model, options, 2, settings, constraints, result.jets, deadline);
    assert(model.anchor_parameters == original);
}
} // namespace

/** @brief 串行执行 H3 输入和数值边界回归。 */
int main() {
    coverLimits();
    closedSegment();
    certificateInputs();
    hermiteLimits();
    offsetCurvature();
    tiltedAxes();
    tiltedCertificates();
    tiltedCaps();
    reversedSeed();
    failedAnchors();
}
