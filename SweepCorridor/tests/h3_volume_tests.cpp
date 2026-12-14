#include "../benchmarks/common.hpp"
#include <cassert>

namespace h3 = SweepCorridor::internal::h3;

namespace {
constexpr double barrierWeight = .001;
constexpr double differenceStep = 1e-6;
constexpr int targetNode = 2;

/**
 * @brief 逐坐标核对含倾斜的目标梯度、近似曲率与精确线模型。
 * @param joint 已刷新且含完整支撑的内部节点联合块。
 * @param volume 当前全局正扫掠体积（立方米）。
 * @param direction 严格内点处的十七维联合增量（米）。
 */
void checkDerivatives(const h3::JointPatch& joint, double volume, const h3::JointVector& direction) {
    h3::JointVector gradient;
    h3::JointMatrix hessian;
    const double cost = joint.objective(direction, volume, barrierWeight, &gradient, &hessian);
    h3::JointVector fastGradient;
    h3::JointMatrix fastHessian;
    assert(std::isfinite(joint.objective<false>(direction, volume, barrierWeight, &fastGradient, &fastHessian)));
    assert((fastGradient - gradient).norm() < 1e-13);
    assert((fastHessian - hessian).norm() < 1e-13);

    // 正定近似舍去了 -V''/V，比较差分时把该项移回左侧。

    double gradientError = 0;
    double hessianError = 0;
    const double total = volume + joint.volume(direction) - joint.old_volume;
    for (int column = 0; column < h3::jointSize; ++column) {
        auto plus = direction;
        auto minus = direction;
        plus[column] += differenceStep;
        minus[column] -= differenceStep;
        h3::JointVector gradientPlus, gradientMinus, volumePlus, volumeMinus;
        const double costPlus = joint.objective(plus, volume, barrierWeight, &gradientPlus);
        const double costMinus = joint.objective(minus, volume, barrierWeight, &gradientMinus);
        joint.volume(plus, &volumePlus);
        joint.volume(minus, &volumeMinus);
        const double slope = (costPlus - costMinus) / (2 * differenceStep);
        const h3::JointVector curvature =
            (gradientPlus - gradientMinus + (volumePlus - volumeMinus) / total) / (2 * differenceStep);
        gradientError = std::max(gradientError, std::abs(slope - gradient[column]));
        hessianError = std::max(hessianError, (curvature - hessian.col(column)).norm());
    }
    std::cout << "joint_gradient_error=" << gradientError << " joint_hessian_error=" << hessianError << '\n';
    assert(gradientError < 1e-7 && hessianError < 1e-6);

    // 复用上轮存储后必须重新计算步长、体积和全部障碍项。

    const h3::JointVector search = .002 * h3::JointVector::Random();
    const auto line = joint.prepareLine(direction, search, volume, barrierWeight);
    auto storage = joint.prepareLine(direction, -search, volume, barrierWeight);
    const auto recycled = joint.prepareLine(direction, search, volume, barrierWeight, std::move(storage.barrier));
    assert(recycled.barrier.step == line.barrier.step);
    for (double alpha : {0., .2, .7, 1.}) {
        const double exact = line.delta(alpha);
        const double trial = joint.objective(direction + alpha * search, volume, barrierWeight);
        assert(std::abs(exact - (trial - cost)) < 1e-10);
        assert(recycled.delta(alpha) == exact);
        assert(recycled.sufficient(alpha, 0, exact + 1e-12));
        assert(!recycled.sufficient(alpha, 0, exact - 1e-12));
        assert(!recycled.sufficient(alpha, 2 * volume, 0));
    }
}
} // namespace

/** @brief 在非均匀网格与局部支撑上验证联合能量、导数和跨扫描缓存。 */
int main() {
    const std::vector<sc::Vec3> seed{{0, 0, 0}, {1, .4, .2}, {2, 1, .3}, {3, 1, 1}};
    auto model = h3::Model::fromSeed(seed, .4, .4, 1.5, {0, .09, .4, .71, 1});
    const double length = seedLength(seed);
    const auto geometry = model.geometry();
    const double volume = h3::sweptVolume(model, model.x);
    const sc::Options options;
    const sc::Bounds bounds{{-10, -10, -10}, {10, 10, 10}};
    const sc::ObstacleIndex empty({});
    cubic::QueryCache cache;
    cubic::CoverMetrics metrics;
    cubic::Deadline deadline(10000, cubic::Clock::now());
    cubic::CoverLayout layout(model.basis.breaks, seed, bounds, options);
    auto cover = cubic::mapCover(geometry, empty, bounds, options, cache, metrics, deadline, layout, false);
    const auto original = cover;
    for (auto plane : original) {
        plane.begin = .17;
        plane.end = .83;
        cover.push_back(plane);
    }
    h3::GroupBuildMetrics grouping;
    const auto groups = h3::buildSupportGroups(model, cover, grouping);
    std::vector<std::vector<const h3::NodalGroup*>> byNode(model.basis.count);
    for (const auto& group : groups->groups) {
        for (int index = 0; index < group.count; ++index) {
            byNode[group.first / h3::stateSize + index].push_back(&group);
        }
    }

    // 独立积分二阶导数能量差，包括节点值与共享导数的交叉项。

    double energyError = 0;
    for (int node = 0; node < model.basis.count; ++node) {
        h3::JointPatch patch(model, geometry, node, length, options, 1., byNode[node]);
        const h3::JointVector delta = .01 * h3::JointVector::Random();
        double actual = 0;
        for (int span = patch.patch.begin; span < patch.patch.end; ++span) {
            const double width = model.basis.breaks[span + 1] - model.basis.breaks[span];
            for (double position : {.5 - .5 / std::sqrt(3.), .5 + .5 / std::sqrt(3.)}) {
                const auto before = cubic::evaluate<3>(geometry.curve(span), position, width);
                const auto after = cubic::evaluate<3>(patch.curve(span, delta), position, width);
                const double center = after.second.squaredNorm() - before.second.squaredNorm();
                const double shape = after.shape_second.squaredNorm() - before.shape_second.squaredNorm();
                actual += .5 * width / (length * length * length) *
                          (h3::OptimizerSettings::center_energy * center + h3::OptimizerSettings::shape_energy * shape);
            }
        }
        const sc::Vec3 offset = model.x.segment<3>(h3::stateOffset(node));
        actual += h3::OptimizerSettings::offset_weight * model.basis.weight(node) *
                  ((offset + delta.head<3>()).squaredNorm() - offset.squaredNorm());
        const double predicted = patch.energy_gradient.dot(delta) + .5 * delta.dot(patch.energy_hessian * delta);
        energyError = std::max(energyError, std::abs(actual - predicted));
    }
    std::cout << "joint_closed_energy_error=" << energyError << '\n';
    assert(energyError < 1e-10);
    h3::JointPatch joint(model, geometry, targetNode, length, options, 1., byNode[targetNode]);
    const h3::JointVector direction = .005 * h3::JointVector::Random();
    checkDerivatives(joint, volume, direction);

    // 邻居、当前倾斜和导数均变化时，刷新应与重建、复用支撑完全一致。

    model.x.segment<3>(h3::stateOffset(1)) += sc::Vec3(.003, -.002, .001);
    model.jets[3] += .01 * h3::V9::Random();
    model.tilts.assign(model.basis.count, Eigen::Vector2d::Zero());
    model.tilts[targetNode] << .03, -.02;
    model.cacheQuadrature();
    const auto moved = model.geometry();
    joint.refresh(moved);
    checkDerivatives(joint, h3::sweptVolume(model, model.x), direction);
    const h3::JointPatch rebuilt(model, moved, targetNode, length, options, 1., byNode[targetNode]);
    h3::JointVector expectedGradient;
    h3::JointMatrix expectedHessian;
    const double expected = rebuilt.objective(direction, volume, barrierWeight, &expectedGradient, &expectedHessian);
    const auto compare = [&](const h3::JointPatch& candidate) {
        h3::JointVector gradient;
        h3::JointMatrix hessian;
        const double cost = candidate.objective(direction, volume, barrierWeight, &gradient, &hessian);
        assert(std::abs(cost - expected) < 1e-11);
        assert((gradient - expectedGradient).norm() < 1e-10);
        assert((hessian - expectedHessian).norm() < 1e-10);
    };
    compare(joint);
    h3::Problem assembled(model, cover, length, options, h3::OptimizerSettings{}, {}, nullptr, false);
    std::vector<const h3::NodalGroup*> shared;
    for (const auto& group : assembled.geometry->groups) {
        const int first = group.first / h3::stateSize;
        if (first <= targetNode && targetNode < first + group.count) {
            shared.push_back(&group);
        }
    }
    compare(h3::JointPatch(model, moved, targetNode, length, options, 1., shared));
    h3::OptimizerSettings settings;
    settings.refresh_rounds = 0;
    settings.end_steps = 0;
    const auto result = h3::generate(seed, empty, bounds, options, settings);
    assert(result.status == sc::Status::Success);
    assert(cubic::certify(result.corridor, result.cover, options.certificate_depth, settings.regularity(length)).safe());
}
