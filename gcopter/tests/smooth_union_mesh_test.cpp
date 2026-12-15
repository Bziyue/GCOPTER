#include "smooth_union_mesh.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <vector>

namespace {

using namespace SmoothUnion;
namespace mesh = gcopter::direct::smooth_mesh;

/**
 * @brief 同时复核场值残差、总体外向性以及每条共享边的两个相反方向。
 * @param corridor 非空的 W 走廊。
 * @param surface 该走廊导出的等值面。
 * @return 无返回值；网格开裂、重复或绕序错误时抛出异常。
 */
void checkSurface(const Corridor& corridor, const mesh::Marker& surface) {
    const auto& points = surface.points;
    if (surface.type != mesh::Marker::TRIANGLE_LIST || points.empty() || points.size() % 3 != 0) {
        throw std::runtime_error("expected a nonempty triangle list");
    }
    if (surface.colors.size() != points.size() || surface.colors.front() != surface.color ||
        surface.colors.back() != surface.color) {
        throw std::runtime_error("missing uniform vertex colors");
    }

    using Vertex = std::array<double, 3>;
    std::map<std::pair<Vertex, Vertex>, std::array<int, 2>> edges;
    std::size_t outward = 0;
    double max_error = 0;
    for (std::size_t index = 0; index < points.size(); index += 3) {
        std::array<Vec3, 3> vertices;
        for (int corner = 0; corner < 3; ++corner) {
            const auto& point = points[index + corner];
            const auto& next = points[index + (corner + 1) % 3];
            const Vertex first{point.x, point.y, point.z};
            const Vertex second{next.x, next.y, next.z};
            vertices[corner] = Vec3(point.x, point.y, point.z);
            const double residual = std::abs(corridor.query(vertices[corner]).value);
            if (!vertices[corner].allFinite() || !(residual < 0.0006)) {
                throw std::runtime_error("invalid zero-set vertex");
            }
            max_error = std::max(max_error, residual);
            ++edges[std::minmax(first, second)][first < second];
        }
        const Vec3 normal = (vertices[1] - vertices[0]).cross(vertices[2] - vertices[0]);
        const Vec3 center = (vertices[0] + vertices[1] + vertices[2]) / 3.0;
        if (normal.dot(corridor.query(center).gradient) > 0) {
            ++outward;
        }
    }
    for (const auto& edge : edges) {
        if (edge.second[0] != 1 || edge.second[1] != 1) {
            throw std::runtime_error("expected each directed edge exactly once");
        }
    }
    const auto triangles = points.size() / 3;
    if (outward <= 0.98 * triangles) {
        throw std::runtime_error("incorrect triangle winding");
    }
    std::cout << "triangles=" << triangles << " outward=" << outward << " max_error=" << max_error << '\n';
}

/**
 * @brief 要求薄走廊每段中部均有三角形，不能仅以整张网格非空判定成功。
 * @return 无返回值；任一主段缺失时抛出异常。
 */
void thinCorridor() {
    Options options;
    options.local_range = 0.1;
    const Bounds bounds{Vec3::Constant(-5), Vec3::Constant(5)};
    const std::vector<Vec3> seed{{0, 0, 0}, {1.3, 0, 0}, {1.3, 1.4, 1.4}};
    const auto result = Generator(options).generate(seed, ObstacleMap({}), bounds);
    if (!result || result.corridor.primaryCellCount() != 2) {
        throw std::runtime_error("expected two thin segments");
    }
    const auto surface = mesh::extract(result.corridor);
    checkSurface(result.corridor, surface);
    for (std::size_t index = 0; index < result.corridor.primaryCellCount(); ++index) {
        const auto& cell = result.corridor.cells()[index];
        const Vec3 midpoint = (cell.first + cell.last) / 2;
        bool covered = false;
        for (std::size_t face = 0; face < surface.points.size(); face += 3) {
            Vec3 center = Vec3::Zero();
            for (int corner = 0; corner < 3; ++corner) {
                const auto& point = surface.points[face + corner];
                center += Vec3(point.x, point.y, point.z) / 3;
            }
            if ((center - midpoint).norm() < 2 * options.local_range) {
                covered = true;
                break;
            }
        }
        if (!covered) {
            throw std::runtime_error("missing thin segment");
        }
    }
}

/**
 * @brief 用细长折线强制切换稠密和稀疏缓存，核对顶点、接缝及圆角处的插值残差。
 * @return 无返回值；不同缓存的三角面不一致或精度不足时抛出异常。
 */
void latticeModes() {
    Options options;
    options.local_range = 0.5;
    options.explore_rays = 0;
    const Bounds bounds{Vec3::Constant(-8), Vec3::Constant(8)};
    const std::vector<Vec3> seed{{-3, -3, -3}, {-3, 3, -3}, {3, 3, -3}, {3, 3, 3}};
    const auto result = Generator(options).generate(seed, ObstacleMap({}), bounds);
    if (!result) {
        throw std::runtime_error(result.message);
    }
    const auto& corridor = result.corridor;
    const auto dense = mesh::extract(corridor);
    mesh::Budget budget;
    std::vector<mesh::GridBox> boxes;
    const auto origin = corridor.bounds().lower;
    budget.max_samples = mesh::planGrid(corridor, origin, 0.16, budget, mesh::Clock::now(), boxes);
    if (budget.max_samples == 0 || budget.max_samples >= 42 * 42 * 42) {
        throw std::runtime_error("expected a sparse grid at the original resolution");
    }
    const auto sparse = mesh::extract(corridor, budget);
    if (dense.points != sparse.points) {
        throw std::runtime_error("lattice cache changed the surface");
    }
    checkSurface(corridor, sparse);
    std::size_t accurate = 0;
    for (const auto& point : sparse.points) {
        if (std::abs(corridor.query({point.x, point.y, point.z}).value) <= 0.001) {
            ++accurate;
        }
    }
    if (accurate < 0.99 * sparse.points.size()) {
        throw std::runtime_error("too many inaccurate zero crossings");
    }
}

/**
 * @brief 逐格实测折角附近的横向变号边，验证跳步后仍以真实端点插值。
 * @return 无返回值，缺少交点或使用估计值插值时抛出异常。
 */
void exactCrossings() {
    const Bounds bounds{{-10, -10, -1}, {10, 10, 3}};
    const std::vector<Vec3> seed{{-2, 0, 0}, {2, 0, 0}, {2, 3, 0}};
    const auto map = ObstacleMap::fromOccupiedVoxels({{-1.5, -2.5, 0.5}}, 0.25);
    const auto result = Generator().generate(seed, map, bounds);
    if (!result || !result.corridor.contains({-2, -3, 0})) {
        throw std::runtime_error("uncovered corner");
    }
    const auto& corridor = result.corridor;
    const Vec3 origin = corridor.bounds().lower;
    constexpr double step = 0.23;
    const auto start = mesh::Clock::now();
    std::vector<mesh::GridBox> boxes;
    const auto count = mesh::planGrid(corridor, origin, step, {}, start, boxes);
    const auto surface = mesh::extractGrid(corridor, origin, step, boxes, count, {}, start);
    std::set<std::array<double, 3>> vertices;
    for (const auto& point : surface.points) {
        vertices.insert({point.x, point.y, point.z});
    }
    const auto sample = [&](const mesh::Grid& key) {
        const Vec3 point = origin + step * key.cast<double>();
        const auto jet = corridor.query(point);
        return mesh::Sample{key, point, jet.value, jet.gradient};
    };
    std::size_t crossings = 0;
    for (const auto& box : boxes) {
        for (int z = box.lower.z(); z <= box.upper.z(); ++z) {
            for (int y = box.lower.y(); y <= box.upper.y(); ++y) {
                auto left = sample({box.lower.x(), y, z});
                for (int x = box.lower.x() + 1; x <= box.upper.x(); ++x) {
                    const auto right = sample({x, y, z});
                    if ((left.value <= 0) != (right.value <= 0)) {
                        const Vec3 point = left.value <= 0 ? mesh::interpolate(corridor, left, right)
                                                          : mesh::interpolate(corridor, right, left);
                        if (!vertices.count({point.x(), point.y(), point.z()})) {
                            throw std::runtime_error("incorrect crossing after lattice skip");
                        }
                        ++crossings;
                    }
                    left = right;
                }
            }
        }
    }
    if (crossings == 0) {
        throw std::runtime_error("expected transverse crossings");
    }
}

/**
 * @brief 用重叠大框验证预检降采样，逐项压低限额并要求受控失败。
 * @return 无返回值；未降采样、超限返回部分网格或未超时均抛出异常。
 */
void extractionLimits() {
    Options options;
    options.local_range = 41;
    options.explore_rays = 0;
    const Bounds bounds{Vec3::Constant(-40), Vec3::Constant(40)};
    const std::vector<Vec3> seed{{-1, 0, 0}, {1, 0, 0}, {-1, 0, 0}};
    const auto result = Generator(options).generate(seed, ObstacleMap({}), bounds);
    if (!result) {
        throw std::runtime_error(result.message);
    }
    const auto& corridor = result.corridor;
    mesh::Budget budget;
    budget.max_samples = 32000;
    budget.max_triangles = 40000;
    const auto surface = mesh::extract(corridor, budget);
    if (surface.points.empty() || surface.points.size() / 3 > budget.max_triangles) {
        throw std::runtime_error("large box was not resampled within budget");
    }
    auto reduced = budget;
    reduced.max_triangles = surface.points.size() / 6;
    const auto coarse = mesh::extract(corridor, reduced);
    if (coarse.points.empty() || coarse.points.size() / 3 > reduced.max_triangles) {
        throw std::runtime_error("triangle budget did not trigger resampling");
    }
    const auto expectFailure = [&](const mesh::Budget& limited) {
        try {
            mesh::extract(corridor, limited);
        } catch (const std::runtime_error&) {
            return;
        }
        throw std::runtime_error("extraction unexpectedly succeeded beyond budget");
    };
    for (auto member : {&mesh::Budget::max_samples, &mesh::Budget::max_crossings, &mesh::Budget::max_triangles}) {
        auto limited = budget;
        limited.*member = 1;
        expectFailure(limited);
    }
    budget.timeout_ms = 1e-12;
    expectFailure(budget);
}

/**
 * @brief 分别构造格点乘积超出整数范围和两倍中点索引溢出的局部框。
 * @return 无返回值；初始网格通过预检或重复框没有去重时抛出异常。
 */
void gridOverflow() {
    Options options;
    options.explore_rays = 0;
    const std::vector<Vec3> seed{{-1, 0, 0}, {1, 0, 0}, {-1, 0, 0}};
    for (double range : {1e8, 1e12}) {
        options.local_range = range;
        const Bounds bounds{Vec3::Constant(-range), Vec3::Constant(range)};
        const auto result = Generator(options).generate(seed, ObstacleMap({}), bounds);
        if (!result) {
            throw std::runtime_error(result.message);
        }
        const auto& corridor = result.corridor;
        const Vec3 origin = corridor.bounds().lower;
        std::vector<mesh::GridBox> boxes;
        const auto start = mesh::Clock::now();
        if (mesh::planGrid(corridor, origin, 0.28, {}, start, boxes) != 0 ||
            mesh::planGrid(corridor, origin, range / 8, {}, start, boxes) == 0 || boxes.size() != 1) {
            throw std::runtime_error("invalid grid preflight or duplicate box");
        }
    }
}

/** @brief 验证任意网格原点负索引不越界，且极窄受阻通道仍能提取非空等值面。 */
void negativeOriginAndPinchedChannel() {
    {
        Options options;
        options.local_range = 1.0;
        options.explore_rays = 0;
        const auto result = Generator(options).generate(
            {{-1, 0, 0}, {1, 0, 0}}, ObstacleMap::fromPoints({}), {{-5, -5, -5}, {5, 5, 5}});
        if (!result) {
            throw std::runtime_error(result.message);
        }
        std::vector<mesh::GridBox> boxes;
        const auto start = mesh::Clock::now();
        const auto estimate = mesh::planGrid(result.corridor, Vec3::Zero(), 0.25, {}, start, boxes);
        if (estimate == 0) {
            throw std::runtime_error("unexpected zero estimate for centered origin");
        }
        const auto surface = mesh::extractGrid(result.corridor, Vec3::Zero(), 0.25, boxes, estimate, {}, start);
        if (surface.points.empty()) {
            throw std::runtime_error("empty mesh for negative grid indices");
        }
    }
    {
        Options options;
        options.local_range = 0.84;
        options.explore_rays = 0;
        const auto map = ObstacleMap::fromPoints({{0, 0.26, 0}, {0, -0.26, 0}});
        const auto result = Generator(options).generate(
            {{-1, 0, 0}, {1, 0, 0}}, map, {{-5, -5, -5}, {5, 5, 5}});
        if (!result) {
            throw std::runtime_error(result.message);
        }
        const auto surface = mesh::extract(result.corridor);
        if (surface.points.empty()) {
            throw std::runtime_error("empty mesh on narrow pinched channel");
        }
    }
}

/** @brief 即使端点斜率近似线性，也必须复核跨越多单元的插值残差。 */
void hermiteResidual() {
    Options options;
    options.explore_rays = 0;
    const auto map = ObstacleMap::fromPoints({{0, 0, 0}});
    const Bounds world{Vec3::Constant(-10), Vec3::Constant(10)};
    const auto result = Generator(options).generate({{-2, -2, 0}, {0.25, -2, 0}, {-2.75, 2, 0}}, map, world);
    if (!result) {
        throw std::runtime_error(result.message);
    }
    const auto sample = [&](int row, double y) {
        const Vec3 point{-0.026, y, 0};
        const auto jet = result.corridor.query(point);
        return mesh::Sample{{0, row, 0}, point, jet.value, jet.gradient};
    };
    const auto a = sample(0, -2.052);
    const auto b = sample(1, 1.948);
    if ((a.value <= 0) == (b.value <= 0)) {
        throw std::runtime_error("missing sign change");
    }
    const Vec3 root = a.value <= 0 ? mesh::interpolate(result.corridor, a, b)
                                   : mesh::interpolate(result.corridor, b, a);
    if (!(root.y() >= a.point.y() && root.y() <= b.point.y() &&
          std::abs(result.corridor.query(root).value) < 0.0006)) {
        throw std::runtime_error("unchecked Hermite crossing");
    }
}

/** @brief 首段已有表面时仍须覆盖局部收窄的第二段，预算不足不能返回首段。 */
void partialChannel() {
    Options options;
    options.local_range = 0.84;
    options.local_progress = 4;
    options.explore_rays = 0;
    const auto map = ObstacleMap::fromPoints({{2, 0.26, 0}, {2, -0.26, 0}});
    const Bounds world{Vec3::Constant(-10), Vec3::Constant(10)};
    const auto result = Generator(options).generate({{-4, 0, 0}, {4, 0, 0}}, map, world);
    if (!result || result.corridor.primaryCellCount() != 2) {
        throw std::runtime_error("expected two main segments");
    }
    const auto surface = mesh::extract(result.corridor);
    checkSurface(result.corridor, surface);
    for (double end : {-3.0, 3.0}) {
        if (std::none_of(surface.points.begin(), surface.points.end(), [end](const auto& point) {
                return std::abs(point.x - end) < 0.16;
            })) {
            throw std::runtime_error("missing end of narrow channel");
        }
    }
    mesh::Budget budget;
    budget.max_samples = 100;
    try {
        mesh::extract(result.corridor, budget);
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("partial surface returned with insufficient budget");
}

} // namespace

/**
 * @brief 验证三维折线、薄段和大框的 W 等值面提取。
 * @return 所有检查通过时返回零。
 */
int main() {
    const Bounds bounds{{-6, -5, -3}, {6, 5, 4}};
    const std::vector<Vec3> seed{{-3, 0, 0}, {1, 0, 0.5}, {1, 2, 1.5}};
    const auto map = ObstacleMap::fromOccupiedVoxels({{0, 1, 0.5}, {2, 2, 1}, {-2, -1, 0}}, 0.25);
    const auto result = Generator().generate(seed, map, bounds);
    if (!result) {
        throw std::runtime_error(result.message);
    }
    checkSurface(result.corridor, mesh::extract(result.corridor));
    thinCorridor();
    latticeModes();
    exactCrossings();
    extractionLimits();
    gridOverflow();
    negativeOriginAndPinchedChannel();
    hermiteResidual();
    partialChannel();
    return 0;
}
