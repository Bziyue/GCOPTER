#include "smooth_union_mesh.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>

/** @brief 在有障碍物的三维折线路径上检查等值面残差、绕序和每条网格边的共享次数。 */
int main() {
    using namespace SweepCorridor;
    namespace mesh = gcopter::direct::smooth_mesh;
    const Bounds bounds{{-6, -5, -3}, {6, 5, 4}};
    const std::vector<Vec3> seed{{-3, 0, 0}, {1, 0, 0.5}, {1, 2, 1.5}};
    const auto map = ObstacleIndex::fromOccupiedVoxels({{0, 1, 0.5}, {2, 2, 1}, {-2, -1, 0}}, 0.25);
    const auto result = SmoothUnionGenerator().generate(seed, map, bounds);
    if (!result) {
        throw std::runtime_error(result.message);
    }
    const auto& corridor = result.corridor;
    const auto surface = mesh::extract(corridor);
    const auto& points = surface.points;
    if (surface.type != mesh::Marker::TRIANGLE_LIST || points.empty() || points.size() % 3 != 0) {
        throw std::runtime_error("expected a nonempty triangle list");
    }

    using Vertex = std::array<double, 3>;
    std::map<std::pair<Vertex, Vertex>, int> edges;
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
            if (!vertices[corner].allFinite() || !(residual < 0.08)) {
                throw std::runtime_error("invalid zero-set vertex");
            }
            max_error = std::max(max_error, residual);
            ++edges[std::minmax(first, second)];
        }
        const Vec3 normal = (vertices[1] - vertices[0]).cross(vertices[2] - vertices[0]);
        const Vec3 center = (vertices[0] + vertices[1] + vertices[2]) / 3.0;
        if (normal.dot(corridor.query(center).gradient) > 0) {
            ++outward;
        }
    }
    for (const auto& edge : edges) {
        if (edge.second != 2) {
            throw std::runtime_error("surface is not watertight");
        }
    }
    const auto triangles = points.size() / 3;
    if (outward <= 0.98 * triangles) {
        throw std::runtime_error("incorrect triangle winding");
    }
    std::cout << "triangles=" << triangles << " outward=" << outward << " max_error=" << max_error << '\n';
}
