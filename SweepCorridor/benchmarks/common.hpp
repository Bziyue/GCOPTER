// SPDX-License-Identifier: MIT
#pragma once
#include <SweepCorridor.hpp>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <iostream>

namespace sc = SweepCorridor;
namespace cubic = SweepCorridor::internal::cubic;
namespace fs = std::filesystem;

/** 读取种子折线或障碍中心；跳过空行和以 # 开头的注释。 */
inline std::vector<sc::Vec3> readPoints(const fs::path& path) {
    std::ifstream file(path);
    if (!file)
        throw std::runtime_error("missing input: " + path.string());
    std::vector<sc::Vec3> points;
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty() || line[0] == '#')
            continue;
        std::istringstream row(line);
        sc::Vec3 point;
        if (!(row >> point[0] >> point[1] >> point[2]) || !point.allFinite())
            throw std::runtime_error("invalid point: " + path.string());
        points.push_back(point);
    }
    return points;
}

inline double seedLength(const std::vector<sc::Vec3>& seed) {
    double length = 0;
    for (std::size_t index = 1; index < seed.size(); ++index)
        length += (seed[index] - seed[index - 1]).norm();
    return length;
}

/** 沿用冻结基线的列序和 17 位有效数字，每段写出四个控制圆盘。 */
inline void writeGeometry(const cubic::Geometry& geometry, const fs::path& path) {
    std::ofstream out(path);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << std::setprecision(17) << "degree,u0,u1,cx,cy,cz,m00,m10,m20,m01,m11,m21\n";
    for (std::size_t index = 0; index < geometry.controls.size(); ++index) {
        const auto span = index / 4;
        out << 3 << ',' << geometry.breaks[span] << ',' << geometry.breaks[span + 1];
        for (double value : geometry.controls[index])
            out << ',' << value;
        out << '\n';
    }
    out.close();
}

/** 读取几何并检查分段连续性和每段控制圆盘数。 */
inline cubic::Geometry readGeometry(const fs::path& path) {
    std::ifstream input(path);
    if (!input)
        throw std::runtime_error("missing geometry: " + path.string());
    std::string line;
    std::getline(input, line);
    cubic::Geometry geometry;
    while (std::getline(input, line)) {
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream row(line);
        int degree;
        double begin, end;
        cubic::V9 control;
        row >> degree >> begin >> end;
        for (double& value : control)
            row >> value;
        if (!row || degree != 3 || !(end > begin) || !control.allFinite())
            throw std::runtime_error("invalid geometry: " + path.string());
        if (geometry.controls.empty())
            geometry.breaks.push_back(begin);
        if (geometry.controls.size() % 4 == 0)
            geometry.breaks.push_back(end);
        if (begin != geometry.breaks[geometry.breaks.size() - 2] || end != geometry.breaks.back())
            throw std::runtime_error("inconsistent span: " + path.string());
        geometry.controls.push_back(control);
    }
    if (geometry.controls.empty() || geometry.controls.size() % 4)
        throw std::runtime_error("incomplete geometry: " + path.string());
    return geometry;
}

/** 截取锚点间的核心区间，重新归一化到 [0, 1]。 */
inline cubic::Geometry restrictGeometry(const cubic::Geometry& geometry, double lower, double upper) {
    cubic::Geometry core;
    core.breaks.push_back(0);
    for (std::size_t span = 0; span < geometry.pieces(); ++span) {
        const double start = geometry.breaks[span];
        const double begin = std::max(lower, start);
        const double end = std::min(upper, geometry.breaks[span + 1]);
        if (!(end > begin))
            continue;
        const double width = geometry.breaks[span + 1] - start;
        const auto curve = cubic::restrictCurve<3>(geometry.curve(span), (begin - start) / width,
                                                  (end - start) / width);
        core.controls.insert(core.controls.end(), curve.begin(), curve.end());
        core.breaks.push_back((end - lower) / (upper - lower));
    }
    return core;
}

/** 按冻结实验的局部包围盒确定最大半径与中心偏移，不更改生成器默认值。 */
inline sc::Options optionsFor(const std::vector<sc::Vec3>& seed, const sc::Bounds& bounds) {
    sc::Options options;
    options.budget_ms = 10000;
    double diagonal = 0;
    sc::Vec3 end = seed.front();
    for (std::size_t index = 1; index < seed.size();) {
        const sc::Vec3 begin = end;
        if ((begin - seed[index]).norm() > 7)
            end = begin + (seed[index] - begin).normalized() * 7;
        else
            end = seed[index++];
        const sc::Vec3 lower = (begin.cwiseMin(end) - sc::Vec3::Constant(3))
                                   .cwiseMax(bounds.lower + sc::Vec3::Constant(.252));
        const sc::Vec3 upper = (begin.cwiseMax(end) + sc::Vec3::Constant(3))
                                   .cwiseMin(bounds.upper - sc::Vec3::Constant(.252));
        diagonal = std::max(diagonal, (upper - lower).norm());
    }
    options.max_radius = .5 * diagonal + .001;
    options.max_offset = diagonal + .001;
    return options;
}

/** 五点 Gauss 积分计算扫掠体积；重叠区域按参数覆盖次数计入。 */
inline double sweptVolume(const cubic::Geometry& geometry) {
    using sc::internal::h3::gaussNodes;
    using sc::internal::h3::gaussWeights;
    double volume = 0;
    for (std::size_t span = 0; span < geometry.pieces(); ++span) {
        const auto curve = geometry.curve(span);
        const double width = geometry.breaks[span + 1] - geometry.breaks[span];
        for (std::size_t index = 0; index < gaussNodes.size(); ++index) {
            const auto section = cubic::evaluate<3>(curve, gaussNodes[index], width);
            volume += std::acos(-1.) * width * gaussWeights[index] *
                      section.shape.col(0).cross(section.shape.col(1)).dot(section.first);
        }
    }
    return volume;
}
