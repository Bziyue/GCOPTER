#include "audit_cover.hpp"
#include "common.hpp"
#include <openssl/evp.h>

namespace {

/** xyz 点云按指定语义建图；球模式使用同一分辨率下的体素外接球。 */
sc::ObstacleIndex makeMap(const std::vector<sc::Vec3>& cloud, const std::string& mode,
                          double resolution) {
    if (mode == "voxels")
        return sc::ObstacleIndex::fromOccupiedVoxels(cloud, resolution);
    if (mode == "points")
        return sc::ObstacleIndex::fromPoints(cloud);
    if (mode != "spheres")
        throw std::invalid_argument("mode must be voxels, points or spheres");

    std::vector<sc::Sphere> spheres;
    spheres.reserve(cloud.size());
    for (const auto& center : cloud)
        spheres.push_back({center, std::sqrt(3.) * resolution / 2});
    return sc::ObstacleIndex(std::move(spheres));
}

/** 从导出几何独立反求锚点。局部牛顿法失败时逐段寻找平面交点。 */
double anchorParameter(const cubic::Geometry& geometry, const sc::Vec3& point, double param) {
    auto inside = [&](const sc::Section& section) {
        const auto& shape = section.shape;
        const Eigen::Vector2d local = (shape.transpose() * shape).inverse() *
                                      shape.transpose() * (point - section.center);
        return local.squaredNorm() <= 1 + 1e-8;
    };
    for (int iteration = 0; iteration < 30; ++iteration) {
        const auto section = geometry.section(param);
        const sc::Vec3 offset = point - section.center;
        const sc::Vec3 normal = section.shape.col(0).cross(section.shape.col(1));
        const sc::Vec3 derivative = section.shape_first.col(0).cross(section.shape.col(1)) +
                                    section.shape.col(0).cross(section.shape_first.col(1));
        const double value = normal.dot(offset);
        if (std::abs(value) / normal.norm() < 1e-8) {
            if (inside(section))
                return param;
            break;
        }
        const double slope = derivative.dot(offset) - normal.dot(section.first);
        const double next = std::clamp(param - value / slope, 0., 1.);
        if (!std::isfinite(next) || next == param)
            break;
        param = next;
    }

    auto plane = [&](double position) {
        const auto section = geometry.section(position);
        return (point - section.center).dot(section.shape.col(0).cross(section.shape.col(1)));
    };
    for (size_t span = 0; span < geometry.pieces(); ++span) {
        double lower = geometry.breaks[span];
        double upper = geometry.breaks[span + 1];
        double left = plane(lower);
        if (left * plane(upper) > 0)
            continue;
        for (int iteration = 0; iteration < 45; ++iteration) {
            const double mid = .5 * (lower + upper);
            const double value = plane(mid);
            if (left * value <= 0) {
                upper = mid;
            } else {
                lower = mid;
                left = value;
            }
        }
        const double root = .5 * (lower + upper);
        if (inside(geometry.section(root)))
            return root;
    }
    throw std::runtime_error("anchor outside exported corridor");
}

/** 在每个内部节点比较左右极限，按种子长度归一化一阶导数误差。 */
double continuityError(const cubic::Geometry& geometry, double length) {
    double error = 0;
    const auto& knots = geometry.breaks;
    for (int span = 1; span < int(geometry.pieces()); ++span) {
        const auto left = cubic::evaluate<3>(geometry.curve(span - 1), 1, knots[span] - knots[span - 1]);
        const auto right = cubic::evaluate<3>(geometry.curve(span), 0, knots[span + 1] - knots[span]);
        error = std::max({error, (left.center - right.center).norm(), (left.shape - right.shape).norm(),
                          (left.first - right.first).norm() / length,
                          (left.shape_first - right.shape_first).norm() / length});
    }
    return error;
}

/** 对实际写出的 CSV 字节求摘要，文件读写不计入生成耗时。 */
std::string sha256(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    input.exceptions(std::ios::badbit | std::ios::failbit);
    const std::string bytes(std::istreambuf_iterator<char>{input}, {});
    unsigned char digest[EVP_MAX_MD_SIZE];
    unsigned int size = 0;
    if (EVP_Digest(bytes.data(), bytes.size(), digest, &size, EVP_sha256(), nullptr) != 1)
        throw std::runtime_error("SHA256 failed");
    std::ostringstream hex;
    hex << std::hex << std::setfill('0');
    for (unsigned int index = 0; index < size; ++index)
        hex << std::setw(2) << unsigned(digest[index]);
    return hex.str();
}

/** 对成功样本复核证书、锚点和原始障碍，再分别导出完整走廊及锚点间核心。 */
void verifyAndExport(const sc::Result& result, const std::vector<sc::Vec3>& seed,
                     const sc::ObstacleIndex& map, const sc::Options& options,
                     const fs::path& output, std::ostream& report) {
    const double length = seedLength(seed);
    const cubic::Geometry geometry{result.corridor.knots(), result.corridor.controls()};
    const auto cert = sc::certify(result.corridor, result.support_planes, length);
    const double error = continuityError(geometry, length);
    if (!cert.safe() || !(error < 1e-12) || !(cert.cone_relative_margin >= .15))
        throw std::runtime_error("support, Jacobian or C1 verification failed");
    const double pad = options.robot_radius + options.safety_margin + options.certificate_margin;
    if (!sc::benchmark::auditObstacleCover(geometry, result.support_planes, map, pad))
        throw std::runtime_error("incomplete original obstacle coverage");

    const double begin = anchorParameter(geometry, seed.front(), 0);
    const double end = anchorParameter(geometry, seed.back(), 1);
    if (!(begin < end))
        throw std::runtime_error("unordered anchor parameters");
    const auto core = restrictGeometry(geometry, begin, end);
    writeGeometry(geometry, output / "corridor.csv");
    writeGeometry(core, output / "core.csv");
    report << ",\"obstacle_audit\":true,\"c1_error\":" << error
           << ",\"anchor_begin\":" << begin << ",\"anchor_end\":" << end
           << ",\"jacobian_relative_lower_bound\":" << cert.cone_relative_margin
           << ",\"core_swept_volume\":" << sweptVolume(core)
           << ",\"swept_volume\":" << sweptVolume(geometry)
           << ",\"geometry_sha256\":\"" << sha256(output / "corridor.csv") << '"';
}
}

/** 单例基准：标准输出仅写一行 JSON，生成失败与验证异常分开处理。 */
int main(int argc, char** argv) try {
    if (argc < 10 || (argc - 10) % 2)
        throw std::invalid_argument("seed map output xmin ymin zmin xmax ymax zmax "
                                    "[--mode voxels|points|spheres] [--resolution metres] [--repeat count]");
    std::string mode = "voxels";
    double resolution = .25;
    int repetitions = 1;
    for (int index = 10; index < argc; index += 2) {
        const std::string flag = argv[index];
        if (flag == "--mode")
            mode = argv[index + 1];
        else if (flag == "--resolution")
            resolution = std::stod(argv[index + 1]);
        else if (flag == "--repeat")
            repetitions = std::stoi(argv[index + 1]);
        else
            throw std::invalid_argument("unknown option: " + flag);
    }
    if (!(resolution > 0) || !std::isfinite(resolution))
        throw std::invalid_argument("invalid resolution");
    const auto seed = readPoints(argv[1]);
    if (seed.size() < 2)
        throw std::invalid_argument("seed requires at least two points");
    const auto map = makeMap(readPoints(argv[2]), mode, resolution);
    const fs::path output = argv[3];
    fs::create_directories(output);
    const sc::Bounds bounds{{std::stod(argv[4]), std::stod(argv[5]), std::stod(argv[6])},
                            {std::stod(argv[7]), std::stod(argv[8]), std::stod(argv[9])}};
    const auto options = optionsFor(seed, bounds);
    if (repetitions < 1)
        throw std::invalid_argument("invalid repeat count");

    // 多次测量时先预热，计时不含地图构造、审计和导出。

    std::vector<double> timings;
    sc::Result result;
    for (int run = repetitions > 1 ? -1 : 0; run < repetitions; ++run) {
        const auto start = cubic::Clock::now();
        auto sample = sc::Generator(options).generate(seed, map, bounds);
        const double elapsed = cubic::elapsedMs(start);
        if (run >= 0)
            timings.push_back(elapsed);
        if (run > 0 && sample.status != result.status)
            throw std::runtime_error("inconsistent status across runs");
        result = std::move(sample);
    }
    std::sort(timings.begin(), timings.end());
    const double elapsed = .5 * (timings[repetitions / 2] + timings[(repetitions - 1) / 2]);

    std::ostringstream report;
    report << std::setprecision(17) << "{\"mode\":\"" << mode << "\",\"status\":\""
           << sc::statusName(result.status) << "\",\"wall_ms\":" << elapsed;
    if (result)
        verifyAndExport(result, seed, map, options, output, report);
    std::cout << report.str() << "}\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
