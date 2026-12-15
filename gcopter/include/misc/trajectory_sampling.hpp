#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace gcopter::detail
{
/** @brief 轨迹折线的采样计划。LINE_LIST 每段写入两个顶点，总数不超过十万。 */
struct TrajectorySampling
{
    static constexpr std::size_t max_intervals = 50000;
    std::size_t intervals = 0;
    double step = 0.01;

    /** @brief 在除法与整数转换之前排除非法时长并限制采样数。 @param duration 总时长（秒）。 */
    explicit TrajectorySampling(double duration)
    {
        if (!std::isfinite(duration) || duration <= 0.0)
        {
            return;
        }
        if (duration >= max_intervals * step)
        {
            intervals = max_intervals;
            step = duration / intervals;
        }
        else
        {
            intervals = static_cast<std::size_t>(std::ceil(duration / step));
        }
    }

    /**
     * @brief 避免累计步长误差和末次采样外推。
     * @param index 采样序号，从 0 到 intervals。
     * @param start 原始首断点。
     * @param end 原始末断点。
     * @return 最后一项直接采用原始末断点。
     */
    double time(std::size_t index, double start, double end) const
    {
        return index == intervals ? end : std::min(end, start + step * index);
    }
};
} // namespace gcopter::detail
