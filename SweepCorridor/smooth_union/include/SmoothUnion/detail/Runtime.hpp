#pragma once

#include <chrono>
#include <exception>

namespace SmoothUnion::detail {

using Clock = std::chrono::steady_clock;

/** @brief 仅在构造内部传播超时，公开入口转为状态码。 */
struct DeadlineExceeded : std::exception {};

/** @brief 计算耗时。 @param start 单调时钟起点。 @return 已过毫秒数。 */
inline double elapsedMs(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

/** @brief 一次生成独享的时限，地图查询和裁面共享工作计数器。 */
class Deadline {
    Clock::time_point start_;
    double budget_;
    unsigned work_ = 0;

public:
    /** @brief 启用时限。 @param budget 毫秒预算。 @param start 构造入口时刻。 */
    explicit Deadline(double budget, Clock::time_point start = Clock::now()) : start_(start), budget_(budget) {
    }

    /** @brief 立即检查，超时中断本次生成。 */
    void check() const {
        if (elapsedMs(start_) > budget_) {
            throw DeadlineExceeded{};
        }
    }

    /** @brief 累计内层循环工作，每 1024 次同步单调时钟。 */
    void obstacle() {
        if ((++work_ & 1023u) == 0) {
            check();
        }
    }
};

} // namespace SmoothUnion::detail
