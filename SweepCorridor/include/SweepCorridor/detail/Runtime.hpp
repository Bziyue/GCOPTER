// SPDX-License-Identifier: MIT
#pragma once
#include "SupportPlane.hpp"
#include <chrono>
#include <stdexcept>

namespace SweepCorridor::internal::cubic {
using Clock=std::chrono::steady_clock;
struct DeadlineExceeded:std::runtime_error {
  DeadlineExceeded():std::runtime_error("cubic generation deadline"){}
};
inline double elapsedMs(Clock::time_point start) {
  return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
// Stage profiling is opt-in; normal generation only measures its total time.
class StageTimer {
  bool enabled;
  Clock::time_point start;
public:
  explicit StageTimer(bool profile):enabled(profile) {if(enabled)start=Clock::now();}
  double elapsed()const{return enabled?elapsedMs(start):0;}
  void restart(){if(enabled)start=Clock::now();}
};
// Poll at stage/patch/Newton boundaries. Inner obstacle loops only increment
// a counter, checking the deadline once per 1024 selected obstacles.
class Deadline {
    Clock::time_point start;
    double budget_ms;
    unsigned work = 0;
public:
    /** @brief 保存起点和浮点毫秒预算，避免将超长预算转换为整数时钟刻度。 */
    explicit Deadline(double milliseconds, Clock::time_point origin = Clock::now())
        : start(origin), budget_ms(milliseconds) {
    }

    /** @brief 已用时间超过预算时中断生成。 */
    void check() const {
        if (elapsedMs(start) > budget_ms) {
            throw DeadlineExceeded{};
        }
    }

    /** @brief 每处理一千零二十四个候选障碍检查一次预算。 */
    void obstacle() {
        if ((++work & 1023u) == 0) {
            check();
        }
    }
};
}
