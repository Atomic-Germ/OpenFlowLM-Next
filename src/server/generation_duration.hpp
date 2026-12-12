/// Monotonic elapsed generation time in nanoseconds.
#pragma once

#include <chrono>
#include <cstdint>

namespace oflm::server {

using GenerationClock = std::chrono::steady_clock;

inline uint64_t generation_duration_ns(GenerationClock::time_point start,
                                       GenerationClock::time_point end) {
    if (end <= start) return 0;
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());
}

} // namespace oflm::server
