#ifndef MOKSHA_CORE_TELEMETRY_H
#define MOKSHA_CORE_TELEMETRY_H

#include "include/moksha.h"
#include "src/core/topology.h"
#include <cstdio>

namespace moksha {

class TelemetryLogger {
public:
    TelemetryLogger() noexcept = default;
    ~TelemetryLogger() noexcept { close(); }

    bool open(const char* jsonl_path) noexcept;
    void close() noexcept;

    void log_open_event(const char* model_path, const CpuFeatures& cpu, const moksha_config_t& cfg,
                        uint64_t arena_cap, bool kernel_uring_active) noexcept;
    void log_summary_event(const moksha_stats_t& stats) noexcept;

private:
    FILE* fp_ = nullptr;
};

} // namespace moksha

#endif // MOKSHA_CORE_TELEMETRY_H
