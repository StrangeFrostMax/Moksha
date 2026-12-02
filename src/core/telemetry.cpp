#include "src/core/telemetry.h"

namespace moksha {

namespace {
void json_escape_str(const char* src, char* dst, size_t dst_cap) noexcept {
    if (!dst || dst_cap == 0) return;
    if (!src) {
        dst[0] = '\0';
        return;
    }
    size_t w = 0;
    for (size_t i = 0; src[i] != '\0' && w + 2 < dst_cap; ++i) {
        const unsigned char c = static_cast<unsigned char>(src[i]);
        if (c == '"' || c == '\\') {
            if (w + 3 >= dst_cap) break;
            dst[w++] = '\\';
            dst[w++] = static_cast<char>(c);
        } else if (c == '\n') {
            if (w + 3 >= dst_cap) break;
            dst[w++] = '\\';
            dst[w++] = 'n';
        } else if (c == '\r') {
            if (w + 3 >= dst_cap) break;
            dst[w++] = '\\';
            dst[w++] = 'r';
        } else if (c == '\t') {
            if (w + 3 >= dst_cap) break;
            dst[w++] = '\\';
            dst[w++] = 't';
        } else if (c >= 0x20) {
            dst[w++] = static_cast<char>(c);
        }
    }
    dst[w] = '\0';
}
} // namespace

bool TelemetryLogger::open(const char* jsonl_path) noexcept {
    close();
    if (!jsonl_path || !jsonl_path[0]) return false;
    fp_ = std::fopen(jsonl_path, "a");
    return fp_ != nullptr;
}

void TelemetryLogger::close() noexcept {
    if (fp_) {
        std::fflush(fp_);
        std::fclose(fp_);
        fp_ = nullptr;
    }
}

void TelemetryLogger::log_open_event(const char* model_path, const CpuFeatures& cpu,
                                     const moksha_config_t& cfg, uint64_t arena_cap,
                                     bool kernel_uring_active) noexcept {
    if (!fp_) return;
    char esc_arch[64];
    char esc_model[1024];
    json_escape_str(cpu.arch_name, esc_arch, sizeof(esc_arch));
    json_escape_str(model_path, esc_model, sizeof(esc_model));
    std::fprintf(
        fp_,
        "{\"schema_version\":\"1.2\",\"event\":\"moksha_open\",\"arch\":\"%s\",\"avx2\":%s,\"avx_vnni\":%s,"
        "\"arm_dotprod\":%s,\"arm_i8mm\":%s,\"phys_cores\":%u,\"ram_budget\":%llu,"
        "\"arena_cap\":%llu,\"slot_frac\":%.4f,\"n_logical\":%u,\"beta\":%.4f,"
        "\"kv_mode\":%d,\"kv_sparse_top_m\":%u,\"bp_tail_thresh\":%.4f,"
        "\"ard_mode\":%d,\"kernel_io_ring\":%s,\"loop_count\":%u,\"loop_renorm\":%u,"
        "\"loop_mid_layers\":%u,\"model\":\"%s\"}\n",
        esc_arch,
        cpu.has_avx2 ? "true" : "false",
        cpu.has_avx_vnni ? "true" : "false",
        cpu.has_arm_dotprod ? "true" : "false",
        cpu.has_arm_i8mm ? "true" : "false",
        cpu.physical_compute_cores,
        static_cast<unsigned long long>(cfg.ram_budget_bytes),
        static_cast<unsigned long long>(arena_cap),
        static_cast<double>(cfg.expert_slot_fraction),
        cfg.n_logical_experts,
        static_cast<double>(cfg.routing_beta),
        static_cast<int>(cfg.kv_mode),
        cfg.kv_sparse_top_m,
        static_cast<double>(cfg.bitplane_tail_threshold),
        static_cast<int>(cfg.ard_mode),
        kernel_uring_active ? "true" : "false",
        cfg.loop_count ? cfg.loop_count : 1u,
        cfg.loop_renorm ? 1u : 0u,
        cfg.loop_mid_layers,
        esc_model);
    std::fflush(fp_);
}

void TelemetryLogger::log_summary_event(const moksha_stats_t& s) noexcept {
    if (!fp_) return;
    const double logical_hit_rate =
        s.logical_cache_lookups ? static_cast<double>(s.logical_cache_hits) / s.logical_cache_lookups : 1.0;
    const uint64_t phys_tot = s.physical_slot_hits + s.physical_slot_misses;
    const double phys_hit_rate = phys_tot ? static_cast<double>(s.physical_slot_hits) / phys_tot : 1.0;
    const double bpt = s.decode_tokens ? static_cast<double>(s.cold_bytes_read) / s.decode_tokens : 0.0;

    std::fprintf(
        fp_,
        "{\"schema_version\":\"1.2\",\"event\":\"moksha_summary\",\"prefill_tok\":%llu,\"decode_tok\":%llu,"
        "\"prefill_ms\":%.3f,\"decode_ms\":%.3f,\"logical_agree\":%.4f,\"physical_hit\":%.4f,"
        "\"cold_bytes_per_tok\":%.1f,\"io_stall_ms\":%.3f,\"ard_omitted\":%llu,"
        "\"bp_plane0_reads\":%llu,\"bp_plane1_upgrades\":%llu,"
        "\"spec_steps\":%llu,\"spec_accepted\":%llu}\n",
        static_cast<unsigned long long>(s.prefill_tokens),
        static_cast<unsigned long long>(s.decode_tokens),
        s.prefill_ms,
        s.decode_ms,
        logical_hit_rate,
        phys_hit_rate,
        bpt,
        s.io_stall_ms,
        static_cast<unsigned long long>(s.ard_panels_omitted),
        static_cast<unsigned long long>(s.bitplane_plane0_reads),
        static_cast<unsigned long long>(s.bitplane_plane1_upgrades),
        static_cast<unsigned long long>(s.spec_verify_steps),
        static_cast<unsigned long long>(s.spec_accepted_tokens));
    std::fflush(fp_);
}

} // namespace moksha
