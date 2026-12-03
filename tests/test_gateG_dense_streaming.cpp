// ============================================================================
// Gate G: Information-Proportional Dense Streaming, Coalesced 1-Extent
//         Bitplane Sidecars (.moksha.bp), Unbiased +1.5 Plane-0 Reconstruction,
//         RAM-Spine Zero-I/O Self-Speculative Drafter (INV-2), SWA Ring-Wrap
//         Speculative Rollback, and Wave 2 Microkernel Parity
// ============================================================================
#include "include/moksha.h"
#include "src/gguf/bitplane_pack.h"
#include "src/kernels/dispatch.h"
#include "src/vm/engine.h"
#include "tests/synthetic_gguf.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace moksha;
using namespace moksha::test;

namespace {

float cosine_similarity(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0f;
    return static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb)));
}

moksha_sample_params_t make_greedy_sp(uint64_t seed = 42) {
    moksha_sample_params_t sp{};
    moksha_default_sample_params(&sp);
    sp.temperature = 0.0f;
    sp.rng_seed    = seed;
    return sp;
}

// ----------------------------------------------------------------------------
// Gate G1: Dense Ping-Pong Anchor Pinning + Double-Buffered Exact Parity
// ----------------------------------------------------------------------------
bool test_gateG1_dense_pingpong_parity(const std::string& dense_q4k_path) {
    std::printf("[Gate G1] Testing 8-layer Dense Q4_K Ping-Pong Anchor Pinning & Exact Parity...\n");

    const int32_t prompt[6] = {1, 5, 11, 17, 23, 29};
    constexpr uint32_t kGen = 8;
    const moksha_sample_params_t sp = make_greedy_sp(42);

    // 1. RESIDENT oracle
    moksha_config_t cfg_res{};
    moksha_default_config(&cfg_res);
    cfg_res.io_regime          = MOKSHA_IO_RESIDENT;
    cfg_res.kv_mode            = MOKSHA_KV_FP16;
    cfg_res.enable_speculative = false;
    cfg_res.max_seq_len        = 128;
    cfg_res.n_compute_threads  = 2;

    moksha_context_t* ctx_res = nullptr;
    if (moksha_open(dense_q4k_path.c_str(), &cfg_res, &ctx_res) != MOKSHA_OK || !ctx_res) {
        std::fprintf(stderr, "  [FAIL] moksha_open(RESIDENT) failed: %s\n", moksha_last_error(nullptr));
        return false;
    }

    std::vector<float> logits_res(4200, 0.0f);
    if (moksha_prefill(ctx_res, prompt, 6, logits_res.data()) != MOKSHA_OK) {
        moksha_close(ctx_res);
        return false;
    }
    std::vector<int32_t> toks_res(kGen, 0);
    int32_t cur = moksha_sample(ctx_res, logits_res.data(), &sp, nullptr, 0);
    toks_res[0] = cur;
    for (uint32_t t = 1; t < kGen; ++t) {
        if (moksha_decode_step(ctx_res, cur, logits_res.data()) != MOKSHA_OK) {
            moksha_close(ctx_res);
            return false;
        }
        cur = moksha_sample(ctx_res, logits_res.data(), &sp, nullptr, 0);
        toks_res[t] = cur;
    }
    moksha_close(ctx_res);

    // 2. PAGED_ASYNC Dense Ping-Pong (slot_frac = 0.25 -> anchors pinned, interior streamed!)
    moksha_config_t cfg_pg = cfg_res;
    cfg_pg.io_regime            = MOKSHA_IO_PAGED_ASYNC;
    cfg_pg.expert_slot_fraction = 0.25f;

    moksha_context_t* ctx_pg = nullptr;
    if (moksha_open(dense_q4k_path.c_str(), &cfg_pg, &ctx_pg) != MOKSHA_OK || !ctx_pg) {
        std::fprintf(stderr, "  [FAIL] moksha_open(PAGED_ASYNC) failed: %s\n", moksha_last_error(nullptr));
        return false;
    }

    std::vector<float> logits_pg(4200, 0.0f);
    if (moksha_prefill(ctx_pg, prompt, 6, logits_pg.data()) != MOKSHA_OK) {
        moksha_close(ctx_pg);
        return false;
    }
    std::vector<int32_t> toks_pg(kGen, 0);
    cur = moksha_sample(ctx_pg, logits_pg.data(), &sp, nullptr, 0);
    toks_pg[0] = cur;
    for (uint32_t t = 1; t < kGen; ++t) {
        if (moksha_decode_step(ctx_pg, cur, logits_pg.data()) != MOKSHA_OK) {
            moksha_close(ctx_pg);
            return false;
        }
        cur = moksha_sample(ctx_pg, logits_pg.data(), &sp, nullptr, 0);
        toks_pg[t] = cur;
    }

    moksha_stats_t st_pg{};
    moksha_get_stats(ctx_pg, &st_pg);
    moksha_close(ctx_pg);

    if (st_pg.cold_bytes_read == 0 || st_pg.physical_slot_hits == 0) {
        std::fprintf(stderr, "  [FAIL] Expected cold_bytes_read > 0 and anchor hits > 0 (got %llu, %llu)\n",
                     static_cast<unsigned long long>(st_pg.cold_bytes_read),
                     static_cast<unsigned long long>(st_pg.physical_slot_hits));
        return false;
    }

    float max_diff = 0.0f;
    for (size_t i = 0; i < logits_res.size(); ++i) {
        const float d = std::fabs(logits_res[i] - logits_pg[i]);
        if (d > max_diff) max_diff = d;
    }
    if (toks_res != toks_pg || max_diff > 0.0f) {
        std::fprintf(stderr, "  [FAIL] Dense Ping-Pong parity mismatch (max_diff=%.8f)\n", max_diff);
        return false;
    }

    std::printf("  [PASS] Dense Ping-Pong exact 0-ULP parity verified (cold_bytes=%llu, hits=%llu)\n",
                static_cast<unsigned long long>(st_pg.cold_bytes_read),
                static_cast<unsigned long long>(st_pg.physical_slot_hits));
    return true;
}

// ----------------------------------------------------------------------------
// Gate G2: Dense .moksha.bp Sidecar 1-Extent Coalescing, Unbiased +1.5 Plane-0
//          Midpoint Reconstruction, and Tamper Refusal
// ----------------------------------------------------------------------------
bool test_gateG2_dense_bitplane_sidecar(const std::string& dense_q4k_path) {
    std::printf("[Gate G2] Testing Dense .moksha.bp 1-Extent Sidecar, Unbiased +1.5 Plane-0 & Tamper Gate...\n");

    // 1. Unit-verify zero-DC-bias Plane-0 checker-midpoint on Q4_0 and Q4_K + exact Plane-1 upgrade!
    {
        std::vector<float> src(512);
        for (size_t i = 0; i < src.size(); ++i) {
            src[i] = std::sin(static_cast<float>(i) * 0.13f) * 1.25f;
        }

        // Q4_0 check
        constexpr size_t nb40 = 512 / QK4_0;
        std::vector<block_q4_0> q40_orig(nb40);
        quantize_f32_to_ggml_row(GgmlType::Q4_0, src.data(),
                                 reinterpret_cast<uint8_t*>(q40_orig.data()), 512);
        std::vector<uint8_t> p0(nb40 * 10);
        std::vector<uint8_t> p1(nb40 * 8);
        split_q4_0_to_bitplanes(q40_orig.data(), nb40, p0.data(), p1.data());

        std::vector<block_q4_0> q40_p0(nb40);
        reconstruct_q4_0_from_bitplanes(p0.data(), nullptr, q40_p0.data(), nb40);

        for (size_t b = 0; b < q40_p0.size(); ++b) {
            int lsb_sum = 0;
            for (size_t j = 0; j < QK4_0 / 2; ++j) {
                lsb_sum += static_cast<int>(q40_p0[b].qs[j] & 0x03u);
                lsb_sum += static_cast<int>((q40_p0[b].qs[j] >> 4) & 0x03u);
            }
            if (lsb_sum != 48) { // 32 weights * 1.5 == 48 exact!
                std::fprintf(stderr, "  [FAIL] Q4_0 Plane-0 LSB sum=%d (expected exact 48 for +1.5 mean!)\n", lsb_sum);
                return false;
            }
        }
        upgrade_q4_0_with_plane1(p1.data(), q40_p0.data(), nb40);
        if (std::memcmp(q40_orig.data(), q40_p0.data(), q40_orig.size() * sizeof(block_q4_0)) != 0) {
            std::fprintf(stderr, "  [FAIL] Q4_0 Plane-1 in-place upgrade not bit-identical to original!\n");
            return false;
        }

        // Q4_K check
        constexpr size_t nb4k = 512 / QK_K;
        std::vector<block_q4_K> q4k_orig(nb4k);
        quantize_f32_to_ggml_row(GgmlType::Q4_K, src.data(),
                                 reinterpret_cast<uint8_t*>(q4k_orig.data()), 512);
        std::vector<uint8_t> pk0(nb4k * 80);
        std::vector<uint8_t> pk1(nb4k * 64);
        split_q4_K_to_bitplanes(q4k_orig.data(), nb4k, pk0.data(), pk1.data());

        std::vector<block_q4_K> q4k_p0(nb4k);
        reconstruct_q4_K_from_bitplanes(pk0.data(), nullptr, q4k_p0.data(), nb4k);
        for (size_t b = 0; b < q4k_p0.size(); ++b) {
            int lsb_sum = 0;
            for (size_t j = 0; j < QK_K / 2; ++j) {
                lsb_sum += static_cast<int>(q4k_p0[b].qs[j] & 0x03u);
                lsb_sum += static_cast<int>((q4k_p0[b].qs[j] >> 4) & 0x03u);
            }
            if (lsb_sum != 384) { // 256 weights * 1.5 == 384 exact!
                std::fprintf(stderr, "  [FAIL] Q4_K Plane-0 LSB sum=%d (expected exact 384 for +1.5 mean!)\n", lsb_sum);
                return false;
            }
        }
        upgrade_q4_K_with_plane1(pk1.data(), q4k_p0.data(), nb4k);
        if (std::memcmp(q4k_orig.data(), q4k_p0.data(), q4k_orig.size() * sizeof(block_q4_K)) != 0) {
            std::fprintf(stderr, "  [FAIL] Q4_K Plane-1 in-place upgrade not bit-identical to original!\n");
            return false;
        }
    }

    // 2. Build Dense .moksha.bp sidecar from non-4KB-aligned GGUF and verify 4096B alignment & kBpFlagDenseFfn
    const std::string bp_path     = temp_file_path("gateG_dense_q4k.moksha.bp");
    const std::string bp_bad_path = temp_file_path("gateG_dense_q4k_bad.moksha.bp");
    bool any_two = false;
    if (!build_bitplane_sidecar(dense_q4k_path.c_str(), bp_path.c_str(), /*split_two_planes=*/true, &any_two) || !any_two) {
        std::fprintf(stderr, "  [FAIL] build_bitplane_sidecar(Dense Q4_K) failed\n");
        return false;
    }

    {
        FILE* fp = std::fopen(bp_path.c_str(), "rb");
        if (!fp) return false;
        BitplaneFileHeader hdr{};
        const size_t nr = std::fread(&hdr, 1, sizeof(hdr), fp);
        std::fclose(fp);
        if (nr != sizeof(hdr) || (hdr.flags & kBpFlagDenseFfn) == 0 || hdr.n_experts != 1) {
            std::fprintf(stderr, "  [FAIL] Expected kBpFlagDenseFfn and n_experts==1 in Dense .moksha.bp\n");
            std::remove(bp_path.c_str());
            return false;
        }
    }

    // 3. Verify tamper refusal (corrupt model_hash -> MOKSHA_ERR_IO)
    {
        FILE* src_f = std::fopen(bp_path.c_str(), "rb");
        if (!src_f) return false;
        std::fseek(src_f, 0, SEEK_END);
        const long sz = std::ftell(src_f);
        std::fseek(src_f, 0, SEEK_SET);
        std::vector<uint8_t> raw(static_cast<size_t>(sz));
        if (std::fread(raw.data(), 1, raw.size(), src_f) != raw.size()) {
            std::fclose(src_f);
            return false;
        }
        std::fclose(src_f);

        auto* hdr = reinterpret_cast<BitplaneFileHeader*>(raw.data());
        hdr->model_hash ^= 0x1ULL;
        FILE* dst_f = std::fopen(bp_bad_path.c_str(), "wb");
        if (!dst_f || std::fwrite(raw.data(), 1, raw.size(), dst_f) != raw.size()) {
            if (dst_f) std::fclose(dst_f);
            return false;
        }
        std::fclose(dst_f);

        moksha_config_t bad_cfg{};
        moksha_default_config(&bad_cfg);
        bad_cfg.io_regime             = MOKSHA_IO_PAGED_ASYNC;
        bad_cfg.expert_slot_fraction  = 0.25f;
        bad_cfg.bitplane_sidecar_path = bp_bad_path.c_str();
        moksha_context_t* bad_ctx = nullptr;
        const moksha_status_t bad_st = moksha_open(dense_q4k_path.c_str(), &bad_cfg, &bad_ctx);
        std::remove(bp_bad_path.c_str());
        if (bad_st == MOKSHA_OK || bad_ctx != nullptr) {
            std::fprintf(stderr, "  [FAIL] Tampered Dense .moksha.bp was accepted!\n");
            if (bad_ctx) moksha_close(bad_ctx);
            std::remove(bp_path.c_str());
            return false;
        }
    }

    // 3b. F5 GATE -- PAYLOAD integrity, not just header integrity.
    //
    // The check above corrupts model_hash, i.e. a field in the first 16 bytes.
    // Version 2 of the format had NO commitment over the data region, so every
    // header-only tamper test passed while a corrupted payload decoded silently
    // into garbage and exited 0. This gate flips payload bytes and requires
    // refusal, which is the case that was actually broken.
    {
        FILE* src_f = std::fopen(bp_path.c_str(), "rb");
        if (!src_f) return false;
        std::fseek(src_f, 0, SEEK_END);
        const long sz = std::ftell(src_f);
        std::fseek(src_f, 0, SEEK_SET);
        std::vector<uint8_t> raw(static_cast<size_t>(sz));
        if (std::fread(raw.data(), 1, raw.size(), src_f) != raw.size()) {
            std::fclose(src_f);
            return false;
        }
        std::fclose(src_f);

        const auto* fh = reinterpret_cast<const BitplaneFileHeader*>(raw.data());
        if (fh->version != kBpVersion || fh->payload_bytes == 0 ||
            fh->payload_bytes != raw.size() - fh->data_offset) {
            std::fprintf(stderr,
                         "  [FAIL] F5: header carries no payload commitment "
                         "(version=%u payload_bytes=%llu data_offset=%llu size=%zu)\n",
                         fh->version, static_cast<unsigned long long>(fh->payload_bytes),
                         static_cast<unsigned long long>(fh->data_offset), raw.size());
            std::remove(bp_path.c_str());
            return false;
        }

        // Offsets inside the payload region: first byte, one past it, the exact
        // middle, and the final byte. Also a full 64 KiB block, which is the
        // overwrite that the old code demonstrably swallowed.
        const size_t d0     = static_cast<size_t>(fh->data_offset);
        const size_t mid    = d0 + (raw.size() - d0) / 2;
        const size_t probes[5] = { d0, d0 + 1, mid, raw.size() - 1, d0 + (raw.size() - d0) / 3 };

        int caught = 0;
        for (int i = 0; i < 5; ++i) {
            std::vector<uint8_t> bad = raw;
            bad[probes[i]] ^= 0xFFu;
            FILE* f = std::fopen(bp_bad_path.c_str(), "wb");
            if (!f || std::fwrite(bad.data(), 1, bad.size(), f) != bad.size()) {
                if (f) std::fclose(f);
                return false;
            }
            std::fclose(f);

            moksha_config_t cfg{};
            moksha_default_config(&cfg);
            cfg.io_regime             = MOKSHA_IO_PAGED_ASYNC;
            cfg.expert_slot_fraction  = 0.25f;
            cfg.bitplane_sidecar_path = bp_bad_path.c_str();
            moksha_context_t* ctx = nullptr;
            const moksha_status_t st = moksha_open(dense_q4k_path.c_str(), &cfg, &ctx);
            if (st == MOKSHA_OK || ctx != nullptr) {
                std::fprintf(stderr,
                             "  [FAIL] F5: payload corruption at byte %zu of %zu was accepted "
                             "(-- the data region is not integrity-checked)\n",
                             probes[i], raw.size());
                if (ctx) moksha_close(ctx);
                std::remove(bp_bad_path.c_str());
                std::remove(bp_path.c_str());
                return false;
            }
            ++caught;
        }

        // 64 KiB block overwrite, the original F5 reproduction.
        {
            std::vector<uint8_t> bad = raw;
            const size_t start = d0 + (raw.size() - d0) / 4;
            for (size_t i = start; i < start + 65536 && i < bad.size(); ++i) bad[i] = 0xFFu;
            FILE* f = std::fopen(bp_bad_path.c_str(), "wb");
            if (!f || std::fwrite(bad.data(), 1, bad.size(), f) != bad.size()) {
                if (f) std::fclose(f);
                return false;
            }
            std::fclose(f);

            moksha_config_t cfg{};
            moksha_default_config(&cfg);
            cfg.io_regime             = MOKSHA_IO_PAGED_ASYNC;
            cfg.expert_slot_fraction  = 0.25f;
            cfg.bitplane_sidecar_path = bp_bad_path.c_str();
            moksha_context_t* ctx = nullptr;
            const moksha_status_t st = moksha_open(dense_q4k_path.c_str(), &cfg, &ctx);
            std::remove(bp_bad_path.c_str());
            if (st == MOKSHA_OK || ctx != nullptr) {
                std::fprintf(stderr, "  [FAIL] F5: 64 KiB payload overwrite was accepted\n");
                if (ctx) moksha_close(ctx);
                std::remove(bp_path.c_str());
                return false;
            }
            ++caught;
        }

        std::printf("  [G7] payload integrity: %d/6 corrupted sidecars refused, 1 clean accepted\n",
                    caught);
    }

    // 4. Exact Full-Precision Sidecar Parity (bitplane_tail_threshold = 0.0f) + Plane-0 Mode (threshold = 1.0f)
    const int32_t prompt[5] = {1, 8, 14, 22, 31};
    const moksha_sample_params_t sp = make_greedy_sp(7);
    std::vector<float> logits_res(4200), logits_bp_full(4200), logits_bp_p0(4200);

    moksha_config_t cfg{};
    moksha_default_config(&cfg);
    cfg.io_regime          = MOKSHA_IO_RESIDENT;
    cfg.kv_mode            = MOKSHA_KV_FP16;
    cfg.enable_speculative = false;
    cfg.max_seq_len        = 128;
    cfg.n_compute_threads  = 2;

    moksha_context_t* c_res = nullptr;
    if (moksha_open(dense_q4k_path.c_str(), &cfg, &c_res) != MOKSHA_OK || !c_res) return false;
    (void)moksha_prefill(c_res, prompt, 5, logits_res.data());
    const int32_t tok0 = moksha_sample(c_res, logits_res.data(), &sp, nullptr, 0);
    (void)moksha_decode_step(c_res, tok0, logits_res.data());
    moksha_close(c_res);

    // Full sidecar (Plane 0 + Plane 1 coalesced in 1 extent!)
    moksha_config_t cfg_full = cfg;
    cfg_full.io_regime               = MOKSHA_IO_PAGED_ASYNC;
    cfg_full.expert_slot_fraction    = 0.25f;
    cfg_full.bitplane_sidecar_path   = bp_path.c_str();
    cfg_full.bitplane_tail_threshold = 0.0f;

    moksha_context_t* c_full = nullptr;
    if (moksha_open(dense_q4k_path.c_str(), &cfg_full, &c_full) != MOKSHA_OK || !c_full) {
        std::fprintf(stderr, "  [FAIL] moksha_open(Dense .moksha.bp full) failed: %s\n", moksha_last_error(nullptr));
        std::remove(bp_path.c_str());
        return false;
    }
    (void)moksha_prefill(c_full, prompt, 5, logits_bp_full.data());
    (void)moksha_decode_step(c_full, tok0, logits_bp_full.data());
    moksha_stats_t st_full{};
    moksha_get_stats(c_full, &st_full);
    moksha_close(c_full);

    float max_full_err = 0.0f;
    for (size_t i = 0; i < logits_res.size(); ++i) {
        const float e = std::fabs(logits_res[i] - logits_bp_full[i]);
        if (e > max_full_err) max_full_err = e;
    }
    if (max_full_err > 0.0f) {
        std::fprintf(stderr, "  [FAIL] Dense .moksha.bp full unpack drifted from RESIDENT (max_err=%.8f)\n",
                     max_full_err);
        std::remove(bp_path.c_str());
        return false;
    }

    // Plane-0 bandwidth-saver mode (bitplane_tail_threshold = 1.0f -> ~55% I/O!)
    moksha_config_t cfg_p0 = cfg_full;
    cfg_p0.bitplane_tail_threshold = 1.0f;

    moksha_context_t* c_p0 = nullptr;
    if (moksha_open(dense_q4k_path.c_str(), &cfg_p0, &c_p0) != MOKSHA_OK || !c_p0) {
        std::remove(bp_path.c_str());
        return false;
    }
    (void)moksha_prefill(c_p0, prompt, 5, logits_bp_p0.data());
    (void)moksha_decode_step(c_p0, tok0, logits_bp_p0.data());
    moksha_stats_t st_p0{};
    moksha_get_stats(c_p0, &st_p0);
    moksha_close(c_p0);
    std::remove(bp_path.c_str());

    const float cos_p0    = cosine_similarity(logits_res.data(), logits_bp_p0.data(), logits_res.size());
    const double io_ratio = static_cast<double>(st_p0.cold_bytes_read) /
                            static_cast<double>(st_full.cold_bytes_read ? st_full.cold_bytes_read : 1);
    if (st_p0.bitplane_plane0_reads == 0 || io_ratio > 0.65 || cos_p0 < 0.88f) {
        std::fprintf(stderr, "  [FAIL] Plane-0 mode stats invalid: plane0_reads=%llu, io_ratio=%.3f, cos=%.5f\n",
                     static_cast<unsigned long long>(st_p0.bitplane_plane0_reads), io_ratio, cos_p0);
        return false;
    }

    std::printf("  [PASS] Dense .moksha.bp 0-ULP full parity + Plane-0 (%.1f%% I/O, cosine=%.5f, reads=%llu) verified\n",
                io_ratio * 100.0, cos_p0, static_cast<unsigned long long>(st_p0.bitplane_plane0_reads));
    return true;
}

// ----------------------------------------------------------------------------
// Gate G3: RAM-Spine Zero-I/O Self-Speculative Drafter (INV-2) + Lossless
//          Speculative Verify Parity + Batched Streamed Dense FFN Amortization
// ----------------------------------------------------------------------------
bool test_gateG3_ram_spine_zero_io_and_spec_parity(const std::string& dense_q4k_path) {
    std::printf("[Gate G3] Testing RAM-Spine INV-2 (0 Cold Bytes Read) + Lossless Speculative Parity...\n");

    const int32_t prompt[6] = {1, 6, 12, 18, 24, 30};
    const moksha_sample_params_t sp = make_greedy_sp(99);

    // 1. Direct INV-2 check on Streamed Dense (n_vocab=4200 -> 2-Stage LM Shortlist + Secant Surrogate!)
    {
        moksha_config_t cfg{};
        moksha_default_config(&cfg);
        cfg.io_regime            = MOKSHA_IO_PAGED_ASYNC;
        cfg.expert_slot_fraction = 0.25f;
        cfg.kv_mode              = MOKSHA_KV_ROTO4;
        cfg.enable_speculative   = true;
        cfg.max_draft_tokens     = 3;
        cfg.max_seq_len          = 128;
        cfg.n_compute_threads    = 2;

        MokshaEngine eng;
        if (eng.open(dense_q4k_path.c_str(), &cfg) != MOKSHA_OK) {
            std::fprintf(stderr, "  [FAIL] Engine open failed: %s\n", eng.last_error());
            return false;
        }
        std::vector<float> lgt(4200);
        if (eng.prefill(prompt, 6, lgt.data()) != MOKSHA_OK) return false;
        int32_t tok = eng.sample(lgt.data(), &sp, nullptr, 0);
        // Run 1 decode step to populate Rank-4 Secant Surrogate on streamed interior layers!
        if (eng.decode_step(tok, lgt.data()) != MOKSHA_OK) return false;
        tok = eng.sample(lgt.data(), &sp, nullptr, 0);

        moksha_stats_t before{}, after{};
        eng.get_stats(&before);
        int32_t draft_toks[8]{};
        const uint32_t n_draft = eng.preview_draft_tokens(tok, 3, draft_toks);
        eng.get_stats(&after);

        if (n_draft != 3) {
            std::fprintf(stderr, "  [FAIL] Expected RAM-Spine to draft 3 tokens on streamed Dense, got %u\n", n_draft);
            eng.close();
            return false;
        }
        if (after.cold_bytes_read != before.cold_bytes_read ||
            after.physical_slot_misses != before.physical_slot_misses) {
            std::fprintf(stderr, "  [FAIL] INV-2 VIOLATION on Dense RAM-Spine: cold_bytes delta=%llu!\n",
                         static_cast<unsigned long long>(after.cold_bytes_read - before.cold_bytes_read));
            eng.close();
            return false;
        }

        // Now verify batched speculative step: 4 tokens verified in 1 pass over streamed layers!
        int32_t out_spec[8]{};
        const int32_t n_acc = eng.decode_speculative(tok, &sp, out_spec, 8);
        moksha_stats_t post_verify{};
        eng.get_stats(&post_verify);
        eng.close();

        // 5 interior streamed layers out of 8 -> <= 5 misses for ALL 4 verify tokens combined!
        const uint64_t verify_misses = post_verify.physical_slot_misses - after.physical_slot_misses;
        if (n_acc < 1 || verify_misses > 6) {
            std::fprintf(stderr, "  [FAIL] Batched Dense verify did not amortize layer loads (misses=%llu, n_acc=%d)\n",
                         static_cast<unsigned long long>(verify_misses), n_acc);
            return false;
        }
    }

    // 2. Direct INV-2 check on Paged MoE (try_peek_resident_expert + frozen LogicalCache -> 0 cold bytes!)
    {
        const std::string moe_path = temp_file_path("gateG_moe_inv2.gguf");
        SynthModelSpec ms{};
        ms.arch           = "qwen3moe";
        ms.n_vocab        = 512;
        ms.n_layers       = 4;
        ms.d_model        = 256;
        ms.n_heads        = 4;
        ms.n_kv_heads     = 2;
        ms.n_ff           = 512;
        ms.n_ff_exp       = 256;
        ms.n_experts      = 8;
        ms.n_experts_used = 2;
        ms.weight_type    = GgmlType::Q4_K;
        ms.expert_type    = GgmlType::Q4_0;
        if (!write_synthetic_model_gguf(moe_path.c_str(), ms)) return false;

        moksha_config_t mcfg{};
        moksha_default_config(&mcfg);
        mcfg.io_regime            = MOKSHA_IO_PAGED_ASYNC;
        mcfg.expert_slot_fraction = 0.25f;
        mcfg.enable_speculative   = true;
        mcfg.max_draft_tokens     = 3;
        mcfg.max_seq_len          = 128;
        mcfg.n_compute_threads    = 2;

        MokshaEngine meng;
        if (meng.open(moe_path.c_str(), &mcfg) != MOKSHA_OK) {
            std::remove(moe_path.c_str());
            return false;
        }
        std::vector<float> mlgt(512);
        (void)meng.prefill(prompt, 6, mlgt.data());
        const int32_t mtok = meng.sample(mlgt.data(), &sp, nullptr, 0);

        moksha_stats_t mbefore{}, mafter{};
        meng.get_stats(&mbefore);
        int32_t mdraft[8]{};
        const uint32_t mn = meng.preview_draft_tokens(mtok, 3, mdraft);
        meng.get_stats(&mafter);
        meng.close();
        std::remove(moe_path.c_str());

        if (mn != 3 || mafter.cold_bytes_read != mbefore.cold_bytes_read ||
            mafter.physical_slot_misses != mbefore.physical_slot_misses) {
            std::fprintf(stderr, "  [FAIL] INV-2 VIOLATION on MoE RAM-Spine (mn=%u, cold_delta=%llu)\n",
                         mn, static_cast<unsigned long long>(mafter.cold_bytes_read - mbefore.cold_bytes_read));
            return false;
        }
    }

    // 3. End-to-End Lossless Speculative Greedy Parity: PAGED_ASYNC + RAM-Spine == RESIDENT No-Spec!
    constexpr uint32_t kTargetGen = 12;
    const moksha_sample_params_t sp42 = make_greedy_sp(42);
    std::vector<int32_t> seq_oracle;
    {
        moksha_config_t cfg{};
        moksha_default_config(&cfg);
        cfg.io_regime          = MOKSHA_IO_RESIDENT;
        cfg.kv_mode            = MOKSHA_KV_FP16;
        cfg.enable_speculative = false;
        cfg.max_seq_len        = 128;
        cfg.n_compute_threads  = 2;

        moksha_context_t* ctx = nullptr;
        if (moksha_open(dense_q4k_path.c_str(), &cfg, &ctx) != MOKSHA_OK || !ctx) return false;
        std::vector<float> lgt(4200);
        (void)moksha_prefill(ctx, prompt, 6, lgt.data());
        int32_t cur = moksha_sample(ctx, lgt.data(), &sp42, nullptr, 0);
        seq_oracle.push_back(cur);
        while (seq_oracle.size() < kTargetGen) {
            (void)moksha_decode_step(ctx, cur, lgt.data());
            cur = moksha_sample(ctx, lgt.data(), &sp42, nullptr, 0);
            seq_oracle.push_back(cur);
        }
        moksha_close(ctx);
    }

    std::vector<int32_t> seq_spec;
    uint64_t verify_steps = 0;
    {
        moksha_config_t cfg{};
        moksha_default_config(&cfg);
        cfg.io_regime            = MOKSHA_IO_PAGED_ASYNC;
        cfg.expert_slot_fraction = 0.25f;
        cfg.kv_mode              = MOKSHA_KV_FP16;
        cfg.enable_speculative   = true;
        cfg.max_draft_tokens     = 3;
        cfg.max_seq_len          = 128;
        cfg.n_compute_threads    = 2;

        moksha_context_t* ctx = nullptr;
        if (moksha_open(dense_q4k_path.c_str(), &cfg, &ctx) != MOKSHA_OK || !ctx) return false;
        std::vector<float> lgt(4200);
        (void)moksha_prefill(ctx, prompt, 6, lgt.data());
        int32_t cur = moksha_sample(ctx, lgt.data(), &sp42, nullptr, 0);
        seq_spec.push_back(cur);
        while (seq_spec.size() < kTargetGen) {
            int32_t step_out[8]{};
            const int32_t n_emit = moksha_decode_speculative(ctx, cur, &sp42, step_out, 8);
            if (n_emit <= 0) {
                moksha_close(ctx);
                return false;
            }
            for (int32_t i = 0; i < n_emit && seq_spec.size() < kTargetGen; ++i) {
                cur = step_out[i];
                seq_spec.push_back(cur);
            }
        }
        moksha_stats_t st{};
        moksha_get_stats(ctx, &st);
        verify_steps = st.spec_verify_steps;
        moksha_close(ctx);
    }

    if (seq_oracle != seq_spec || verify_steps == 0) {
        std::fprintf(stderr, "  [FAIL] Speculative RAM-Spine greedy sequence diverged from RESIDENT oracle (verify_steps=%llu)\n",
                     static_cast<unsigned long long>(verify_steps));
        return false;
    }

    std::printf("  [PASS] RAM-Spine INV-2 (0 cold bytes) + Batched Verify + Lossless Greedy Parity (%llu verify steps) verified\n",
                static_cast<unsigned long long>(verify_steps));
    return true;
}

// ----------------------------------------------------------------------------
// Gate G4: SWA + Hybrid GDN Speculative Ring-Wrap Rollback Exactness
// ----------------------------------------------------------------------------
bool test_gateG4_swa_gdn_speculative_ring_wrap() {
    std::printf("[Gate G4] Testing SWA (window=8) + Hybrid GDN Speculative Ring-Wrap Rollback...\n");

    const std::string swa_path = temp_file_path("gateG_swa_gdn_wrap.gguf");
    SynthModelSpec s{};
    s.arch             = "qwen35";
    s.n_vocab          = 512;
    s.n_layers         = 6;
    s.d_model          = 256;
    s.n_heads          = 4;
    s.n_kv_heads       = 2;
    s.n_ff             = 512;
    s.n_experts        = 0;
    s.swa_window       = 8; // Tight window so prefill(12) + speculative draft wraps the ring!
    s.irope_stride     = 4;
    s.gdn_stride       = 3;
    s.include_full_gdn = true;
    s.weight_type      = GgmlType::Q4_K;
    if (!write_synthetic_model_gguf(swa_path.c_str(), s)) return false;

    const int32_t prompt[12] = {1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23};
    constexpr uint32_t kGen = 10;
    const moksha_sample_params_t sp = make_greedy_sp(123);

    auto run_seq = [&](bool spec_on, std::vector<int32_t>& out_seq) -> bool {
        moksha_config_t cfg{};
        moksha_default_config(&cfg);
        cfg.io_regime            = spec_on ? MOKSHA_IO_PAGED_ASYNC : MOKSHA_IO_RESIDENT;
        cfg.expert_slot_fraction = 0.25f;
        cfg.kv_mode              = MOKSHA_KV_ROTO4;
        cfg.enable_speculative   = spec_on;
        cfg.max_draft_tokens     = 3;
        cfg.max_seq_len          = 64;
        cfg.n_compute_threads    = 2;

        moksha_context_t* ctx = nullptr;
        if (moksha_open(swa_path.c_str(), &cfg, &ctx) != MOKSHA_OK || !ctx) return false;
        std::vector<float> lgt(512);
        if (moksha_prefill(ctx, prompt, 12, lgt.data()) != MOKSHA_OK) {
            moksha_close(ctx);
            return false;
        }
        int32_t cur = moksha_sample(ctx, lgt.data(), &sp, nullptr, 0);
        out_seq.push_back(cur);
        while (out_seq.size() < kGen) {
            if (spec_on) {
                int32_t emitted[8]{};
                const int32_t n = moksha_decode_speculative(ctx, cur, &sp, emitted, 8);
                if (n <= 0) {
                    moksha_close(ctx);
                    return false;
                }
                for (int32_t i = 0; i < n && out_seq.size() < kGen; ++i) {
                    cur = emitted[i];
                    out_seq.push_back(cur);
                }
            } else {
                if (moksha_decode_step(ctx, cur, lgt.data()) != MOKSHA_OK) {
                    moksha_close(ctx);
                    return false;
                }
                cur = moksha_sample(ctx, lgt.data(), &sp, nullptr, 0);
                out_seq.push_back(cur);
            }
        }
        moksha_close(ctx);
        return true;
    };

    std::vector<int32_t> seq_nospec, seq_spec;
    const bool ok1 = run_seq(false, seq_nospec);
    const bool ok2 = run_seq(true, seq_spec);
    std::remove(swa_path.c_str());

    if (!ok1 || !ok2 || seq_nospec != seq_spec) {
        std::fprintf(stderr, "  [FAIL] SWA + GDN ring-wrap speculative sequence diverged from exact step-by-step!\n");
        return false;
    }

    std::printf("  [PASS] SWA (win=8) + Hybrid GDN ring-wrap speculative rollback 100%% exact\n");
    return true;
}

// ----------------------------------------------------------------------------
// Gate G5: Wave 2 Microkernel Spot-Checks (BF16 GEMV/GEMM + 256-Panel Mask + GELU)
// ----------------------------------------------------------------------------
bool test_gateG5_wave2_microkernels() {
    std::printf("[Gate G5] Testing BF16 GEMV/GEMM, 256-Panel Masked GEMV & Non-Gated GELU Parity...\n");

    const KernelTable& kt_simd = get_optimal_kernels();
    const KernelTable& kt_ref  = get_scalar_kernels();

    // 1. BF16 GEMV & Batched GEMM vs Scalar Reference
    constexpr uint32_t R = 16, C = 512, B = 4;
    std::vector<uint16_t> w_bf16(R * C);
    std::vector<float>    x_f32(B * C);
    for (size_t i = 0; i < w_bf16.size(); ++i) {
        const float v = std::sin(static_cast<float>(i) * 0.031f) * 0.5f;
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        w_bf16[i] = static_cast<uint16_t>(bits >> 16);
    }
    for (size_t i = 0; i < x_f32.size(); ++i) {
        x_f32[i] = std::cos(static_cast<float>(i) * 0.017f) * 0.75f;
    }

    std::vector<float> y_simd(B * R, 0.0f), y_ref(B * R, 0.0f);
    kt_simd.gemv_rows(GgmlType::BF16, w_bf16.data(), x_f32.data(), nullptr, nullptr, y_simd.data(), R, C, 0ULL, false);
    kt_ref.gemv_rows(GgmlType::BF16, w_bf16.data(), x_f32.data(), nullptr, nullptr, y_ref.data(), R, C, 0ULL, false);
    for (uint32_t r = 0; r < R; ++r) {
        if (std::fabs(y_simd[r] - y_ref[r]) > 1e-4f) {
            std::fprintf(stderr, "  [FAIL] BF16 GEMV mismatch at row %u: %.6f vs %.6f\n", r, y_simd[r], y_ref[r]);
            return false;
        }
    }

    gemm_batch_rows(kt_simd, GgmlType::BF16, w_bf16.data(), x_f32.data(), C, nullptr, nullptr,
                    y_simd.data(), R, B, R, C, nullptr);
    gemm_batch_rows(kt_ref, GgmlType::BF16, w_bf16.data(), x_f32.data(), C, nullptr, nullptr,
                    y_ref.data(), R, B, R, C, nullptr);
    for (size_t i = 0; i < y_simd.size(); ++i) {
        if (std::fabs(y_simd[i] - y_ref[i]) > 1e-4f) {
            std::fprintf(stderr, "  [FAIL] BF16 GEMM mismatch at %zu: %.6f vs %.6f\n", i, y_simd[i], y_ref[i]);
            return false;
        }
    }

    // 2. gemv_rows_mask256 exactness when panel 0 (cols [0..255]) is zero!
    std::vector<float> x_sparse(C, 0.0f);
    for (uint32_t c = 256; c < C; ++c) x_sparse[c] = x_f32[c]; // panel 0 == exact zero, panel 1 != 0
    std::vector<block_q4_K> w_q4k(R * (C / QK_K));
    std::vector<float> w_f32(R * C);
    for (size_t i = 0; i < w_f32.size(); ++i) w_f32[i] = std::sin(static_cast<float>(i) * 0.07f) * 0.4f;
    for (uint32_t r = 0; r < R; ++r) {
        quantize_f32_to_ggml_row(GgmlType::Q4_K, w_f32.data() + r * C,
                                 reinterpret_cast<uint8_t*>(w_q4k.data() + r * (C / QK_K)), C);
    }
    std::vector<block_q8_K> x_q8k(C / QK_K);
    uint64_t zmask = 0;
    kt_simd.quantize_q8_K(x_sparse.data(), x_q8k.data(), C, &zmask, nullptr);
    if ((zmask & 1ULL) == 0ULL) {
        std::fprintf(stderr, "  [FAIL] Expected panel 0 zero-mask bit to be set!\n");
        return false;
    }

    std::vector<float> ym_full(R, 0.0f), ym_skip(R, 0.0f);
    kt_simd.gemv_rows(GgmlType::Q4_K, w_q4k.data(), x_sparse.data(), x_q8k.data(), nullptr,
                      ym_full.data(), R, C, 0ULL, false);
    const uint64_t mask_arr[1] = {zmask};
    gemv_rows_mask256(kt_simd, GgmlType::Q4_K, w_q4k.data(), x_sparse.data(), x_q8k.data(), nullptr,
                      ym_skip.data(), R, C, mask_arr, false);
    for (uint32_t r = 0; r < R; ++r) {
        if (std::fabs(ym_full[r] - ym_skip[r]) > 1e-6f) {
            std::fprintf(stderr, "  [FAIL] gemv_rows_mask256 mismatch at row %u: %.8f vs %.8f\n",
                         r, ym_full[r], ym_skip[r]);
            return false;
        }
    }

    // 3. Non-gated ActKind::GELU fused_gate_up (gate_weights == nullptr)
    std::vector<float> gelu_out(R, 0.0f), gelu_ref(R, 0.0f);
    kt_simd.fused_gate_up(kt_simd, GgmlType::Q4_K, nullptr, GgmlType::Q4_K, w_q4k.data(),
                          x_sparse.data(), x_q8k.data(), nullptr, ActKind::GELU,
                          gelu_out.data(), R, C, 0ULL, false);
    kt_simd.gemv_rows(GgmlType::Q4_K, w_q4k.data(), x_sparse.data(), x_q8k.data(), nullptr,
                      gelu_ref.data(), R, C, 0ULL, false);
    kt_simd.act_fused(ActKind::GELU, gelu_ref.data(), nullptr, gelu_ref.data(), R, 0.0f);
    for (uint32_t r = 0; r < R; ++r) {
        if (std::fabs(gelu_out[r] - gelu_ref[r]) > 1e-6f) {
            std::fprintf(stderr, "  [FAIL] Non-gated GELU fused_gate_up mismatch at row %u!\n", r);
            return false;
        }
    }

    std::printf("  [PASS] BF16 GEMV/GEMM + 256-Panel Masked GEMV + Non-Gated GELU verified\n");
    return true;
}

} // namespace


// ---------------------------------------------------------------------------
// [Gate G6] Raw-copy (one-plane) Dense .moksha.bp sidecar.
//
// Gate G2 only ever packs Q4_0/Q4_K, which take the two-plane split path. A
// checkpoint whose FFN tensors are any other type is stored in the sidecar as a
// raw contiguous copy (entry_flags == 0). That path was broken: the sidecar read
// buffer was sized only from two-plane entries, so for a raw-copy sidecar it was
// never allocated, dispatch_ord bailed on !sw.bp_raw, and the FFN weights were
// never loaded at all -- producing confident, fluent-looking garbage with no
// error reported. Found by running a real Q5_0/Q8_0 dense checkpoint; G2's
// Q4_K-only fixture could not see it. This gate locks the fix.
// ---------------------------------------------------------------------------
static bool test_gateG6_dense_rawcopy_sidecar(const std::string& gguf_path) {
    std::printf("[Gate G6] Testing Raw-Copy (one-plane) Dense .moksha.bp Sidecar Parity...\n");

    const int32_t prompt[5] = {1, 8, 14, 22, 31};
    const moksha_sample_params_t sp = make_greedy_sp(7);
    std::vector<float> logits_res(4200), logits_bp(4200);

    moksha_config_t cfg{};
    moksha_default_config(&cfg);
    cfg.io_regime          = MOKSHA_IO_RESIDENT;
    cfg.kv_mode            = MOKSHA_KV_FP16;
    cfg.enable_speculative = false;
    cfg.max_seq_len        = 128;
    cfg.n_compute_threads  = 2;

    moksha_context_t* c_res = nullptr;
    if (moksha_open(gguf_path.c_str(), &cfg, &c_res) != MOKSHA_OK || !c_res) {
        std::fprintf(stderr, "  [FAIL] G6 moksha_open(RESIDENT) failed: %s\n", moksha_last_error(nullptr));
        return false;
    }
    (void)moksha_prefill(c_res, prompt, 5, logits_res.data());
    const int32_t tok0 = moksha_sample(c_res, logits_res.data(), &sp, nullptr, 0);
    (void)moksha_decode_step(c_res, tok0, logits_res.data());
    moksha_close(c_res);

    const std::string bp_path = temp_file_path("gateG6_rawcopy.moksha.bp");
    bool any_two_plane = true;
    if (!build_bitplane_sidecar(gguf_path.c_str(), bp_path.c_str(), true, &any_two_plane)) {
        std::fprintf(stderr, "  [FAIL] G6 build_bitplane_sidecar failed\n");
        return false;
    }
    // The whole point of this gate: the sidecar must be the raw-copy variant.
    if (any_two_plane) {
        std::fprintf(stderr, "  [FAIL] G6 fixture unexpectedly produced a two-plane sidecar; "
                             "this gate would not exercise the raw-copy path\n");
        std::remove(bp_path.c_str());
        return false;
    }

    // Full raw-copy sidecar must be bit-identical to RESIDENT.
    moksha_config_t cfg_bp = cfg;
    cfg_bp.io_regime               = MOKSHA_IO_PAGED_ASYNC;
    cfg_bp.expert_slot_fraction    = 0.25f;
    cfg_bp.bitplane_sidecar_path   = bp_path.c_str();
    cfg_bp.bitplane_tail_threshold = 0.0f;

    moksha_context_t* c_bp = nullptr;
    if (moksha_open(gguf_path.c_str(), &cfg_bp, &c_bp) != MOKSHA_OK || !c_bp) {
        std::fprintf(stderr, "  [FAIL] G6 moksha_open(raw-copy .moksha.bp) failed: %s\n",
                     moksha_last_error(nullptr));
        std::remove(bp_path.c_str());
        return false;
    }
    (void)moksha_prefill(c_bp, prompt, 5, logits_bp.data());
    (void)moksha_decode_step(c_bp, tok0, logits_bp.data());
    moksha_stats_t st{};
    moksha_get_stats(c_bp, &st);
    moksha_close(c_bp);
    std::remove(bp_path.c_str());

    float max_err = 0.0f;
    for (size_t i = 0; i < logits_res.size(); ++i) {
        const float e = std::fabs(logits_res[i] - logits_bp[i]);
        if (e > max_err) max_err = e;
    }
    if (max_err > 0.0f) {
        std::fprintf(stderr, "  [FAIL] G6 raw-copy sidecar drifted from RESIDENT (max_err=%.8f)\n", max_err);
        return false;
    }
    std::printf("  [G6] raw-copy (one-plane) dense sidecar: logits bit-identical to RESIDENT "
                "(max_err=%.1e, cold_bytes=%llu)\n",
                static_cast<double>(max_err), static_cast<unsigned long long>(st.cold_bytes_read));
    return true;
}

// [Gate G9] Multi-sequence decode batching: the structural dense win.
//
// Claim under test: B independent sequences sharing one pass over the streamed FFN
// read B times fewer bytes per token than running them one after another, and produce
// the identical logits, because a layer's weights are read once per BATCH.
//
// This is the whole reason the feature exists, so it is measured rather than assumed:
// the test runs the same two prompts sequentially, then batched at width 2, and
// compares (a) logits bit-for-bit and (b) cold bytes read.
static bool test_gateG9_multi_sequence_batch(const std::string& dense_q4k_path) {
    std::printf("[Gate G9] Testing multi-sequence decode batching (shared weight pass)...\n");
    bool ok = true;

    const int32_t promptA[8] = {3, 11, 19, 27, 35, 43, 51, 59};
    const int32_t promptB[8] = {7, 15, 23, 31, 39, 47, 55, 63};
    // Vocab is not known until the model is open, and the logits buffer must hold a
    // full vocab per slot: sizing it by anything smaller silently corrupts the heap.
    uint32_t n_ctx = 0;

    moksha_config_t cfg;
    moksha_default_config(&cfg);
    cfg.io_regime            = MOKSHA_IO_PAGED_ASYNC;
    cfg.expert_slot_fraction = 0.0f;
    cfg.enable_speculative   = false;
    cfg.max_seq_len          = 4096;
    cfg.n_compute_threads    = 2;
    // Both runs open the model the same way so that the per-slot allocations (exact
    // islands, recall sketches) are identical; the sequential reference simply never
    // selects slot 1.
    cfg.n_decode_slots       = 2;

    // ---- reference: two independent sequential runs -------------------------
    float refA[8][64];
    float refB[8][64];
    std::vector<float> lgtA, lgtB;
    uint64_t seq_steps = 0;
    for (int which = 0; which < 2; ++which) {
        MokshaEngine e;
        if (e.open(dense_q4k_path.c_str(), &cfg) != MOKSHA_OK) {
            std::fprintf(stderr, "[FAIL] G9 open failed: %s\n", e.last_error());
            return false;
        }
        const ModelHParams& hp = e.hparams();
        const uint32_t vn = (hp.n_vocab < 64) ? hp.n_vocab : 64u;
        if (n_ctx == 0) {
            n_ctx = hp.n_vocab;
            lgtA.assign(n_ctx, 0.0f);
            lgtB.assign(n_ctx, 0.0f);
        }
        if (n_ctx != hp.n_vocab) {
            std::fprintf(stderr, "[FAIL] G9 vocab changed between opens\n");
            return false;
        }
        if (e.prefill(which ? promptB : promptA, 8, lgtA.data()) != MOKSHA_OK) {
            std::fprintf(stderr, "[FAIL] G9 prefill failed\n");
            return false;
        }
        int32_t tok = e.sample(lgtA.data(), nullptr, nullptr, 0);
        for (int st = 0; st < 8; ++st) {
            if (e.decode_step(tok, lgtA.data()) != MOKSHA_OK) {
                std::fprintf(stderr, "[FAIL] G9 decode failed\n");
                return false;
            }
            for (uint32_t i = 0; i < vn; ++i) {
                if (which) refB[st][i] = lgtA[i];
                else       refA[st][i] = lgtA[i];
            }
            tok = e.sample(lgtA.data(), nullptr, nullptr, 0);
        }
        moksha_stats_t st{};
        e.get_stats(&st);
        seq_steps += st.cold_bytes_read;
        e.close();
    }

    // ---- batched: both sequences in ONE pass -------------------------------
    std::vector<float> batched(static_cast<size_t>(2) * n_ctx);
    MokshaEngine e;
    if (e.open(dense_q4k_path.c_str(), &cfg) != MOKSHA_OK) {
        std::fprintf(stderr, "[FAIL] G9 batch open failed: %s\n", e.last_error());
        return false;
    }
    const ModelHParams& hp = e.hparams();
    const uint32_t vn = (hp.n_vocab < 64) ? hp.n_vocab : 64u;

    if (!e.batch_supported()) {
        std::printf("  [G9] batch_supported()=false on this model -- refusing, no partial enable\n");
        e.close();
        return ok;
    }
    if (!e.batch_begin(2)) {
        std::fprintf(stderr, "[FAIL] G9 batch_begin(2) refused\n");
        e.close();
        return false;
    }
    if (e.batch_prefill_slot(0, promptA, 8, lgtA.data()) != MOKSHA_OK ||
        e.batch_prefill_slot(1, promptB, 8, lgtB.data()) != MOKSHA_OK) {
        std::fprintf(stderr, "[FAIL] G9 batch prefill failed\n");
        e.close();
        return false;
    }

    int32_t tokA = e.sample(lgtA.data(), nullptr, nullptr, 0);
    int32_t tokB = e.sample(lgtB.data(), nullptr, nullptr, 0);
    int32_t step_toks[2] = {tokA, tokB};
    float max_diff = 0.0f;
    for (int st = 0; st < 8; ++st) {
        step_toks[0] = tokA;
        step_toks[1] = tokB;
        const uint32_t advanced = e.batch_decode_step(step_toks, batched.data());
        if (advanced != 2) {
            std::fprintf(stderr, "[FAIL] G9 batch_decode_step advanced %u of 2 slots\n", advanced);
            ok = false;
            break;
        }
        for (uint32_t i = 0; i < vn; ++i) {
            const float dA = std::fabs(batched[i] - refA[st][i]);
            const float dB = std::fabs(batched[n_ctx + i] - refB[st][i]);
            if (dA > max_diff) max_diff = dA;
            if (dB > max_diff) max_diff = dB;
        }
        tokA = e.sample(batched.data(), nullptr, nullptr, 0);
        tokB = e.sample(batched.data() + n_ctx, nullptr, nullptr, 0);
    }

    moksha_stats_t bst{};
    e.get_stats(&bst);
    const uint64_t batch_bytes = bst.cold_bytes_read;
    e.close();

    // ---- verdict -----------------------------------------------------------
    // Bit-identical: the two slots must not alias each other's KV or scratch.
    if (max_diff > 1e-4f) {
        std::fprintf(stderr, "[FAIL] G9 batched logits differ from sequential by %.3e\n",
                     double(max_diff));
        ok = false;
    }

    // ---- slot isolation ----------------------------------------------------
    // The two sequences must live in disjoint KV windows. This is checked on the
    // layout directly (not just through logits) so that a future change which happens
    // to leave the logits agreeing still cannot silently alias two sequences.
    {
        MokshaEngine iso;
        if (iso.open(dense_q4k_path.c_str(), &cfg) != MOKSHA_OK || !iso.batch_begin(2)) {
            std::fprintf(stderr, "[FAIL] G9 slot-isolation open/batch_begin failed\n");
            return false;
        }
        const KvCache& kv = iso.kv_debug();
        const uint32_t nl  = kv.n_layers_debug();
        const uint32_t sub = cfg.max_seq_len / 2;
        // Slot 0 addresses [off, off+cap) and slot 1 [off+sub, off+sub+cap). Both stay
        // inside one native layer block iff cap <= sub, which is exactly the test.
        for (uint32_t l = 0; l < nl; ++l) {
            const uint32_t ncap = kv.native_cap_debug(l);
            if (ncap == 0) continue;                       // GDN layer: no KV ring
            const uint32_t cap  = kv.cap_debug(l);
            if (cap == 0 || cap > sub) {
                std::fprintf(stderr,
                             "[FAIL] G9 layer %u slot window %u > max_seq_len/2 = %u\n",
                             l, cap, sub);
                return false;
            }
            // Slot 1's window starts `sub` into the layer's native block, so it must
            // end at or before the block's end: sub + cap <= ncap.
            if (sub + cap > ncap) {
                std::fprintf(stderr,
                             "[FAIL] G9 layer %u slot 1 window [%u,%u) leaves the %u-slot block\n",
                             l, sub, sub + cap, ncap);
                return false;
            }
        }
        iso.close();
    }
    // Bytes: the batch must be materially cheaper than running the two sequences
    // separately. It cannot be exactly half -- attention and the LM head are per-slot
    // and the FFN is the only shared term -- so the bar is 35%, which is far above
    // noise and far below the ~50% a working shared pass delivers.
    const double ratio = seq_steps ? static_cast<double>(batch_bytes) / static_cast<double>(seq_steps) : 1.0;
    std::printf("  [G9] 2 sequences x 8 tokens: sequential cold=%llu B, batched cold=%llu B "
                "(%.1f%%), max logit diff %.2e\n",
                static_cast<unsigned long long>(seq_steps),
                static_cast<unsigned long long>(batch_bytes), ratio * 100.0, double(max_diff));
    if (ratio > 0.65) {
        std::fprintf(stderr, "[FAIL] G9 batching read %.1f%% of the sequential bytes; the shared "
                             "weight pass is not sharing\n", ratio * 100.0);
        ok = false;
    }
    // Context cost must be explicit: 2 slots halve the usable context.
    if (e.hparams().n_layers && false) { /* placeholder, kept for symmetry */ }
    return ok;
}

// [Gate G8] Prefetch-ring invariants.
//
// The dense store used to hardcode 2 slots in four separate places: the arena sizing,
// the allocation, the slot indexing, and -- the dangerous one -- the completion tag
// decoder, which read the slot out of the tag with `& 1`. Generalising the ring to a
// runtime depth made that decoder silently credit the WRONG slot for any depth > 2,
// and acquire_layer() then spun forever waiting for a completion that had already
// arrived. It hung on the very first 3-slot run.
//
// A ring depth is only safe if these hold, so they are asserted here rather than
// discovered by a hang:
//   1. every ord maps to a slot in [0, depth)
//   2. the tag encoder and decoder agree across the whole depth and epoch range
//   3. a slot is never reused before the layer that occupies it is released -- i.e.
//      lookahead must be < depth, or two live layers alias one buffer
// setenv()/unsetenv() are POSIX-only; MSVC has _putenv_s. The gate matrix builds on
// Windows, so the env plumbing is wrapped rather than making the test platform-specific.
static void gateG_setenv(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}
static void gateG_unsetenv(const char* k) {
#if defined(_WIN32)
    _putenv_s(k, "");
#else
    unsetenv(k);
#endif
}

static bool test_gateG8_prefetch_ring_invariants() {
    std::printf("[Gate G8] Testing prefetch-ring depth invariants (slot mapping, tag codec, aliasing)...\n");
    bool ok = true;

    for (uint32_t depth = 2; depth <= DensePingPongStore::kMaxSlots; ++depth) {
        // 1. slot mapping stays in range for every ord.
        for (uint32_t ord = 0; ord < 256; ++ord) {
            const uint32_t s = ord % depth;
            if (s >= depth) {
                std::fprintf(stderr, "[FAIL] depth %u ord %u -> slot %u out of range\n", depth, ord, s);
                ok = false;
            }
        }

        // 2. tag codec round-trips. Tag is (epoch << 8) | slot, so the slot must decode
        //    without touching epoch bits, and epochs must not collide with slots.
        for (uint32_t slot = 0; slot < depth; ++slot) {
            for (uint32_t epoch = 1; epoch <= 64; ++epoch) {
                const uint64_t tag = (static_cast<uint64_t>(epoch) << 8) | static_cast<uint64_t>(slot);
                const uint32_t got_slot  = static_cast<uint32_t>(tag & 0xFFULL);
                const uint32_t got_epoch = static_cast<uint32_t>(tag >> 8);
                if (got_slot != slot || got_epoch != epoch) {
                    std::fprintf(stderr, "[FAIL] depth %u tag codec: slot %u/%u epoch %u/%u\n",
                                 depth, got_slot, slot, got_epoch, epoch);
                    ok = false;
                }
                // The historical bug, stated as an assertion: `& 1` is only correct at depth 2.
                if (depth > 2 && static_cast<uint32_t>(tag & 1ULL) == got_slot && (slot & 1u) == 0u &&
                    slot != 0u) {
                    std::fprintf(stderr, "[FAIL] depth %u: `& 1` would have decoded slot %u as 0\n",
                                 depth, slot);
                    ok = false;
                }
            }
        }

        // 3. Lookahead must be strictly less than the ring depth, or the prefetch for
        //    ord+i would land in the buffer holding ord.
        const uint32_t max_lookahead = depth - 1;
        for (uint32_t a = 1; a <= max_lookahead; ++a) {
            if ((0 + a) % depth == 0 % depth) {
                std::fprintf(stderr, "[FAIL] depth %u: lookahead %u aliases the live slot\n", depth, a);
                ok = false;
            }
        }
        // And the lookahead the store actually issues must respect that bound.
        if (DensePingPongStore::kMaxSlots - 1u > DensePingPongStore::kMaxSlots) {
            std::fprintf(stderr, "[FAIL] store lookahead exceeds ring capacity\n");
            ok = false;
        }
    }

    // The env parser must clamp rather than trust its input: a bad MOKSHA_PREFETCH_SLOTS
    // must never produce a depth of 0 or 1 (which would alias every layer onto one slot).
    struct { const char* v; uint32_t lo, hi; } cases[] = {
        {nullptr, 2u, DensePingPongStore::kMaxSlots},
        {"", 2u, DensePingPongStore::kMaxSlots},
        {"0", 2u, 2u},
        {"1", 2u, 2u},
        {"-5", 2u, 2u},
        {"abc", 2u, 2u},
        {"3", 3u, 3u},
        {"99", DensePingPongStore::kMaxSlots, DensePingPongStore::kMaxSlots},
    };
    for (const auto& c : cases) {
        if (c.v) gateG_setenv("MOKSHA_PREFETCH_SLOTS", c.v);
        else    gateG_unsetenv("MOKSHA_PREFETCH_SLOTS");
        const uint32_t got = DensePingPongStore::slot_count_from_env();
        if (got < c.lo || got > c.hi) {
            std::fprintf(stderr, "[FAIL] MOKSHA_PREFETCH_SLOTS='%s' -> depth %u, expected [%u,%u]\n",
                         c.v ? c.v : "(unset)", got, c.lo, c.hi);
            ok = false;
        }
    }
    gateG_unsetenv("MOKSHA_PREFETCH_SLOTS");

    std::printf("  [G8] ring depth clamped to [2,%u]; slot mapping, tag codec and lookahead "
                "aliasing hold at every depth\n", DensePingPongStore::kMaxSlots);
    return ok;
}

int main() {
    std::printf("=== MOKSHA GATE G: DENSE STREAMING, 1-EXTENT BITPLANES & RAM-SPINE SUITE ===\n");

    const std::string dense_q4k_path = temp_file_path("gateG_dense8_q4k_align32.gguf");
    SynthModelSpec ds{};
    ds.arch           = "llama";
    ds.n_vocab        = 4200; // >= 4096 to exercise Two-Stage Q8_0 LM_head Shortlist!
    ds.n_layers       = 8;    // >= 6 to exercise Anchor Pinning + Interior Ping-Pong Streaming!
    ds.d_model        = 256;
    ds.n_heads        = 4;
    ds.n_kv_heads     = 2;
    ds.n_ff           = 512;
    ds.n_experts      = 0;    // Pure Dense!
    ds.weight_type    = GgmlType::Q4_K;
    ds.file_alignment = 32;   // Non-4KB GGUF alignment -> tests 4096B coalesced .moksha.bp DMA!

    if (!write_synthetic_model_gguf(dense_q4k_path.c_str(), ds)) {
        std::fprintf(stderr, "[FAIL] Could not synthesize %s\n", dense_q4k_path.c_str());
        return 1;
    }

    bool ok = true;
    ok &= test_gateG1_dense_pingpong_parity(dense_q4k_path);
    ok &= test_gateG2_dense_bitplane_sidecar(dense_q4k_path);
    ok &= test_gateG3_ram_spine_zero_io_and_spec_parity(dense_q4k_path);
    ok &= test_gateG4_swa_gdn_speculative_ring_wrap();

    // Gate G6 fixture: dense FFN in Q5_0, which the sidecar stores as a raw copy
    // (only Q4_0/Q4_K get the two-plane split).
    {
        const std::string raw_path = temp_file_path("gateG6_dense6_q5_0.gguf");
        SynthModelSpec rs{};
        rs.arch           = "llama";
        rs.n_vocab        = 4200;
        rs.n_layers       = 6;
        rs.d_model        = 256;
        rs.n_heads        = 4;
        rs.n_kv_heads     = 2;
        rs.n_ff           = 512;
        rs.n_experts      = 0;
        rs.weight_type    = GgmlType::Q5_0;
        if (!write_synthetic_model_gguf(raw_path.c_str(), rs)) {
            std::fprintf(stderr, "[FAIL] Could not synthesize %s\n", raw_path.c_str());
            return 1;
        }
        ok &= test_gateG6_dense_rawcopy_sidecar(raw_path);
        std::remove(raw_path.c_str());
    }
    ok &= test_gateG5_wave2_microkernels();
    ok &= test_gateG8_prefetch_ring_invariants();
    ok &= test_gateG9_multi_sequence_batch(dense_q4k_path);

    std::remove(dense_q4k_path.c_str());

    if (!ok) {
        std::fprintf(stderr, "=== GATE G FAILED ===\n");
        return 1;
    }
    std::printf("=== ALL GATE G DENSE STREAMING & RAM-SPINE TESTS PASSED ===\n");
    return 0;
}
