#include "src/vm/engine.h"
#include "src/pal/pal.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <new>

namespace moksha {

namespace {

float vec_l2_norm(const float* x, uint32_t n) noexcept {
    float sq = 0.0f;
    for (uint32_t i = 0; i < n; ++i) sq += x[i] * x[i];
    return std::sqrt(sq);
}

} // namespace

moksha_status_t MokshaEngine::open(const char* gguf_path, const moksha_config_t* user_cfg) noexcept {
    close();
    if (!gguf_path) {
        std::snprintf(last_err_, sizeof(last_err_), "Null gguf_path");
        return MOKSHA_ERR_INVALID_ARG;
    }

    if (user_cfg) {
        cfg_ = *user_cfg;
    } else {
        moksha_default_config(&cfg_);
    }

    cpu_     = detect_cpu_features();
    kernels_ = get_optimal_kernels();

    // Use zero-copy mmap when RESIDENT or AUTO; for PAGED_ASYNC we can still map resident
    // headers/non-expert tensors while streaming cold experts via direct/preadv P-slots!
    const bool use_mmap   = true;
    const bool try_direct = (cfg_.io_regime != MOKSHA_IO_RESIDENT);

    if (!gguf_.open(gguf_path, use_mmap, try_direct)) {
        std::snprintf(last_err_, sizeof(last_err_), "Invalid or unreadable GGUF: %s", gguf_path);
        return MOKSHA_ERR_BAD_GGUF;
    }
    if (!parse_model_hparams(gguf_, &hp_)) {
        std::snprintf(last_err_, sizeof(last_err_), "Unsupported GGUF architecture");
        return MOKSHA_ERR_UNSUPPORTED_ARCH;
    }

    const uint32_t max_seq  = cfg_.max_seq_len ? cfg_.max_seq_len : 4096u;
    const size_t   kv_vbyte = kv_vec_bytes(cfg_.kv_mode, hp_.head_dim);
    const uint32_t ring_cap = (hp_.swa_window > 0 && hp_.swa_window < max_seq) ? hp_.swa_window : max_seq;
    const size_t   kv_est   = static_cast<size_t>(hp_.n_layers) * ring_cap * hp_.n_kv_heads * kv_vbyte * 2;
    const size_t   gdn_est  = (hp_.gdn_layer_stride > 0)
                                  ? (static_cast<size_t>(1 + KvCache::kMaxSpecSnapshots) * hp_.n_layers *
                                     hp_.n_kv_heads * hp_.head_dim * hp_.head_dim * sizeof(float))
                                  : 0;
    const size_t   moe_est  = hp_.is_moe() ? static_cast<size_t>(gguf_.file().file_size + (32ULL << 20)) : 0;
    const size_t   min_req  = kv_est + gdn_est + (4ULL << 20);
    const size_t   auto_cap = min_req + (64ULL << 20) + moe_est;
    const size_t   arena_cap = (cfg_.ram_budget_bytes > 0) ? static_cast<size_t>(cfg_.ram_budget_bytes) : auto_cap;

    // Gate F0 Hardware / Arena Floor Contract!
    if (cfg_.ram_budget_bytes > 0 && cfg_.ram_budget_bytes < min_req) {
        std::snprintf(last_err_, sizeof(last_err_),
                      "Gate F0 refusal: ram_budget_bytes (%llu) below minimum KV+scratch floor (%zu)",
                      static_cast<unsigned long long>(cfg_.ram_budget_bytes), min_req);
        return MOKSHA_ERR_OUT_OF_MEMORY;
    }

    if (!arena_.init(arena_cap)) {
        std::snprintf(last_err_, sizeof(last_err_), "StaticArena allocation failed (%zu B)", arena_cap);
        return MOKSHA_ERR_OUT_OF_MEMORY;
    }

    uint32_t n_threads = cfg_.n_compute_threads;
    const int32_t* aff_ptr = nullptr;
    if (n_threads == 0) {
        n_threads = cpu_.physical_compute_cores ? cpu_.physical_compute_cores : 1u;
        if (n_threads > ThreadPool::kMaxThreads) n_threads = ThreadPool::kMaxThreads;
        aff_ptr = cpu_.compute_cpu_ids;
    }
    if (!pool_.init(n_threads, aff_ptr)) {
        return MOKSHA_ERR_IO;
    }

    if (!tokenizer_.init(gguf_, arena_)) {
        std::snprintf(last_err_, sizeof(last_err_), "Tokenizer init failed");
        return MOKSHA_ERR_BAD_GGUF;
    }

    if (!compile_model_bytecode(gguf_, hp_, kernels_, cfg_.ard_mode == MOKSHA_ARD_STATEFUL_UCB,
                                arena_, &bindings_, last_err_, sizeof(last_err_))) {
        return MOKSHA_ERR_BAD_GGUF;
    }

    if (!kv_.init(hp_, max_seq, cfg_.kv_mode, arena_)) {
        return MOKSHA_ERR_OUT_OF_MEMORY;
    }
    if (!ard_.init(hp_.n_layers, cfg_.ard_mode, cfg_.ard_budget_eps, arena_)) {
        return MOKSHA_ERR_OUT_OF_MEMORY;
    }

    if (hp_.is_moe()) {
        if (!expert_idx_.init(gguf_, hp_, arena_)) {
            return MOKSHA_ERR_BAD_GGUF;
        }
        const uint32_t n_log = cfg_.n_logical_experts ? cfg_.n_logical_experts : (hp_.n_experts_used * 2);
        if (!logical_cache_.init(hp_, n_log, cfg_.routing_beta, arena_)) {
            return MOKSHA_ERR_OUT_OF_MEMORY;
        }
        const uint32_t io_t = cfg_.n_io_threads ? cfg_.n_io_threads : 2u;
        if (!physical_store_.init(gguf_, hp_, expert_idx_, cfg_.io_regime,
                                  cfg_.expert_slot_fraction, io_t, arena_)) {
            return MOKSHA_ERR_OUT_OF_MEMORY;
        }

        const uint32_t max_b = (kPrefillChunk > hp_.n_experts_used) ? kPrefillChunk : hp_.n_experts_used;
        moe_ws_.exp_gate    = arena_.alloc_array<float>(static_cast<size_t>(max_b) * hp_.n_ff_exp);
        moe_ws_.exp_up      = arena_.alloc_array<float>(static_cast<size_t>(max_b) * hp_.n_ff_exp);
        moe_ws_.exp_mid     = arena_.alloc_array<float>(static_cast<size_t>(max_b) * hp_.n_ff_exp);
        moe_ws_.exp_mid_q8k = arena_.alloc_array<block_q8_K>(static_cast<size_t>(max_b) * ((hp_.n_ff_exp + 255) / 256 + 1));
        moe_ws_.exp_mid_q80 = arena_.alloc_array<block_q8_0>(static_cast<size_t>(max_b) * ((hp_.n_ff_exp + 31) / 32 + 1));
        moe_ws_.exp_down    = arena_.alloc_array<float>(static_cast<size_t>(max_b) * hp_.d_model);
        moe_ws_.x_q8k       = arena_.alloc_array<block_q8_K>(static_cast<size_t>(kPrefillChunk) * ((hp_.d_model + 255) / 256 + 1));
        moe_ws_.x_q80       = arena_.alloc_array<block_q8_0>(static_cast<size_t>(kPrefillChunk) * ((hp_.d_model + 31) / 32 + 1));
        if (!moe_ws_.exp_gate || !moe_ws_.exp_down || !moe_ws_.x_q80) {
            return MOKSHA_ERR_OUT_OF_MEMORY;
        }
    }

    const uint32_t q_dim   = hp_.n_heads * hp_.head_dim;
    const uint32_t kv_dim  = hp_.n_kv_heads * hp_.head_dim;
    const uint32_t max_ff  = (hp_.n_ff > hp_.n_ff_exp) ? hp_.n_ff : hp_.n_ff_exp;
    const uint32_t max_act = (max_ff > q_dim) ? ((max_ff > hp_.d_model) ? max_ff : hp_.d_model)
                                              : ((q_dim > hp_.d_model) ? q_dim : hp_.d_model);

    h_cur_        = arena_.alloc_array<float>(hp_.d_model);
    h_norm_       = arena_.alloc_array<float>(hp_.d_model);
    q_buf_        = arena_.alloc_array<float>(q_dim);
    k_buf_        = arena_.alloc_array<float>(kv_dim);
    v_buf_        = arena_.alloc_array<float>(kv_dim);
    attn_out_     = arena_.alloc_array<float>(q_dim);
    proj_out_     = arena_.alloc_array<float>(hp_.d_model);
    ffn_gate_     = arena_.alloc_array<float>(max_ff ? max_ff : hp_.d_model);
    ffn_up_       = arena_.alloc_array<float>(max_ff ? max_ff : hp_.d_model);
    ffn_out_      = arena_.alloc_array<float>(hp_.d_model);
    router_lgt_   = arena_.alloc_array<float>(hp_.n_experts ? hp_.n_experts : 16);
    logits_buf_   = arena_.alloc_array<float>(hp_.n_vocab);
    act_q8k_      = arena_.alloc_array<block_q8_K>((max_act + QK_K - 1) / QK_K + 1);
    act_q80_      = arena_.alloc_array<block_q8_0>((max_act + QK8_0 - 1) / QK8_0 + 1);
    sample_cands_ = arena_.alloc_array<CandToken>(hp_.n_vocab);

    pf_h_         = arena_.alloc_array<float>(static_cast<size_t>(kPrefillChunk) * hp_.d_model);
    pf_ffn_in_    = arena_.alloc_array<float>(static_cast<size_t>(kPrefillChunk) * hp_.d_model);
    pf_ffn_out_   = arena_.alloc_array<float>(static_cast<size_t>(kPrefillChunk) * hp_.d_model);
    pf_routes_    = arena_.alloc_array<SelectedExpert>(static_cast<size_t>(kPrefillChunk) *
                                                       (hp_.n_experts_used ? hp_.n_experts_used : 1));

    tok_hist_cap_ = max_seq;
    tok_hist_     = arena_.alloc_array<int32_t>(tok_hist_cap_);

    route_cap_    = hp_.is_moe() ? (static_cast<size_t>(max_seq) * hp_.n_layers * hp_.n_experts_used) : 64;
    route_trace_  = arena_.alloc_array<uint16_t>(route_cap_);

    if (!h_cur_ || !logits_buf_ || !act_q8k_ || !act_q80_ || !sample_cands_ || !pf_h_ ||
        !tok_hist_ || !route_trace_) {
        return MOKSHA_ERR_OUT_OF_MEMORY;
    }

    if (cfg_.enable_vulkan_uma) {
        (void)init_vulkan_uma(&vk_ctx_, arena_.base(), arena_.capacity());
    }

    if (cfg_.drafter_log_dir && !cfg_.session_no_log) {
        (void)drafter_cap_.init(cfg_.drafter_log_dir, hp_.d_model, gguf_.model_hash(),
                                gguf_.quant_hash(), cfg_.session_no_log);
    }

    std::memset(&stats_, 0, sizeof(stats_));
    stats_.arena_bytes_used     = arena_.used();
    stats_.arena_bytes_capacity = arena_.capacity();

    if (cfg_.telemetry_jsonl_path) {
        if (tlog_.open(cfg_.telemetry_jsonl_path)) {
            tlog_.log_open_event(gguf_path, cpu_, cfg_, arena_.capacity(),
                                 physical_store_.uses_kernel_io_ring());
        }
    }

    // FREEZE ARENA! Zero dynamic allocations permitted on the hot path from here onward!
    arena_.freeze();
    return MOKSHA_OK;
}

void MokshaEngine::close() noexcept {
    if (arena_.capacity() > 0) {
        moksha_stats_t snap;
        get_stats(&snap);
        tlog_.log_summary_event(snap);
    }
    tlog_.close();
    drafter_cap_.shutdown();
    pool_.shutdown();
    physical_store_.shutdown();
    shutdown_vulkan_uma(&vk_ctx_);
    gguf_.close();
    arena_.release();
    tok_hist_len_ = 0;
    route_len_    = 0;
    gen_steps_    = 0;
}

void MokshaEngine::parallel_gemv(const TensorBinding& w, const float* x_f32,
                                 const block_q8_K* x_q8k, const block_q8_0* x_q80,
                                 float* y_out, uint64_t exact_zero_mask) noexcept {
    struct GemvCtx {
        const KernelTable*   kernels;
        const TensorBinding* w;
        const float*         x_f32;
        const block_q8_K*    x_q8k;
        const block_q8_0*    x_q80;
        float*               y_out;
        uint64_t             exact_zero_mask;
        uint32_t             rows_per_tile;
        size_t               row_bytes;
    };

    const uint32_t tile_r  = (w.rows >= 256) ? 64u : 16u;
    const uint32_t n_tiles = (w.rows + tile_r - 1) / tile_r;
    GemvCtx ctx{&kernels_, &w, x_f32, x_q8k, x_q80, y_out, exact_zero_mask,
                tile_r, ggml_row_bytes(w.type, w.cols)};

    auto fn = [](uint32_t tile_idx, uint32_t /*tid*/, void* raw) noexcept {
        auto* c = static_cast<GemvCtx*>(raw);
        const uint32_t r0 = tile_idx * c->rows_per_tile;
        if (r0 >= c->w->rows) return;
        const uint32_t nr = (r0 + c->rows_per_tile <= c->w->rows) ? c->rows_per_tile : (c->w->rows - r0);
        const void* w_sub = static_cast<const uint8_t*>(c->w->ptr) + static_cast<size_t>(r0) * c->row_bytes;
        c->kernels->gemv_rows(c->w->type, w_sub, c->x_f32, c->x_q8k, c->x_q80,
                              c->y_out + r0, nr, c->w->cols, c->exact_zero_mask, false);
    };

    pool_.parallel_for_tiles(n_tiles, fn, &ctx);
}

void MokshaEngine::execute_dense_ffn(uint32_t layer, uint32_t seq_pos, const LayerBindings& lb,
                                     const float* x_norm, float h_mid_l2, float* ffn_out) noexcept {
    const uint32_t n_ff = lb.w_up.rows;
    if (hp_.d_model % QK_K == 0) kernels_.quantize_q8_K(x_norm, act_q8k_, hp_.d_model, nullptr, nullptr);
    if (hp_.d_model % QK8_0 == 0) kernels_.quantize_q8_0(x_norm, act_q80_, hp_.d_model, nullptr);

    const uint32_t n_panels = n_ff / 256;
    uint32_t audited_p      = 0xFFFFFFFFu;
    float    audit_q        = 1.0f;
    float    raw_rho[64]    = {};

    uint64_t active_mask = 0xFFFFFFFFFFFFFFFFULL;
    if (ard_.mode() == MOKSHA_ARD_STATEFUL_UCB && n_panels > 0 && n_panels <= 64) {
        active_mask = ard_.screen_panels_pre_ffn(layer, seq_pos, gen_steps_, kernels_, lb.ard_meta,
                                                 x_norm, act_q80_, h_mid_l2, &audited_p, &audit_q, raw_rho);
        stats_.ard_panels_total += n_panels;
        for (uint32_t p = 0; p < n_panels; ++p) {
            if (!((active_mask >> p) & 1ULL)) stats_.ard_panels_omitted++;
        }
    }

    const ActKind act = lb.w_gate.ptr ? hp_.act_kind : ActKind::RELU2;

    if (ard_.mode() == MOKSHA_ARD_STATELESS_GATE && lb.w_gate.ptr && n_panels > 0 && n_panels <= 64) {
        parallel_gemv(lb.w_gate, x_norm, act_q8k_, act_q80_, ffn_gate_);
        const size_t up_rb = ggml_row_bytes(lb.w_up.type, lb.w_up.cols);
        const float  thr   = ard_.eps_budget() * (h_mid_l2 + 1e-6f);
        uint32_t omitted   = 0;
        for (uint32_t p = 0; p < n_panels; ++p) {
            const float* g_sub = ffn_gate_ + static_cast<size_t>(p) * 256;
            float g_sq = 0.0f;
            for (uint32_t j = 0; j < 256; ++j) {
                const float s = g_sub[j] / (1.0f + std::exp(-g_sub[j]));
                g_sq += s * s;
            }
            const float bound = (lb.ard_meta.down_frob_norm ? lb.ard_meta.down_frob_norm[p] : 1.0f) * std::sqrt(g_sq);
            if (bound <= thr && omitted + 1 < n_panels) {
                std::memset(ffn_gate_ + static_cast<size_t>(p) * 256, 0, 256 * sizeof(float));
                omitted++;
            } else {
                const void* up_sub = static_cast<const uint8_t*>(lb.w_up.ptr) + static_cast<size_t>(p) * 256 * up_rb;
                kernels_.gemv_rows(lb.w_up.type, up_sub, x_norm, act_q8k_, act_q80_,
                                   ffn_up_ + static_cast<size_t>(p) * 256, 256, lb.w_up.cols, 0ULL, false);
                kernels_.act_fused(act, ffn_gate_ + static_cast<size_t>(p) * 256,
                                   ffn_up_ + static_cast<size_t>(p) * 256,
                                   ffn_gate_ + static_cast<size_t>(p) * 256, 256);
            }
        }
        stats_.ard_panels_total   += n_panels;
        stats_.ard_panels_omitted += omitted;
    } else if (ard_.mode() == MOKSHA_ARD_STATEFUL_UCB && n_panels > 0 && n_panels <= 64 &&
               active_mask != ((n_panels == 64) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << n_panels) - 1ULL))) {
        const size_t gate_rb = lb.w_gate.ptr ? ggml_row_bytes(lb.w_gate.type, lb.w_gate.cols) : 0;
        const size_t up_rb   = ggml_row_bytes(lb.w_up.type, lb.w_up.cols);
        for (uint32_t p = 0; p < n_panels; ++p) {
            if (!((active_mask >> p) & 1ULL)) {
                std::memset(ffn_gate_ + static_cast<size_t>(p) * 256, 0, 256 * sizeof(float));
                continue;
            }
            const void* up_sub = static_cast<const uint8_t*>(lb.w_up.ptr) + static_cast<size_t>(p) * 256 * up_rb;
            kernels_.gemv_rows(lb.w_up.type, up_sub, x_norm, act_q8k_, act_q80_,
                               ffn_up_ + static_cast<size_t>(p) * 256, 256, lb.w_up.cols, 0ULL, false);
            if (lb.w_gate.ptr) {
                const void* g_sub = static_cast<const uint8_t*>(lb.w_gate.ptr) + static_cast<size_t>(p) * 256 * gate_rb;
                kernels_.gemv_rows(lb.w_gate.type, g_sub, x_norm, act_q8k_, act_q80_,
                                   ffn_gate_ + static_cast<size_t>(p) * 256, 256, lb.w_gate.cols, 0ULL, false);
            }
            kernels_.act_fused(act, ffn_gate_ + static_cast<size_t>(p) * 256,
                               ffn_up_ + static_cast<size_t>(p) * 256,
                               ffn_gate_ + static_cast<size_t>(p) * 256, 256);
        }
    } else {
        parallel_gemv(lb.w_up, x_norm, act_q8k_, act_q80_, ffn_up_);
        if (lb.w_gate.ptr) {
            parallel_gemv(lb.w_gate, x_norm, act_q8k_, act_q80_, ffn_gate_);
        }
        kernels_.act_fused(act, ffn_gate_, ffn_up_, ffn_gate_, n_ff);
    }

    if (ard_.mode() == MOKSHA_ARD_CERT_FROBENIUS && n_panels > 0 && n_panels <= 64) {
        (void)ard_.apply_frobenius_certificate(lb.ard_meta, ffn_gate_, h_mid_l2,
                                               &stats_.ard_panels_total, &stats_.ard_panels_omitted);
    }

    uint64_t zero_mask = 0;
    if (n_ff % QK_K == 0) kernels_.quantize_q8_K(ffn_gate_, act_q8k_, n_ff, &zero_mask, nullptr);
    if (n_ff % QK8_0 == 0) kernels_.quantize_q8_0(ffn_gate_, act_q80_, n_ff, nullptr);

    const bool use_skip = (ard_.mode() != MOKSHA_ARD_OFF) && (n_ff % QK_K == 0) && (n_panels <= 64);
    if (ard_.mode() == MOKSHA_ARD_EXACT_ZERO && use_skip) {
        stats_.ard_panels_total += n_panels;
        for (uint32_t p = 0; p < n_panels; ++p) {
            stats_.ard_panels_omitted += ((zero_mask >> p) & 1ULL);
        }
    }

    parallel_gemv(lb.w_down, ffn_gate_, act_q8k_, act_q80_, ffn_out, use_skip ? zero_mask : 0ULL);

    if (ard_.mode() == MOKSHA_ARD_STATEFUL_UCB && n_panels > 0 && n_panels <= 64) {
        ard_.update_post_ffn(layer, lb.ard_meta, active_mask, audited_p, audit_q, raw_rho,
                             ffn_gate_, h_mid_l2);
    }
}

void MokshaEngine::issue_fate_lookahead(uint32_t cur_layer, const float* h_cur_state,
                                        bool freeze_l) noexcept {
    // Predict upcoming experts at layers cur_layer + 1 and cur_layer + 2 using pinned router gates!
    for (uint32_t delta = 1; delta <= 2; ++delta) {
        const uint32_t fl = cur_layer + delta;
        if (fl >= hp_.n_layers) break;
        const LayerBindings& flb = bindings_.layers[fl];
        if (!flb.is_moe || !flb.w_router.ptr) continue;

        uint32_t pred_ids[16];
        const uint32_t want = (hp_.n_experts_used < 8) ? hp_.n_experts_used : 8u;
        const uint32_t got  = FatePredictor::predict_layer_experts(
            hp_, kernels_, flb.w_router.type, flb.w_router.ptr, flb.ffn_norm_f32,
            h_cur_state, want, pred_ids);
        if (got > 0) {
            if (!freeze_l) {
                logical_cache_.admit_lookahead(fl, pred_ids, got);
            }
            physical_store_.prefetch_experts_async(fl, pred_ids, got);
        }
    }
}

void MokshaEngine::record_route_trace(const SelectedExpert* sel, uint32_t k) noexcept {
    if (!route_trace_) return;
    for (uint32_t i = 0; i < k && route_len_ < route_cap_; ++i) {
        route_trace_[route_len_++] = static_cast<uint16_t>(sel[i].expert_id);
    }
}

void MokshaEngine::forward_single_token_internal(int32_t token, uint32_t seq_pos,
                                                 bool policy_votes, float* out_logits) noexcept {
    const uint32_t u_tok = (token >= 0 && static_cast<uint32_t>(token) < hp_.n_vocab)
                               ? static_cast<uint32_t>(token)
                               : 0u;

    for (uint32_t pc = 0; pc < bindings_.n_insts; ++pc) {
        const BytecodeInst& inst = bindings_.program[pc];
        if (inst.op == OpCode::HALT) break;

        if (inst.op == OpCode::EMBED_LOOKUP) {
            const size_t rb = ggml_row_bytes(bindings_.tok_embd.type, hp_.d_model);
            const void* row = static_cast<const uint8_t*>(bindings_.tok_embd.ptr) +
                              static_cast<size_t>(u_tok) * rb;
            kernels_.dequant_row(bindings_.tok_embd.type, row, h_cur_, hp_.d_model);
            continue;
        }

        if (inst.op == OpCode::LAYER_ATTN_BLOCK) {
            const LayerBindings& lb = bindings_.layers[inst.layer_idx];
            kernels_.rmsnorm(h_norm_, h_cur_, lb.attn_norm_f32, hp_.d_model, hp_.rms_eps);

            if (hp_.d_model % QK_K == 0) kernels_.quantize_q8_K(h_norm_, act_q8k_, hp_.d_model, nullptr, nullptr);
            if (hp_.d_model % QK8_0 == 0) kernels_.quantize_q8_0(h_norm_, act_q80_, hp_.d_model, nullptr);

            parallel_gemv(lb.wq, h_norm_, act_q8k_, act_q80_, q_buf_);
            parallel_gemv(lb.wk, h_norm_, act_q8k_, act_q80_, k_buf_);
            parallel_gemv(lb.wv, h_norm_, act_q8k_, act_q80_, v_buf_);

            if (lb.is_gdn) {
                kv_.gdn_step_and_query(lb.layer_idx, q_buf_, k_buf_, v_buf_, 0.92f, attn_out_);
            } else {
                kernels_.rope_inplace(q_buf_, hp_.n_heads, hp_.head_dim, seq_pos,
                                      hp_.rope_freq_base, hp_.rope_neox);
                kernels_.rope_inplace(k_buf_, hp_.n_kv_heads, hp_.head_dim, seq_pos,
                                      hp_.rope_freq_base, hp_.rope_neox);
                kv_.store_kv(lb.layer_idx, seq_pos, k_buf_, v_buf_);
                kv_.attention_decode(lb.layer_idx, seq_pos, kernels_, pool_, q_buf_, attn_out_);
            }

            const uint32_t q_dim = hp_.n_heads * hp_.head_dim;
            if (q_dim % QK_K == 0) kernels_.quantize_q8_K(attn_out_, act_q8k_, q_dim, nullptr, nullptr);
            if (q_dim % QK8_0 == 0) kernels_.quantize_q8_0(attn_out_, act_q80_, q_dim, nullptr);
            parallel_gemv(lb.wo, attn_out_, act_q8k_, act_q80_, proj_out_);

            for (uint32_t i = 0; i < hp_.d_model; ++i) h_cur_[i] += proj_out_[i];

            // Overlap Fate adjacent-layer lookahead prefetch right after attention residual!
            if (hp_.is_moe()) {
                issue_fate_lookahead(lb.layer_idx, h_cur_, !policy_votes);
            }
            continue;
        }

        if (inst.op == OpCode::LAYER_DENSE_FFN) {
            const LayerBindings& lb = bindings_.layers[inst.layer_idx];
            const float h_l2        = vec_l2_norm(h_cur_, hp_.d_model);
            kernels_.rmsnorm(h_norm_, h_cur_, lb.ffn_norm_f32, hp_.d_model, hp_.rms_eps);
            execute_dense_ffn(lb.layer_idx, seq_pos, lb, h_norm_, h_l2, ffn_out_);
            for (uint32_t i = 0; i < hp_.d_model; ++i) h_cur_[i] += ffn_out_[i];
            continue;
        }

        if (inst.op == OpCode::LAYER_MOE_FFN) {
            const LayerBindings& lb = bindings_.layers[inst.layer_idx];
            const float h_l2        = vec_l2_norm(h_cur_, hp_.d_model);
            kernels_.rmsnorm(h_norm_, h_cur_, lb.ffn_norm_f32, hp_.d_model, hp_.rms_eps);

            if (hp_.d_model % QK_K == 0) kernels_.quantize_q8_K(h_norm_, act_q8k_, hp_.d_model, nullptr, nullptr);
            if (hp_.d_model % QK8_0 == 0) kernels_.quantize_q8_0(h_norm_, act_q80_, hp_.d_model, nullptr);

            // 1. Router gate logits -> Normative PSR Logical Cache L (returns sorted ascending by expert_id!)
            kernels_.gemv_rows(lb.w_router.type, lb.w_router.ptr, h_norm_, act_q8k_, act_q80_,
                               router_lgt_, hp_.n_experts, hp_.d_model, 0ULL, false);

            SelectedExpert selected[LogicalCache::kMaxTopK];
            logical_cache_.route_and_update(lb.layer_idx, seq_pos, gen_steps_, router_lgt_,
                                            selected, /*freeze_state=*/!policy_votes,
                                            &stats_.logical_cache_hits, &stats_.logical_cache_lookups);
            if (policy_votes) {
                record_route_trace(selected, hp_.n_experts_used);
            }

            // 2. Optional always-on Shared Expert
            if (lb.w_up.ptr && lb.w_down.ptr) {
                execute_dense_ffn(lb.layer_idx, seq_pos, lb, h_norm_, h_l2, proj_out_);
                for (uint32_t i = 0; i < hp_.d_model; ++i) h_cur_[i] += proj_out_[i];
            }

            // 3. Dual-Regime Routed Experts (INV-7 canonical reduction into h_cur_!)
            execute_moe_decode_token(lb.layer_idx, hp_, kernels_, pool_, physical_store_,
                                     selected, h_norm_, moe_ws_, h_cur_,
                                     &stats_.physical_slot_hits, &stats_.physical_slot_misses,
                                     &stats_.cold_bytes_read, &stats_.io_stall_ms);
            continue;
        }

        if (inst.op == OpCode::FINAL_LOGITS) {
            kernels_.rmsnorm(h_norm_, h_cur_, bindings_.output_norm_f32, hp_.d_model, hp_.rms_eps);
            if (out_logits || (cfg_.drafter_log_dir && !cfg_.session_no_log)) {
                float* dst_l = out_logits ? out_logits : logits_buf_;
                if (hp_.d_model % QK_K == 0) kernels_.quantize_q8_K(h_norm_, act_q8k_, hp_.d_model, nullptr, nullptr);
                if (hp_.d_model % QK8_0 == 0) kernels_.quantize_q8_0(h_norm_, act_q80_, hp_.d_model, nullptr);
                parallel_gemv(bindings_.output_lm_head, h_norm_, act_q8k_, act_q80_, dst_l);
                if (out_logits && dst_l != logits_buf_) {
                    std::memcpy(logits_buf_, dst_l, hp_.n_vocab * sizeof(float));
                }
            }
        }
    }
}

void MokshaEngine::record_token_history(int32_t tok) noexcept {
    if (!tok_hist_ || tok_hist_cap_ == 0) return;
    if (tok_hist_len_ < tok_hist_cap_) {
        tok_hist_[tok_hist_len_++] = tok;
    } else {
        std::memmove(tok_hist_, tok_hist_ + 1, (tok_hist_cap_ - 1) * sizeof(int32_t));
        tok_hist_[tok_hist_cap_ - 1] = tok;
    }
}

moksha_status_t MokshaEngine::prefill(const int32_t* tokens, uint32_t n_tokens,
                                      float* out_logits) noexcept {
    if (!tokens || n_tokens == 0) return MOKSHA_ERR_INVALID_ARG;
    if (kv_.seq_len() + n_tokens > kv_.max_seq_len()) return MOKSHA_ERR_OUT_OF_MEMORY;

    const uint64_t t0 = pal::monotonic_ns();
    uint32_t offset   = 0;

    while (offset < n_tokens) {
        const uint32_t B = (n_tokens - offset > kPrefillChunk) ? kPrefillChunk : (n_tokens - offset);
        const uint32_t base_pos = kv_.seq_len();

        if (!hp_.is_moe()) {
            for (uint32_t b = 0; b < B; ++b) {
                const bool need_l = (offset + b + 1 == n_tokens);
                forward_single_token_internal(tokens[offset + b], base_pos + b,
                                              /*policy_votes=*/false, need_l ? out_logits : nullptr);
                kv_.advance_pos(1);
                record_token_history(tokens[offset + b]);
            }
        } else {
            // Layer-Major Expert Sweep across all B prompt tokens with Vote Freeze!
            const size_t emb_rb = ggml_row_bytes(bindings_.tok_embd.type, hp_.d_model);
            for (uint32_t b = 0; b < B; ++b) {
                const int32_t tok    = tokens[offset + b];
                const uint32_t u_tok = (tok >= 0 && static_cast<uint32_t>(tok) < hp_.n_vocab)
                                           ? static_cast<uint32_t>(tok)
                                           : 0u;
                const void* row = static_cast<const uint8_t*>(bindings_.tok_embd.ptr) +
                                  static_cast<size_t>(u_tok) * emb_rb;
                kernels_.dequant_row(bindings_.tok_embd.type, row,
                                     pf_h_ + static_cast<size_t>(b) * hp_.d_model, hp_.d_model);
                record_token_history(tok);
            }

            for (uint32_t l = 0; l < hp_.n_layers; ++l) {
                const LayerBindings& lb = bindings_.layers[l];

                for (uint32_t b = 0; b < B; ++b) {
                    float* hb = pf_h_ + static_cast<size_t>(b) * hp_.d_model;
                    kernels_.rmsnorm(h_norm_, hb, lb.attn_norm_f32, hp_.d_model, hp_.rms_eps);
                    if (hp_.d_model % QK_K == 0) kernels_.quantize_q8_K(h_norm_, act_q8k_, hp_.d_model, nullptr, nullptr);
                    if (hp_.d_model % QK8_0 == 0) kernels_.quantize_q8_0(h_norm_, act_q80_, hp_.d_model, nullptr);

                    parallel_gemv(lb.wq, h_norm_, act_q8k_, act_q80_, q_buf_);
                    parallel_gemv(lb.wk, h_norm_, act_q8k_, act_q80_, k_buf_);
                    parallel_gemv(lb.wv, h_norm_, act_q8k_, act_q80_, v_buf_);

                    if (lb.is_gdn) {
                        kv_.gdn_step_and_query(l, q_buf_, k_buf_, v_buf_, 0.92f, attn_out_);
                    } else {
                        const uint32_t p = base_pos + b;
                        kernels_.rope_inplace(q_buf_, hp_.n_heads, hp_.head_dim, p,
                                              hp_.rope_freq_base, hp_.rope_neox);
                        kernels_.rope_inplace(k_buf_, hp_.n_kv_heads, hp_.head_dim, p,
                                              hp_.rope_freq_base, hp_.rope_neox);
                        kv_.store_kv(l, p, k_buf_, v_buf_);
                        kv_.attention_decode(l, p, kernels_, pool_, q_buf_, attn_out_);
                    }

                    const uint32_t q_dim = hp_.n_heads * hp_.head_dim;
                    if (q_dim % QK_K == 0) kernels_.quantize_q8_K(attn_out_, act_q8k_, q_dim, nullptr, nullptr);
                    if (q_dim % QK8_0 == 0) kernels_.quantize_q8_0(attn_out_, act_q80_, q_dim, nullptr);
                    parallel_gemv(lb.wo, attn_out_, act_q8k_, act_q80_, proj_out_);
                    for (uint32_t i = 0; i < hp_.d_model; ++i) hb[i] += proj_out_[i];
                }

                if (!lb.is_moe) {
                    for (uint32_t b = 0; b < B; ++b) {
                        float* hb        = pf_h_ + static_cast<size_t>(b) * hp_.d_model;
                        const float h_l2 = vec_l2_norm(hb, hp_.d_model);
                        kernels_.rmsnorm(h_norm_, hb, lb.ffn_norm_f32, hp_.d_model, hp_.rms_eps);
                        execute_dense_ffn(l, base_pos + b, lb, h_norm_, h_l2, ffn_out_);
                        for (uint32_t i = 0; i < hp_.d_model; ++i) hb[i] += ffn_out_[i];
                    }
                } else {
                    std::memset(pf_ffn_out_, 0, static_cast<size_t>(B) * hp_.d_model * sizeof(float));
                    for (uint32_t b = 0; b < B; ++b) {
                        float* hb        = pf_h_ + static_cast<size_t>(b) * hp_.d_model;
                        float* x_in      = pf_ffn_in_ + static_cast<size_t>(b) * hp_.d_model;
                        const float h_l2 = vec_l2_norm(hb, hp_.d_model);
                        kernels_.rmsnorm(x_in, hb, lb.ffn_norm_f32, hp_.d_model, hp_.rms_eps);
                        if (hp_.d_model % QK_K == 0) kernels_.quantize_q8_K(x_in, act_q8k_, hp_.d_model, nullptr, nullptr);
                        if (hp_.d_model % QK8_0 == 0) kernels_.quantize_q8_0(x_in, act_q80_, hp_.d_model, nullptr);

                        kernels_.gemv_rows(lb.w_router.type, lb.w_router.ptr, x_in, act_q8k_, act_q80_,
                                           router_lgt_, hp_.n_experts, hp_.d_model, 0ULL, false);

                        // Freeze LogicalCache L state during prefill!
                        SelectedExpert* sel = pf_routes_ + static_cast<size_t>(b) * hp_.n_experts_used;
                        logical_cache_.route_and_update(l, base_pos + b, 0, router_lgt_, sel,
                                                        /*freeze_state=*/true, nullptr, nullptr);
                        record_route_trace(sel, hp_.n_experts_used);

                        if (lb.w_up.ptr && lb.w_down.ptr) {
                            execute_dense_ffn(l, base_pos + b, lb, x_in, h_l2, proj_out_);
                            for (uint32_t i = 0; i < hp_.d_model; ++i) hb[i] += proj_out_[i];
                        }
                    }

                    execute_moe_prefill_layer_major(
                        l, B, hp_, kernels_, pool_, physical_store_, pf_routes_, pf_ffn_in_,
                        moe_ws_, pf_h_, /*policy_votes=*/false, &stats_.physical_slot_hits,
                        &stats_.physical_slot_misses, &stats_.cold_bytes_read, &stats_.io_stall_ms);
                }
            }

            kv_.advance_pos(B);

            if (offset + B == n_tokens) {
                const float* h_last = pf_h_ + static_cast<size_t>(B - 1) * hp_.d_model;
                std::memcpy(h_cur_, h_last, hp_.d_model * sizeof(float));
                kernels_.rmsnorm(h_norm_, h_cur_, bindings_.output_norm_f32, hp_.d_model, hp_.rms_eps);
                float* dst_l = out_logits ? out_logits : logits_buf_;
                if (hp_.d_model % QK_K == 0) kernels_.quantize_q8_K(h_norm_, act_q8k_, hp_.d_model, nullptr, nullptr);
                if (hp_.d_model % QK8_0 == 0) kernels_.quantize_q8_0(h_norm_, act_q80_, hp_.d_model, nullptr);
                parallel_gemv(bindings_.output_lm_head, h_norm_, act_q8k_, act_q80_, dst_l);
                if (out_logits && dst_l != logits_buf_) {
                    std::memcpy(logits_buf_, dst_l, hp_.n_vocab * sizeof(float));
                }
            }
        }
        offset += B;
    }

    stats_.prefill_tokens += n_tokens;
    stats_.prefill_ms     += static_cast<double>(pal::monotonic_ns() - t0) * 1e-6;
    return MOKSHA_OK;
}

moksha_status_t MokshaEngine::decode_step(int32_t token_id, float* out_logits) noexcept {
    if (kv_.seq_len() >= kv_.max_seq_len()) return MOKSHA_ERR_OUT_OF_MEMORY;
    const uint64_t t0  = pal::monotonic_ns();
    const uint32_t pos = kv_.seq_len();

    forward_single_token_internal(token_id, pos, /*policy_votes=*/true, out_logits);
    kv_.advance_pos(1);
    record_token_history(token_id);
    gen_steps_++;

    if (cfg_.drafter_log_dir && !cfg_.session_no_log) {
        const float* raw_l = out_logits ? out_logits : logits_buf_;
        const int32_t greedy_next = sample_greedy_argmax(raw_l, hp_.n_vocab);
        drafter_cap_.record_verified_step(seq_id_, pos, token_id, greedy_next, h_norm_, raw_l,
                                          hp_.n_vocab, false, -1, false);
    }

    stats_.decode_tokens += 1;
    stats_.decode_ms     += static_cast<double>(pal::monotonic_ns() - t0) * 1e-6;
    return MOKSHA_OK;
}

uint32_t MokshaEngine::draft_tokens(int32_t cur_token, uint32_t max_k, int32_t* out_draft) noexcept {
    if (max_k == 0 || !out_draft) return 0;
    if (max_k > 8) max_k = 8;

    // 1. Native Multi-Token Prediction (MTP) Head if present
    if (bindings_.mtp_proj.ptr && bindings_.mtp_proj.cols == hp_.d_model &&
        bindings_.mtp_proj.rows == hp_.d_model) {
        std::memcpy(proj_out_, h_norm_, hp_.d_model * sizeof(float));
        uint32_t drafted = 0;
        for (uint32_t k = 0; k < max_k; ++k) {
            if (hp_.d_model % QK_K == 0) kernels_.quantize_q8_K(proj_out_, act_q8k_, hp_.d_model, nullptr, nullptr);
            if (hp_.d_model % QK8_0 == 0) kernels_.quantize_q8_0(proj_out_, act_q80_, hp_.d_model, nullptr);
            parallel_gemv(bindings_.mtp_proj, proj_out_, act_q8k_, act_q80_, ffn_out_);
            if (bindings_.mtp_norm_f32) {
                kernels_.rmsnorm(proj_out_, ffn_out_, bindings_.mtp_norm_f32, hp_.d_model, hp_.rms_eps);
            } else {
                std::memcpy(proj_out_, ffn_out_, hp_.d_model * sizeof(float));
            }
            if (hp_.d_model % QK_K == 0) kernels_.quantize_q8_K(proj_out_, act_q8k_, hp_.d_model, nullptr, nullptr);
            if (hp_.d_model % QK8_0 == 0) kernels_.quantize_q8_0(proj_out_, act_q80_, hp_.d_model, nullptr);
            parallel_gemv(bindings_.output_lm_head, proj_out_, act_q8k_, act_q80_, logits_buf_);
            out_draft[drafted++] = sample_greedy_argmax(logits_buf_, hp_.n_vocab);
        }
        return drafted;
    }

    // 2. Prompt/Trajectory Suffix N-Gram Lookup (n = 3 -> 2 -> 1)
    if (tok_hist_len_ < 2) return 0;
    for (uint32_t n = 3; n >= 1; --n) {
        if (tok_hist_len_ < n) continue;
        int32_t suffix[3];
        if (n == 1) {
            suffix[0] = cur_token;
        } else if (n == 2) {
            suffix[0] = tok_hist_[tok_hist_len_ - 1];
            suffix[1] = cur_token;
        } else {
            suffix[0] = tok_hist_[tok_hist_len_ - 2];
            suffix[1] = tok_hist_[tok_hist_len_ - 1];
            suffix[2] = cur_token;
        }

        for (int32_t pos = static_cast<int32_t>(tok_hist_len_) - static_cast<int32_t>(n) - 1;
             pos >= 0; --pos) {
            bool match = true;
            for (uint32_t j = 0; j < n; ++j) {
                if (tok_hist_[pos + static_cast<int32_t>(j)] != suffix[j]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                uint32_t drafted = 0;
                uint32_t src     = static_cast<uint32_t>(pos) + n;
                while (drafted < max_k && src < tok_hist_len_) {
                    out_draft[drafted++] = tok_hist_[src++];
                }
                if (drafted > 0) return drafted;
            }
        }
    }
    return 0;
}

int32_t MokshaEngine::sample(const float* logits, const moksha_sample_params_t* sp_in,
                             const int32_t* recent_tokens, uint32_t n_recent) noexcept {
    moksha_sample_params_t sp;
    if (sp_in) {
        sp = *sp_in;
    } else {
        moksha_default_sample_params(&sp);
    }
    if (!rng_seeded_ && sp.rng_seed != 0) {
        sample_rng_ = SplitMix64(sp.rng_seed);
        rng_seeded_ = true;
    }
    return sample_logits(logits, hp_.n_vocab, sp, sample_rng_, recent_tokens, n_recent, sample_cands_);
}

int32_t MokshaEngine::decode_speculative(int32_t input_token, const moksha_sample_params_t* sp,
                                         int32_t* out_accepted_tokens, uint32_t max_out) noexcept {
    if (!out_accepted_tokens || max_out == 0) return MOKSHA_ERR_INVALID_ARG;

    uint32_t k_cap = cfg_.max_draft_tokens ? cfg_.max_draft_tokens : 4u;
    if (k_cap + 1 > max_out) k_cap = max_out - 1;
    // SpecFit MoE paging cap
    if (hp_.is_moe() && !physical_store_.is_zero_copy_resident() && k_cap > 3) {
        k_cap = 3;
    }

    const uint64_t t0 = pal::monotonic_ns();
    int32_t draft[16];
    const uint32_t n_draft = cfg_.enable_speculative ? draft_tokens(input_token, k_cap, draft) : 0u;

    if (kv_.seq_len() >= kv_.max_seq_len()) return MOKSHA_ERR_OUT_OF_MEMORY;
    const uint32_t base_pos = kv_.seq_len();

    forward_single_token_internal(input_token, base_pos, /*policy_votes=*/true, logits_buf_);
    kv_.advance_pos(1);
    record_token_history(input_token);
    gen_steps_++;
    stats_.spec_verify_steps++;

    int32_t target_tok = sample(logits_buf_, sp, tok_hist_, tok_hist_len_);
    uint32_t accepted  = 0;

    if (n_draft == 0) {
        if (cfg_.drafter_log_dir && !cfg_.session_no_log) {
            drafter_cap_.record_verified_step(seq_id_, base_pos, input_token, target_tok, h_norm_,
                                              logits_buf_, hp_.n_vocab, false, -1, false);
        }
        out_accepted_tokens[accepted++] = target_tok;
        stats_.decode_tokens += accepted;
        stats_.decode_ms     += static_cast<double>(pal::monotonic_ns() - t0) * 1e-6;
        return static_cast<int32_t>(accepted);
    }

    for (uint32_t i = 0; i < n_draft; ++i) {
        const uint32_t step_pos = base_pos + i;
        const int32_t  cond_tok = (i == 0) ? input_token : draft[i - 1];

        if (draft[i] != target_tok) {
            if (cfg_.drafter_log_dir && !cfg_.session_no_log) {
                drafter_cap_.record_verified_step(seq_id_, step_pos, cond_tok, target_tok, h_norm_,
                                                  logits_buf_, hp_.n_vocab, true, draft[i], false);
            }
            out_accepted_tokens[accepted++] = target_tok;
            stats_.decode_tokens += accepted;
            stats_.decode_ms     += static_cast<double>(pal::monotonic_ns() - t0) * 1e-6;
            return static_cast<int32_t>(accepted);
        }

        if (cfg_.drafter_log_dir && !cfg_.session_no_log) {
            drafter_cap_.record_verified_step(seq_id_, step_pos, cond_tok, target_tok, h_norm_,
                                              logits_buf_, hp_.n_vocab, false, -1, false);
        }
        out_accepted_tokens[accepted++] = target_tok;
        stats_.spec_accepted_tokens++;

        if (kv_.seq_len() >= kv_.max_seq_len()) break;
        (void)kv_.checkpoint_state(i);
        const uint32_t next_pos = kv_.seq_len();
        forward_single_token_internal(draft[i], next_pos, /*policy_votes=*/true, logits_buf_);
        kv_.advance_pos(1);
        record_token_history(draft[i]);
        gen_steps_++;
        target_tok = sample(logits_buf_, sp, tok_hist_, tok_hist_len_);
    }

    if (accepted < max_out) {
        if (cfg_.drafter_log_dir && !cfg_.session_no_log) {
            drafter_cap_.record_verified_step(seq_id_, base_pos + n_draft, draft[n_draft - 1],
                                              target_tok, h_norm_, logits_buf_, hp_.n_vocab,
                                              false, -1, false);
        }
        out_accepted_tokens[accepted++] = target_tok;
    }

    stats_.decode_tokens += accepted;
    stats_.decode_ms     += static_cast<double>(pal::monotonic_ns() - t0) * 1e-6;
    return static_cast<int32_t>(accepted);
}

size_t MokshaEngine::export_route_trace(uint8_t* out_buf, size_t cap) const noexcept {
    const size_t total_bytes = route_len_ * sizeof(uint16_t);
    if (!out_buf || cap == 0) return total_bytes;
    const size_t n_copy = (total_bytes < cap) ? total_bytes : cap;
    std::memcpy(out_buf, route_trace_, n_copy);
    return n_copy;
}

uint64_t MokshaEngine::trim_memory(uint64_t target_free_bytes) noexcept {
    return physical_store_.trim_memory(target_free_bytes);
}

void MokshaEngine::reset_kv() noexcept {
    drafter_cap_.flush_sequence();
    kv_.reset();
    ard_.reset();
    logical_cache_.reset();
    tok_hist_len_ = 0;
    route_len_    = 0;
    gen_steps_    = 0;
    seq_id_++;
    rng_seeded_   = false;
}

void MokshaEngine::get_stats(moksha_stats_t* out_stats) const noexcept {
    if (!out_stats) return;
    *out_stats                         = stats_;
    out_stats->drafter_segments_logged = drafter_cap_.segments_logged();
    out_stats->drafter_segments_dropped= drafter_cap_.segments_dropped();
    out_stats->arena_bytes_used        = arena_.used();
    out_stats->arena_bytes_capacity    = arena_.capacity();
}

} // namespace moksha

// ============================================================================
// Public C99 / C++20 Embedding ABI Implementation (include/moksha.h)
// ============================================================================
extern "C" {

void moksha_default_config(moksha_config_t* cfg) {
    if (!cfg) return;
    std::memset(cfg, 0, sizeof(*cfg));
    cfg->ram_budget_bytes     = 0;
    cfg->max_seq_len          = 4096;
    cfg->n_compute_threads    = 0;
    cfg->n_io_threads         = 2;
    cfg->expert_slot_fraction = 0.0f;
    cfg->n_logical_experts    = 0;
    cfg->routing_beta         = 0.0f;
    cfg->kv_mode              = MOKSHA_KV_ROTO4;
    cfg->io_regime            = MOKSHA_IO_AUTO;
    cfg->ard_mode             = MOKSHA_ARD_EXACT_ZERO;
    cfg->ard_budget_eps       = 0.015f;
    cfg->enable_speculative   = true;
    cfg->max_draft_tokens     = 4;
    cfg->enable_vulkan_uma    = false;
    cfg->drafter_log_dir      = nullptr;
    cfg->session_no_log       = false;
    cfg->telemetry_jsonl_path = nullptr;
    cfg->bitplane_sidecar_path= nullptr;
}

void moksha_default_sample_params(moksha_sample_params_t* sp) {
    if (!sp) return;
    sp->temperature     = 0.0f;
    sp->top_k           = 40;
    sp->top_p           = 0.95f;
    sp->min_p           = 0.05f;
    sp->xtc_probability = 0.0f;
    sp->xtc_threshold   = 0.1f;
    sp->repeat_penalty  = 1.0f;
    sp->rng_seed        = 0x9E3779B97F4A7C15ULL;
}

moksha_status_t moksha_open(const char* gguf_path, const moksha_config_t* cfg,
                            moksha_context_t** out_ctx) {
    if (!out_ctx) return MOKSHA_ERR_INVALID_ARG;
    *out_ctx = nullptr;
    void* mem = moksha::pal::vm_alloc(sizeof(moksha_context));
    if (!mem) return MOKSHA_ERR_OUT_OF_MEMORY;
    auto* ctx = new (mem) moksha_context();
    const moksha_status_t st = ctx->impl.open(gguf_path, cfg);
    if (st != MOKSHA_OK) {
        ctx->~moksha_context();
        moksha::pal::vm_free(mem, sizeof(moksha_context));
        return st;
    }
    *out_ctx = ctx;
    return MOKSHA_OK;
}

void moksha_close(moksha_context_t* ctx) {
    if (!ctx) return;
    ctx->~moksha_context();
    moksha::pal::vm_free(ctx, sizeof(moksha_context));
}

uint32_t moksha_vocab_size(const moksha_context_t* ctx) {
    return ctx ? ctx->impl.vocab_size() : 0u;
}

int32_t moksha_bos_token(const moksha_context_t* ctx) {
    return ctx ? ctx->impl.bos_token() : 1;
}

int32_t moksha_eos_token(const moksha_context_t* ctx) {
    return ctx ? ctx->impl.eos_token() : 2;
}

int32_t moksha_tokenize(const moksha_context_t* ctx, const char* text, size_t text_len,
                        bool add_bos, int32_t* out_tokens, uint32_t max_tokens) {
    if (!ctx || !text) return MOKSHA_ERR_INVALID_ARG;
    return ctx->impl.tokenizer().encode(text, text_len, add_bos, out_tokens, max_tokens);
}

int32_t moksha_detokenize_one(const moksha_context_t* ctx, int32_t token_id,
                              char* out_buf, size_t buf_cap) {
    if (!ctx) return MOKSHA_ERR_INVALID_ARG;
    return ctx->impl.tokenizer().decode_one(token_id, out_buf, buf_cap);
}

void moksha_reset_kv(moksha_context_t* ctx) {
    if (ctx) ctx->impl.reset_kv();
}

moksha_status_t moksha_prefill(moksha_context_t* ctx, const int32_t* tokens, uint32_t n_tokens,
                               float* out_logits) {
    if (!ctx) return MOKSHA_ERR_INVALID_ARG;
    return ctx->impl.prefill(tokens, n_tokens, out_logits);
}

moksha_status_t moksha_decode_step(moksha_context_t* ctx, int32_t token_id, float* out_logits) {
    if (!ctx) return MOKSHA_ERR_INVALID_ARG;
    return ctx->impl.decode_step(token_id, out_logits);
}

int32_t moksha_decode_speculative(moksha_context_t* ctx, int32_t input_token,
                                  const moksha_sample_params_t* sp,
                                  int32_t* out_accepted_tokens, uint32_t max_out) {
    if (!ctx) return MOKSHA_ERR_INVALID_ARG;
    return ctx->impl.decode_speculative(input_token, sp, out_accepted_tokens, max_out);
}

int32_t moksha_sample(moksha_context_t* ctx, const float* logits,
                      const moksha_sample_params_t* sp,
                      const int32_t* recent_tokens, uint32_t n_recent) {
    if (!ctx || !logits) return MOKSHA_ERR_INVALID_ARG;
    return ctx->impl.sample(logits, sp, recent_tokens, n_recent);
}

size_t moksha_export_route_trace(const moksha_context_t* ctx, uint8_t* out_buf, size_t cap) {
    return ctx ? ctx->impl.export_route_trace(out_buf, cap) : 0;
}

uint64_t moksha_trim_memory(moksha_context_t* ctx, uint64_t target_free_bytes) {
    return ctx ? ctx->impl.trim_memory(target_free_bytes) : 0ULL;
}

void moksha_get_stats(const moksha_context_t* ctx, moksha_stats_t* out_stats) {
    if (ctx) ctx->impl.get_stats(out_stats);
}

const char* moksha_status_string(moksha_status_t st) {
    switch (st) {
        case MOKSHA_OK:                   return "OK";
        case MOKSHA_ERR_INVALID_ARG:      return "Invalid argument";
        case MOKSHA_ERR_IO:               return "I/O failure";
        case MOKSHA_ERR_BAD_GGUF:         return "Corrupt or incomplete GGUF";
        case MOKSHA_ERR_UNSUPPORTED_ARCH: return "Unsupported model architecture";
        case MOKSHA_ERR_OUT_OF_MEMORY:    return "Out of static arena memory (Gate F0)";
        case MOKSHA_ERR_CONTRACT_FAIL:    return "Contract failure";
        default:                          return "Unknown error";
    }
}

} // extern "C"
