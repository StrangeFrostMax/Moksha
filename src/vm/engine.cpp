#include "src/vm/engine.h"
#include "src/pal/pal.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <new>

namespace moksha {

namespace {

float vec_l2_norm(const float* x, uint32_t n) noexcept {
    float sq = 0.0f;
    for (uint32_t i = 0; i < n; ++i) sq += x[i] * x[i];
    return std::sqrt(sq);
}

// Compute normalized target distribution p(x) under temperature/top_k/top_p/min_p/repeat_penalty
// into probs_out[0..n_vocab-1] for exact Leviathan et al. lossless speculative rejection sampling!
void build_target_probs(const float* logits, uint32_t n_vocab, const moksha_sample_params_t& sp,
                        const int32_t* recent_tokens, uint32_t n_recent,
                        CandToken* cands, float* probs_out) noexcept {
    std::memset(probs_out, 0, n_vocab * sizeof(float));
    for (uint32_t i = 0; i < n_vocab; ++i) {
        cands[i].id  = static_cast<int32_t>(i);
        cands[i].val = logits[i];
    }
    if (sp.repeat_penalty > 1.0001f && recent_tokens && n_recent > 0) {
        for (uint32_t r = 0; r < n_recent; ++r) {
            const int32_t tid = recent_tokens[r];
            if (tid >= 0 && static_cast<uint32_t>(tid) < n_vocab) {
                float& lv = cands[tid].val;
                lv = (lv > 0.0f) ? (lv / sp.repeat_penalty) : (lv * sp.repeat_penalty);
            }
        }
    }

    const float inv_t = 1.0f / (sp.temperature > 1e-5f ? sp.temperature : 1.0f);
    // Sort top candidates descending if top_k or top_p active
    uint32_t n_keep = n_vocab;
    if (sp.top_k > 0 && sp.top_k < n_keep) {
        for (uint32_t i = 0; i < sp.top_k; ++i) {
            uint32_t best = i;
            for (uint32_t j = i + 1; j < n_keep; ++j) {
                if (cands[j].val > cands[best].val) best = j;
            }
            const CandToken tmp = cands[i];
            cands[i]            = cands[best];
            cands[best]         = tmp;
        }
        n_keep = sp.top_k;
    }

    float max_l = cands[0].val;
    for (uint32_t i = 1; i < n_keep; ++i) {
        if (cands[i].val > max_l) max_l = cands[i].val;
    }
    double sum = 0.0;
    for (uint32_t i = 0; i < n_keep; ++i) {
        cands[i].val = std::exp((cands[i].val - max_l) * inv_t);
        sum += cands[i].val;
    }
    const float inv_sum = static_cast<float>(1.0 / (sum + 1e-12));
    float max_p = 0.0f;
    for (uint32_t i = 0; i < n_keep; ++i) {
        cands[i].val *= inv_sum;
        if (cands[i].val > max_p) max_p = cands[i].val;
    }

    if (sp.min_p > 0.0f && sp.min_p < 1.0f) {
        const float thr = sp.min_p * max_p;
        uint32_t dst = 0;
        for (uint32_t i = 0; i < n_keep; ++i) {
            if (cands[i].val >= thr || i == 0) cands[dst++] = cands[i];
        }
        n_keep = dst;
    }

    if (sp.top_p > 0.0f && sp.top_p < 1.0f && n_keep > 1) {
        // Sort descending to apply exact nucleus cutoff
        for (uint32_t i = 1; i < n_keep; ++i) {
            const CandToken cur = cands[i];
            int32_t j = static_cast<int32_t>(i) - 1;
            while (j >= 0 && cands[j].val < cur.val) {
                cands[j + 1] = cands[j];
                --j;
            }
            cands[j + 1] = cur;
        }
        float cum = 0.0f;
        for (uint32_t i = 0; i < n_keep; ++i) {
            cum += cands[i].val;
            if (cum >= sp.top_p) {
                n_keep = i + 1;
                break;
            }
        }
    }

    float z = 0.0f;
    for (uint32_t i = 0; i < n_keep; ++i) z += cands[i].val;
    const float inv_z = 1.0f / (z + 1e-12f);
    for (uint32_t i = 0; i < n_keep; ++i) {
        probs_out[cands[i].id] = cands[i].val * inv_z;
    }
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

    // Regime B (PAGED_ASYNC) strictly disables mmap() on the GGUF file (F-04 fix!):
    // backbone non-expert tensors load once into StaticArena while cold experts stream
    // strictly via O_DIRECT / io_uring without OS page-cache double-buffering!
    const bool use_mmap   = (cfg_.io_regime != MOKSHA_IO_PAGED_ASYNC);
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
    const size_t   k_vbyte  = kv_vec_bytes(cfg_.kv_mode, hp_.head_dim);
    const size_t   v_vbyte  = kv_vec_bytes(cfg_.kv_mode, hp_.eff_v_head_dim());
    const uint32_t ring_cap = max_seq;
    const size_t   kv_est   = static_cast<size_t>(hp_.n_layers) * ring_cap * hp_.n_kv_heads *
                              (k_vbyte + v_vbyte + sizeof(uint64_t));

    bool any_gdn = (hp_.gdn_layer_stride > 0);
    for (uint32_t l = 0; l < hp_.n_layers; ++l) {
        if (hp_.layer_is_gdn(l)) any_gdn = true;
    }
    const uint32_t conv_ch = (hp_.n_heads + hp_.n_kv_heads) * hp_.head_dim + hp_.n_kv_heads * hp_.eff_v_head_dim();
    const size_t   gdn_est = any_gdn
                                 ? (static_cast<size_t>(1 + KvCache::kMaxSpecSnapshots) * hp_.n_layers *
                                    (static_cast<size_t>(hp_.n_kv_heads) * hp_.head_dim * hp_.eff_v_head_dim() +
                                     static_cast<size_t>(conv_ch) * hp_.gdn_conv_kernel) *
                                    sizeof(float))
                                 : 0;

    const size_t min_req = kv_est + gdn_est + (4ULL << 20);

    // Resolve MOKSHA_IO_AUTO: if model + KV + scratch comfortably fits in available system RAM
    // (and neither .moksha.bp sidecar nor partial slot_fraction was requested), select zero-copy RESIDENT!
    moksha_io_regime_t eff_regime = cfg_.io_regime;
    if (eff_regime == MOKSHA_IO_AUTO) {
        const bool has_bp       = (cfg_.bitplane_sidecar_path && cfg_.bitplane_sidecar_path[0]);
        const bool partial_frac = (cfg_.expert_slot_fraction > 0.0f && cfg_.expert_slot_fraction < 0.999f);
        const uint64_t avail    = pal::system_avail_ram_bytes();
        const uint64_t res_need = gguf_.file().file_size + min_req + (64ULL << 20);
        if (!has_bp && !partial_frac && use_mmap &&
            ((cfg_.ram_budget_bytes == 0 && (avail == 0 || res_need <= (avail * 3) / 4)) ||
             (cfg_.ram_budget_bytes >= res_need))) {
            eff_regime = MOKSHA_IO_RESIDENT;
        }
    }

    // Accurate StaticArena sizing: in zero-copy RESIDENT (without sidecar), P-slots are NOT allocated;
    // in PAGED_ASYNC, size arena to backbone + slot_fraction * expert_bytes + working buffers!
    size_t backbone_est = use_mmap ? (16ULL << 20) : static_cast<size_t>(gguf_.file().file_size);
    size_t moe_est      = 0;
    if (hp_.is_moe()) {
        if (!use_mmap || (cfg_.bitplane_sidecar_path && cfg_.bitplane_sidecar_path[0]) ||
            eff_regime != MOKSHA_IO_RESIDENT) {
            moe_est = static_cast<size_t>(gguf_.file().file_size + (48ULL << 20));
        } else {
            moe_est = (32ULL << 20);
        }
    }

    const size_t auto_cap  = min_req + (64ULL << 20) + backbone_est + moe_est;
    const size_t arena_cap = (cfg_.ram_budget_bytes > 0) ? static_cast<size_t>(cfg_.ram_budget_bytes) : auto_cap;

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

    if (!kv_.init(hp_, max_seq, cfg_.kv_mode, arena_, cfg_.kv_sparse_top_m)) {
        return MOKSHA_ERR_OUT_OF_MEMORY;
    }
    if (!ard_.init(hp_.n_layers, cfg_.ard_mode, cfg_.ard_budget_eps, arena_)) {
        return MOKSHA_ERR_OUT_OF_MEMORY;
    }

    if (hp_.is_moe()) {
        if (!expert_idx_.init(gguf_, hp_, arena_)) {
            return MOKSHA_ERR_BAD_GGUF;
        }
        if (cfg_.bitplane_sidecar_path && cfg_.bitplane_sidecar_path[0]) {
            if (!expert_idx_.attach_sidecar(cfg_.bitplane_sidecar_path, try_direct,
                                            gguf_.model_hash(), gguf_.quant_hash())) {
                std::snprintf(last_err_, sizeof(last_err_), "Invalid or mismatched .moksha.bp sidecar: %s",
                              cfg_.bitplane_sidecar_path);
                return MOKSHA_ERR_IO;
            }
        }
        const uint32_t n_log = cfg_.n_logical_experts ? cfg_.n_logical_experts : (hp_.n_experts_used * 2);
        if (!logical_cache_.init(hp_, n_log, cfg_.routing_beta, arena_)) {
            return MOKSHA_ERR_OUT_OF_MEMORY;
        }
        const uint32_t io_t = cfg_.n_io_threads ? cfg_.n_io_threads : 2u;
        if (!physical_store_.init(gguf_, hp_, expert_idx_, eff_regime,
                                  cfg_.expert_slot_fraction, io_t, arena_,
                                  cfg_.bitplane_tail_threshold)) {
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
        if (!moe_ws_.exp_mid || !moe_ws_.exp_down || !moe_ws_.x_q80) {
            return MOKSHA_ERR_OUT_OF_MEMORY;
        }
    }

    const uint32_t vd      = hp_.eff_v_head_dim();
    const uint32_t q_dim   = hp_.n_heads * hp_.head_dim;
    const uint32_t k_dim   = hp_.n_kv_heads * hp_.head_dim;
    const uint32_t v_dim   = hp_.n_kv_heads * vd;
    const uint32_t ao_dim  = hp_.n_heads * vd;
    const uint32_t max_ff  = (hp_.n_ff > hp_.n_ff_exp) ? hp_.n_ff : hp_.n_ff_exp;
    uint32_t       max_act = hp_.d_model;
    for (uint32_t x : {max_ff, q_dim, ao_dim, hp_.q_lora_rank, hp_.kv_lora_rank + hp_.qk_rope_head_dim}) {
        if (x > max_act) max_act = x;
    }

    h_cur_        = arena_.alloc_array<float>(hp_.d_model);
    h_norm_       = arena_.alloc_array<float>(hp_.d_model);
    q_buf_        = arena_.alloc_array<float>(q_dim);
    k_buf_        = arena_.alloc_array<float>(k_dim);
    v_buf_        = arena_.alloc_array<float>(v_dim);
    z_gate_buf_   = arena_.alloc_array<float>(ao_dim);
    mla_latent_   = arena_.alloc_array<float>((hp_.q_lora_rank > hp_.kv_lora_rank ? hp_.q_lora_rank : hp_.kv_lora_rank) + hp_.qk_rope_head_dim + 64);
    mla_kv_up_    = arena_.alloc_array<float>(static_cast<size_t>(hp_.n_kv_heads) * (hp_.qk_nope_head_dim + vd) + 64);
    gdn_conv_buf_ = arena_.alloc_array<float>(q_dim + k_dim + v_dim + ao_dim + 64);
    attn_out_     = arena_.alloc_array<float>(ao_dim > q_dim ? ao_dim : q_dim);
    proj_out_     = arena_.alloc_array<float>(hp_.d_model);
    ffn_gate_     = arena_.alloc_array<float>(max_ff ? max_ff : hp_.d_model);
    ffn_up_       = arena_.alloc_array<float>(max_ff ? max_ff : hp_.d_model);
    ffn_out_      = arena_.alloc_array<float>(hp_.d_model);
    router_lgt_   = arena_.alloc_array<float>(
        static_cast<size_t>(kPrefillChunk) *
        ((hp_.n_experts + hp_.n_null_experts) ? (hp_.n_experts + hp_.n_null_experts) : 16));
    logits_buf_   = arena_.alloc_array<float>(hp_.n_vocab);
    act_q8k_      = arena_.alloc_array<block_q8_K>((max_act + QK_K - 1) / QK_K + 2);
    act_q80_      = arena_.alloc_array<block_q8_0>((max_act + QK8_0 - 1) / QK8_0 + 2);
    sample_cands_ = arena_.alloc_array<CandToken>(hp_.n_vocab);

    pf_h_         = arena_.alloc_array<float>(static_cast<size_t>(kPrefillChunk) * hp_.d_model);
    pf_ffn_in_    = arena_.alloc_array<float>(static_cast<size_t>(kPrefillChunk) * hp_.d_model);
    pf_ffn_out_   = arena_.alloc_array<float>(static_cast<size_t>(kPrefillChunk) * hp_.d_model);
    spec_h_norm_  = arena_.alloc_array<float>(static_cast<size_t>(kMaxSpecBatch) * hp_.d_model);
    spec_logits_  = arena_.alloc_array<float>(static_cast<size_t>(kMaxSpecBatch) * hp_.n_vocab);
    pf_routes_    = arena_.alloc_array<SelectedExpert>(static_cast<size_t>(kPrefillChunk) *
                                                       (hp_.n_experts_used ? hp_.n_experts_used : 1));

    tok_hist_cap_ = max_seq;
    tok_hist_     = arena_.alloc_array<int32_t>(tok_hist_cap_);

    route_cap_    = hp_.is_moe() ? (static_cast<size_t>(max_seq) * hp_.n_layers * hp_.n_experts_used) : 64;
    route_trace_  = arena_.alloc_array<uint16_t>(route_cap_);

    if (!h_cur_ || !logits_buf_ || !act_q8k_ || !act_q80_ || !sample_cands_ || !pf_h_ ||
        !spec_h_norm_ || !spec_logits_ || !tok_hist_ || !route_trace_) {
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
    expert_idx_.close_sidecar();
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

void MokshaEngine::execute_layer_attention(const LayerBindings& lb, uint32_t seq_pos,
                                           const float* h_in, float* out_proj) noexcept {
    const uint32_t kd     = hp_.head_dim;
    const uint32_t vd     = hp_.eff_v_head_dim();
    const uint32_t q_dim  = hp_.n_heads * kd;
    const uint32_t k_dim  = hp_.n_kv_heads * kd;
    const uint32_t v_dim  = hp_.n_kv_heads * vd;
    const uint32_t ao_dim = hp_.n_heads * vd;

    kernels_.rmsnorm(h_norm_, h_in, lb.attn_norm_f32, hp_.d_model, hp_.rms_eps);
    if (hp_.d_model % QK_K == 0) kernels_.quantize_q8_K(h_norm_, act_q8k_, hp_.d_model, nullptr, nullptr);
    if (hp_.d_model % QK8_0 == 0) kernels_.quantize_q8_0(h_norm_, act_q80_, hp_.d_model, nullptr);

    if (lb.is_mla) {
        // ====================================================================
        // DeepSeek V2/V3/V4/V4.1 & Kimi-K2 Multi-Head Latent Attention (MLA)
        // ====================================================================
        if (hp_.q_lora_rank > 0) {
            parallel_gemv(lb.wq_a, h_norm_, act_q8k_, act_q80_, mla_latent_);
            if (lb.q_a_norm_f32) {
                kernels_.rmsnorm(mla_latent_, mla_latent_, lb.q_a_norm_f32, hp_.q_lora_rank, hp_.rms_eps);
            }
            if (hp_.q_lora_rank % QK_K == 0) kernels_.quantize_q8_K(mla_latent_, act_q8k_, hp_.q_lora_rank, nullptr, nullptr);
            if (hp_.q_lora_rank % QK8_0 == 0) kernels_.quantize_q8_0(mla_latent_, act_q80_, hp_.q_lora_rank, nullptr);
            parallel_gemv(lb.wq_b, mla_latent_, act_q8k_, act_q80_, q_buf_);

            // Restore quantized h_norm_ for wkv_a_mqa!
            if (hp_.d_model % QK_K == 0) kernels_.quantize_q8_K(h_norm_, act_q8k_, hp_.d_model, nullptr, nullptr);
            if (hp_.d_model % QK8_0 == 0) kernels_.quantize_q8_0(h_norm_, act_q80_, hp_.d_model, nullptr);
        } else {
            parallel_gemv(lb.wq, h_norm_, act_q8k_, act_q80_, q_buf_);
        }

        // Joint KV latent compression: [c_kv (kv_lora_rank), k_pe_shared (qk_rope_head_dim)]
        parallel_gemv(lb.wkv_a_mqa, h_norm_, act_q8k_, act_q80_, mla_latent_);
        float* c_kv        = mla_latent_;
        float* k_pe_shared = mla_latent_ + hp_.kv_lora_rank;

        if (lb.kv_a_norm_f32) {
            kernels_.rmsnorm(c_kv, c_kv, lb.kv_a_norm_f32, hp_.kv_lora_rank, hp_.rms_eps);
        }
        if (lb.use_rope && hp_.qk_rope_head_dim > 0) {
            // Apply decoupled RoPE to the shared key RoPE tail and to each query head's RoPE tail!
            kernels_.rope_inplace(k_pe_shared, 1, hp_.qk_rope_head_dim, hp_.qk_rope_head_dim,
                                  seq_pos, hp_.rope_freq_base, hp_.rope_neox);
            for (uint32_t h = 0; h < hp_.n_heads; ++h) {
                float* q_rope = q_buf_ + static_cast<size_t>(h) * kd + hp_.qk_nope_head_dim;
                kernels_.rope_inplace(q_rope, 1, hp_.qk_rope_head_dim, hp_.qk_rope_head_dim,
                                      seq_pos, hp_.rope_freq_base, hp_.rope_neox);
            }
        }

        // Up-project c_kv -> [n_kv_heads, (qk_nope_head_dim + v_head_dim)]
        if (hp_.kv_lora_rank % QK_K == 0) kernels_.quantize_q8_K(c_kv, act_q8k_, hp_.kv_lora_rank, nullptr, nullptr);
        if (hp_.kv_lora_rank % QK8_0 == 0) kernels_.quantize_q8_0(c_kv, act_q80_, hp_.kv_lora_rank, nullptr);
        parallel_gemv(lb.wkv_b, c_kv, act_q8k_, act_q80_, mla_kv_up_);

        const uint32_t kv_up_stride = hp_.qk_nope_head_dim + vd;
        for (uint32_t kh = 0; kh < hp_.n_kv_heads; ++kh) {
            const float* up_h = mla_kv_up_ + static_cast<size_t>(kh) * kv_up_stride;
            float*       kh_d = k_buf_ + static_cast<size_t>(kh) * kd;
            float*       vh_d = v_buf_ + static_cast<size_t>(kh) * vd;
            std::memcpy(kh_d, up_h, hp_.qk_nope_head_dim * sizeof(float));
            std::memcpy(kh_d + hp_.qk_nope_head_dim, k_pe_shared, hp_.qk_rope_head_dim * sizeof(float));
            std::memcpy(vh_d, up_h + hp_.qk_nope_head_dim, vd * sizeof(float));
        }

        kv_.store_kv(lb.layer_idx, seq_pos, k_buf_, v_buf_);
        kv_.attention_decode(lb.layer_idx, seq_pos, kernels_, pool_, q_buf_, attn_out_);
    } else if (lb.is_gdn) {
        // ====================================================================
        // Qwen 3.8 Flash / Qwen3-Next / MiniMax Gated DeltaNet (GDN)
        // ====================================================================
        const float* z_ptr = nullptr;
        if (lb.ssm_in.ptr) {
            parallel_gemv(lb.ssm_in, h_norm_, act_q8k_, act_q80_, gdn_conv_buf_);
            std::memcpy(q_buf_, gdn_conv_buf_, q_dim * sizeof(float));
            std::memcpy(k_buf_, gdn_conv_buf_ + q_dim, k_dim * sizeof(float));
            std::memcpy(v_buf_, gdn_conv_buf_ + q_dim + k_dim, v_dim * sizeof(float));
            if (lb.ssm_in.rows >= q_dim + k_dim + v_dim + ao_dim) {
                std::memcpy(z_gate_buf_, gdn_conv_buf_ + q_dim + k_dim + v_dim, ao_dim * sizeof(float));
                z_ptr = z_gate_buf_;
            }
        } else {
            parallel_gemv(lb.wq, h_norm_, act_q8k_, act_q80_, q_buf_);
            parallel_gemv(lb.wk, h_norm_, act_q8k_, act_q80_, k_buf_);
            parallel_gemv(lb.wv, h_norm_, act_q8k_, act_q80_, v_buf_);
            if (lb.attn_gate.ptr) {
                parallel_gemv(lb.attn_gate, h_norm_, act_q8k_, act_q80_, z_gate_buf_);
                z_ptr = z_gate_buf_;
            }
        }

        // Optional causal depthwise short conv1d + SiLU across [q, k, v]
        if (lb.ssm_conv1d_w_f32) {
            const uint32_t conv_ch = q_dim + k_dim + v_dim;
            std::memcpy(gdn_conv_buf_, q_buf_, q_dim * sizeof(float));
            std::memcpy(gdn_conv_buf_ + q_dim, k_buf_, k_dim * sizeof(float));
            std::memcpy(gdn_conv_buf_ + q_dim + k_dim, v_buf_, v_dim * sizeof(float));
            kv_.gdn_conv1d_silu_inplace(lb.layer_idx, gdn_conv_buf_, conv_ch,
                                        lb.ssm_conv1d_w_f32, lb.ssm_conv1d_b_f32);
            std::memcpy(q_buf_, gdn_conv_buf_, q_dim * sizeof(float));
            std::memcpy(k_buf_, gdn_conv_buf_ + q_dim, k_dim * sizeof(float));
            std::memcpy(v_buf_, gdn_conv_buf_ + q_dim + k_dim, v_dim * sizeof(float));
        }

        // Input-projected per-head decay alpha_t in (0,1) & write rate beta_t in (0,1)
        float alpha_h[128];
        float beta_h[128];
        const float* alpha_ptr = nullptr;
        const float* beta_ptr  = nullptr;

        if (lb.ssm_alpha.ptr && hp_.n_kv_heads <= 128) {
            kernels_.gemv_rows(lb.ssm_alpha.type, lb.ssm_alpha.ptr, h_norm_, act_q8k_, act_q80_,
                               alpha_h, hp_.n_kv_heads, hp_.d_model, 0ULL, false);
            for (uint32_t kh = 0; kh < hp_.n_kv_heads; ++kh) {
                const float raw_a = alpha_h[kh] + (lb.ssm_dt_bias_f32 ? lb.ssm_dt_bias_f32[kh] : 0.0f);
                if (lb.ssm_a_f32) {
                    // Exact Qwen3-Next / Qwen 3.8 Flash decay: exp(-exp(A_log) * softplus(a + dt_bias))
                    const float sp    = (raw_a > 20.0f) ? raw_a : std::log1p(std::exp(raw_a));
                    const float a_mag = std::exp(lb.ssm_a_f32[kh]);
                    alpha_h[kh]       = std::exp(-a_mag * sp);
                } else {
                    alpha_h[kh] = 1.0f / (1.0f + std::exp(-raw_a));
                }
            }
            alpha_ptr = alpha_h;
        }
        if (lb.ssm_beta.ptr && hp_.n_kv_heads <= 128) {
            kernels_.gemv_rows(lb.ssm_beta.type, lb.ssm_beta.ptr, h_norm_, act_q8k_, act_q80_,
                               beta_h, hp_.n_kv_heads, hp_.d_model, 0ULL, false);
            for (uint32_t kh = 0; kh < hp_.n_kv_heads; ++kh) {
                beta_h[kh] = 1.0f / (1.0f + std::exp(-beta_h[kh]));
            }
            beta_ptr = beta_h;
        }

        const bool use_q_l2 = (lb.ssm_alpha.ptr != nullptr || lb.ssm_conv1d_w_f32 != nullptr);
        kv_.gdn_step_and_query(lb.layer_idx, q_buf_, k_buf_, v_buf_,
                               alpha_ptr, beta_ptr, 0.92f, z_ptr, lb.ssm_norm_f32,
                               use_q_l2, attn_out_);
    } else {
        // ====================================================================
        // Full / SWA / iRoPE / Partial-RoPE / QK-Norm Attention
        // ====================================================================
        parallel_gemv(lb.wq, h_norm_, act_q8k_, act_q80_, q_buf_);
        parallel_gemv(lb.wk, h_norm_, act_q8k_, act_q80_, k_buf_);
        parallel_gemv(lb.wv, h_norm_, act_q8k_, act_q80_, v_buf_);
        if (lb.q_bias_f32) {
            for (uint32_t i = 0; i < q_dim; ++i) q_buf_[i] += lb.q_bias_f32[i];
        }
        if (lb.k_bias_f32) {
            for (uint32_t i = 0; i < k_dim; ++i) k_buf_[i] += lb.k_bias_f32[i];
        }
        if (lb.v_bias_f32) {
            for (uint32_t i = 0; i < v_dim; ++i) v_buf_[i] += lb.v_bias_f32[i];
        }

        if (lb.q_norm_f32) {
            for (uint32_t h = 0; h < hp_.n_heads; ++h) {
                float* qh = q_buf_ + static_cast<size_t>(h) * kd;
                kernels_.rmsnorm(qh, qh, lb.q_norm_f32, kd, hp_.rms_eps);
            }
        }
        if (lb.k_norm_f32) {
            for (uint32_t kh = 0; kh < hp_.n_kv_heads; ++kh) {
                float* kptr = k_buf_ + static_cast<size_t>(kh) * kd;
                kernels_.rmsnorm(kptr, kptr, lb.k_norm_f32, kd, hp_.rms_eps);
            }
        }
        if (lb.use_rope) {
            kernels_.rope_inplace(q_buf_, hp_.n_heads, kd, hp_.rope_dim,
                                  seq_pos, hp_.rope_freq_base, hp_.rope_neox);
            kernels_.rope_inplace(k_buf_, hp_.n_kv_heads, kd, hp_.rope_dim,
                                  seq_pos, hp_.rope_freq_base, hp_.rope_neox);
        }

        kv_.store_kv(lb.layer_idx, seq_pos, k_buf_, v_buf_);
        kv_.attention_decode(lb.layer_idx, seq_pos, kernels_, pool_, q_buf_, attn_out_);
    }

    if (ao_dim % QK_K == 0) kernels_.quantize_q8_K(attn_out_, act_q8k_, ao_dim, nullptr, nullptr);
    if (ao_dim % QK8_0 == 0) kernels_.quantize_q8_0(attn_out_, act_q80_, ao_dim, nullptr);
    parallel_gemv(lb.wo, attn_out_, act_q8k_, act_q80_, out_proj);
    if (lb.o_bias_f32) {
        for (uint32_t i = 0; i < hp_.d_model; ++i) out_proj[i] += lb.o_bias_f32[i];
    }
}

void MokshaEngine::execute_dense_ffn(uint32_t layer, uint32_t seq_pos, bool is_prefill,
                                     const LayerBindings& lb, const float* x_norm,
                                     float h_mid_l2, float* ffn_out) noexcept {
    const uint32_t n_ff = lb.w_up.rows;
    if (hp_.d_model % QK_K == 0) kernels_.quantize_q8_K(x_norm, act_q8k_, hp_.d_model, nullptr, nullptr);
    if (hp_.d_model % QK8_0 == 0) kernels_.quantize_q8_0(x_norm, act_q80_, hp_.d_model, nullptr);

    // ARD v0.2 §14.2: During prefill, execute full dense FFN (lossless Track A exact-zero only)
    // so cached prompt KV states are never contaminated by lossy Track B/C omission!
    const moksha_ard_mode_t eff_ard = is_prefill
                                          ? ((ard_.mode() == MOKSHA_ARD_OFF) ? MOKSHA_ARD_OFF : MOKSHA_ARD_EXACT_ZERO)
                                          : ard_.mode();

    const uint32_t n_panels = n_ff / 256;
    uint32_t audited_p      = 0xFFFFFFFFu;
    float    audit_q        = 1.0f;
    float    raw_rho[64]    = {};

    uint64_t active_mask = 0xFFFFFFFFFFFFFFFFULL;
    if (eff_ard == MOKSHA_ARD_STATEFUL_UCB && n_panels > 0 && n_panels <= 64) {
        active_mask = ard_.screen_panels_pre_ffn(layer, seq_pos, gen_steps_, kernels_, lb.ard_meta,
                                                 x_norm, act_q80_, h_mid_l2, &audited_p, &audit_q, raw_rho);
        stats_.ard_panels_total += n_panels;
        for (uint32_t p = 0; p < n_panels; ++p) {
            if (!((active_mask >> p) & 1ULL)) stats_.ard_panels_omitted++;
        }
    }

    const ActKind act = lb.w_gate.ptr ? hp_.act_kind : ActKind::RELU2;

    if (eff_ard == MOKSHA_ARD_STATELESS_GATE && lb.w_gate.ptr && n_panels > 0 && n_panels <= 64) {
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
    } else if (eff_ard == MOKSHA_ARD_STATEFUL_UCB && n_panels > 0 && n_panels <= 64 &&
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

    if (eff_ard == MOKSHA_ARD_CERT_FROBENIUS && n_panels > 0 && n_panels <= 64) {
        (void)ard_.apply_frobenius_certificate(lb.ard_meta, ffn_gate_, h_mid_l2,
                                               &stats_.ard_panels_total, &stats_.ard_panels_omitted);
    }

    uint64_t zero_mask = 0;
    if (n_ff % QK_K == 0) kernels_.quantize_q8_K(ffn_gate_, act_q8k_, n_ff, &zero_mask, nullptr);
    if (n_ff % QK8_0 == 0) kernels_.quantize_q8_0(ffn_gate_, act_q80_, n_ff, nullptr);

    const bool use_skip = (eff_ard != MOKSHA_ARD_OFF) && (n_ff % QK_K == 0) && (n_panels <= 64);
    if (eff_ard == MOKSHA_ARD_EXACT_ZERO && use_skip) {
        stats_.ard_panels_total += n_panels;
        for (uint32_t p = 0; p < n_panels; ++p) {
            stats_.ard_panels_omitted += ((zero_mask >> p) & 1ULL);
        }
    }

    parallel_gemv(lb.w_down, ffn_gate_, act_q8k_, act_q80_, ffn_out, use_skip ? zero_mask : 0ULL);

    if (eff_ard == MOKSHA_ARD_STATEFUL_UCB && n_panels > 0 && n_panels <= 64) {
        ard_.update_post_ffn(layer, lb.ard_meta, active_mask, audited_p, audit_q, raw_rho,
                             ffn_gate_, h_mid_l2);
    }
}

void MokshaEngine::execute_shared_expert(uint32_t layer, uint32_t seq_pos, bool is_prefill,
                                         const LayerBindings& lb, const float* x_norm,
                                         float h_mid_l2, float* accum_h) noexcept {
    if (!lb.w_up.ptr || !lb.w_down.ptr) return;
    execute_dense_ffn(layer, seq_pos, is_prefill, lb, x_norm, h_mid_l2, proj_out_);

    float scale = 1.0f;
    if (lb.w_shexp_gate_inp.ptr) {
        // Qwen 3.8 Flash / Qwen3-Next scalar sigmoid shared-expert gate!
        if (hp_.d_model % QK_K == 0) kernels_.quantize_q8_K(x_norm, act_q8k_, hp_.d_model, nullptr, nullptr);
        if (hp_.d_model % QK8_0 == 0) kernels_.quantize_q8_0(x_norm, act_q80_, hp_.d_model, nullptr);
        float g_raw = 0.0f;
        kernels_.gemv_rows(lb.w_shexp_gate_inp.type, lb.w_shexp_gate_inp.ptr,
                           x_norm, act_q8k_, act_q80_, &g_raw, 1, hp_.d_model, 0ULL, false);
        scale = 1.0f / (1.0f + std::exp(-g_raw));
    }

    for (uint32_t i = 0; i < hp_.d_model; ++i) {
        accum_h[i] += scale * proj_out_[i];
    }
}

void MokshaEngine::issue_fate_lookahead(uint32_t cur_layer, const float* h_cur_state,
                                        bool freeze_l) noexcept {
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
        route_trace_[route_len_++] = static_cast<uint16_t>(sel[i].expert_id & 0xFFFFu);
    }
}

void MokshaEngine::forward_single_token_internal(int32_t token, uint32_t seq_pos,
                                                 bool policy_votes, float* out_logits) noexcept {
    const uint32_t u_tok = (token >= 0 && static_cast<uint32_t>(token) < hp_.n_vocab)
                               ? static_cast<uint32_t>(token)
                               : 0u;
    const uint32_t n_router = hp_.n_experts + hp_.n_null_experts;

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
            execute_layer_attention(lb, seq_pos, h_cur_, proj_out_);
            for (uint32_t i = 0; i < hp_.d_model; ++i) h_cur_[i] += proj_out_[i];

            if (hp_.is_moe()) {
                issue_fate_lookahead(lb.layer_idx, h_cur_, !policy_votes);
            }
            continue;
        }

        if (inst.op == OpCode::LAYER_DENSE_FFN) {
            const LayerBindings& lb = bindings_.layers[inst.layer_idx];
            const float h_l2        = vec_l2_norm(h_cur_, hp_.d_model);
            kernels_.rmsnorm(h_norm_, h_cur_, lb.ffn_norm_f32, hp_.d_model, hp_.rms_eps);
            execute_dense_ffn(lb.layer_idx, seq_pos, /*is_prefill=*/!policy_votes, lb, h_norm_, h_l2, ffn_out_);
            for (uint32_t i = 0; i < hp_.d_model; ++i) h_cur_[i] += ffn_out_[i];
            continue;
        }

        if (inst.op == OpCode::LAYER_MOE_FFN) {
            const LayerBindings& lb = bindings_.layers[inst.layer_idx];
            const float h_l2        = vec_l2_norm(h_cur_, hp_.d_model);
            kernels_.rmsnorm(h_norm_, h_cur_, lb.ffn_norm_f32, hp_.d_model, hp_.rms_eps);

            if (hp_.d_model % QK_K == 0) kernels_.quantize_q8_K(h_norm_, act_q8k_, hp_.d_model, nullptr, nullptr);
            if (hp_.d_model % QK8_0 == 0) kernels_.quantize_q8_0(h_norm_, act_q80_, hp_.d_model, nullptr);

            kernels_.gemv_rows(lb.w_router.type, lb.w_router.ptr, h_norm_, act_q8k_, act_q80_,
                               router_lgt_, n_router, hp_.d_model, 0ULL, false);

            SelectedExpert selected[LogicalCache::kMaxTopK];
            (void)logical_cache_.route_and_update(lb.layer_idx, seq_pos, gen_steps_,
                                                  router_lgt_, lb.router_bias_f32,
                                                  selected, /*freeze_state=*/!policy_votes,
                                                  &stats_.logical_cache_hits, &stats_.logical_cache_lookups);
            record_route_trace(selected, hp_.n_experts_used);

            execute_shared_expert(lb.layer_idx, seq_pos, /*is_prefill=*/!policy_votes, lb, h_norm_, h_l2, h_cur_);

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

void MokshaEngine::forward_verify_batch_internal(const int32_t* tokens, uint32_t B,
                                                 uint32_t base_pos) noexcept {
    // True Batched (K+1)-Token Single-Pass Verification (F-01 fix!):
    // Processes [input_token, draft[0], ..., draft[K-1]] together layer-by-layer so
    // execute_moe_prefill_layer_major loads each active cold expert AT MOST ONCE across all B tokens!
    const size_t emb_rb     = ggml_row_bytes(bindings_.tok_embd.type, hp_.d_model);
    const uint32_t n_router = hp_.n_experts + hp_.n_null_experts;

    for (uint32_t b = 0; b < B; ++b) {
        const uint32_t u_tok = (tokens[b] >= 0 && static_cast<uint32_t>(tokens[b]) < hp_.n_vocab)
                                   ? static_cast<uint32_t>(tokens[b])
                                   : 0u;
        const void* row = static_cast<const uint8_t*>(bindings_.tok_embd.ptr) + static_cast<size_t>(u_tok) * emb_rb;
        kernels_.dequant_row(bindings_.tok_embd.type, row,
                             pf_h_ + static_cast<size_t>(b) * hp_.d_model, hp_.d_model);
    }

    for (uint32_t l = 0; l < hp_.n_layers; ++l) {
        const LayerBindings& lb = bindings_.layers[l];

        for (uint32_t b = 0; b < B; ++b) {
            float* hb = pf_h_ + static_cast<size_t>(b) * hp_.d_model;
            execute_layer_attention(lb, base_pos + b, hb, proj_out_);
            for (uint32_t i = 0; i < hp_.d_model; ++i) hb[i] += proj_out_[i];
            if (hp_.is_moe()) {
                issue_fate_lookahead(l, hb, /*freeze_l=*/false);
            }
        }

        if (!lb.is_moe) {
            for (uint32_t b = 0; b < B; ++b) {
                float* hb        = pf_h_ + static_cast<size_t>(b) * hp_.d_model;
                const float h_l2 = vec_l2_norm(hb, hp_.d_model);
                kernels_.rmsnorm(h_norm_, hb, lb.ffn_norm_f32, hp_.d_model, hp_.rms_eps);
                const uint32_t saved_gs = gen_steps_;
                gen_steps_ = saved_gs + b;
                execute_dense_ffn(l, base_pos + b, /*is_prefill=*/false, lb, h_norm_, h_l2, ffn_out_);
                gen_steps_ = saved_gs;
                for (uint32_t i = 0; i < hp_.d_model; ++i) hb[i] += ffn_out_[i];
            }
        } else {
            for (uint32_t b = 0; b < B; ++b) {
                float* hb        = pf_h_ + static_cast<size_t>(b) * hp_.d_model;
                float* x_in      = pf_ffn_in_ + static_cast<size_t>(b) * hp_.d_model;
                const float h_l2 = vec_l2_norm(hb, hp_.d_model);
                kernels_.rmsnorm(x_in, hb, lb.ffn_norm_f32, hp_.d_model, hp_.rms_eps);
                if (hp_.d_model % QK_K == 0) kernels_.quantize_q8_K(x_in, act_q8k_, hp_.d_model, nullptr, nullptr);
                if (hp_.d_model % QK8_0 == 0) kernels_.quantize_q8_0(x_in, act_q80_, hp_.d_model, nullptr);

                kernels_.gemv_rows(lb.w_router.type, lb.w_router.ptr, x_in, act_q8k_, act_q80_,
                                   router_lgt_, n_router, hp_.d_model, 0ULL, false);

                SelectedExpert* sel = pf_routes_ + static_cast<size_t>(b) * hp_.n_experts_used;
                (void)logical_cache_.route_and_update(l, base_pos + b, gen_steps_ + b,
                                                      router_lgt_, lb.router_bias_f32, sel,
                                                      /*freeze_state=*/false,
                                                      &stats_.logical_cache_hits, &stats_.logical_cache_lookups);
                record_route_trace(sel, hp_.n_experts_used);

                const uint32_t saved_gs = gen_steps_;
                gen_steps_ = saved_gs + b;
                execute_shared_expert(l, base_pos + b, /*is_prefill=*/false, lb, x_in, h_l2, hb);
                gen_steps_ = saved_gs;
            }

            // Single Layer-Major MoE sweep across all B = K+1 verify tokens!
            execute_moe_prefill_layer_major(
                l, B, hp_, kernels_, pool_, physical_store_, pf_routes_, pf_ffn_in_,
                moe_ws_, pf_h_, /*policy_votes=*/true, &stats_.physical_slot_hits,
                &stats_.physical_slot_misses, &stats_.cold_bytes_read, &stats_.io_stall_ms);
        }
    }

    for (uint32_t b = 0; b < B; ++b) {
        const float* hb  = pf_h_ + static_cast<size_t>(b) * hp_.d_model;
        float* hn_dst    = spec_h_norm_ + static_cast<size_t>(b) * hp_.d_model;
        float* lgt_dst   = spec_logits_ + static_cast<size_t>(b) * hp_.n_vocab;
        kernels_.rmsnorm(hn_dst, hb, bindings_.output_norm_f32, hp_.d_model, hp_.rms_eps);
        if (hp_.d_model % QK_K == 0) kernels_.quantize_q8_K(hn_dst, act_q8k_, hp_.d_model, nullptr, nullptr);
        if (hp_.d_model % QK8_0 == 0) kernels_.quantize_q8_0(hn_dst, act_q80_, hp_.d_model, nullptr);
        parallel_gemv(bindings_.output_lm_head, hn_dst, act_q8k_, act_q80_, lgt_dst);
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

    const uint64_t t0       = pal::monotonic_ns();
    const uint32_t n_router = hp_.n_experts + hp_.n_null_experts;
    uint32_t offset         = 0;

    while (offset < n_tokens) {
        const uint32_t B        = (n_tokens - offset > kPrefillChunk) ? kPrefillChunk : (n_tokens - offset);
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
                    execute_layer_attention(lb, base_pos + b, hb, proj_out_);
                    for (uint32_t i = 0; i < hp_.d_model; ++i) hb[i] += proj_out_[i];
                }

                if (!lb.is_moe) {
                    for (uint32_t b = 0; b < B; ++b) {
                        float* hb        = pf_h_ + static_cast<size_t>(b) * hp_.d_model;
                        const float h_l2 = vec_l2_norm(hb, hp_.d_model);
                        kernels_.rmsnorm(h_norm_, hb, lb.ffn_norm_f32, hp_.d_model, hp_.rms_eps);
                        execute_dense_ffn(l, base_pos + b, /*is_prefill=*/true, lb, h_norm_, h_l2, ffn_out_);
                        for (uint32_t i = 0; i < hp_.d_model; ++i) hb[i] += ffn_out_[i];
                    }
                } else {
                    float pf_h_l2[kPrefillChunk];
                    for (uint32_t b = 0; b < B; ++b) {
                        float* hb  = pf_h_ + static_cast<size_t>(b) * hp_.d_model;
                        float* x_in = pf_ffn_in_ + static_cast<size_t>(b) * hp_.d_model;
                        pf_h_l2[b]  = vec_l2_norm(hb, hp_.d_model);
                        kernels_.rmsnorm(x_in, hb, lb.ffn_norm_f32, hp_.d_model, hp_.rms_eps);
                    }

                    // Offload batched FP32 router GEMM [B x n_router] to zero-copy Vulkan 1.3 UMA if above COPE N*!
                    const bool uma_routed =
                        (lb.w_router.type == GgmlType::F32) &&
                        should_offload_batch_to_uma(vk_ctx_, B) &&
                        dispatch_uma_prefill_f32_gemm(
                            &vk_ctx_, static_cast<const float*>(lb.w_router.ptr),
                            pf_ffn_in_, router_lgt_, n_router, B, hp_.d_model, &pool_);

                    for (uint32_t b = 0; b < B; ++b) {
                        float* hb    = pf_h_ + static_cast<size_t>(b) * hp_.d_model;
                        float* x_in  = pf_ffn_in_ + static_cast<size_t>(b) * hp_.d_model;
                        float* r_lgt = router_lgt_ + static_cast<size_t>(b) * n_router;

                        if (!uma_routed) {
                            if (hp_.d_model % QK_K == 0) kernels_.quantize_q8_K(x_in, act_q8k_, hp_.d_model, nullptr, nullptr);
                            if (hp_.d_model % QK8_0 == 0) kernels_.quantize_q8_0(x_in, act_q80_, hp_.d_model, nullptr);
                            kernels_.gemv_rows(lb.w_router.type, lb.w_router.ptr, x_in, act_q8k_, act_q80_,
                                               r_lgt, n_router, hp_.d_model, 0ULL, false);
                        }

                        SelectedExpert* sel = pf_routes_ + static_cast<size_t>(b) * hp_.n_experts_used;
                        (void)logical_cache_.route_and_update(l, base_pos + b, 0,
                                                              r_lgt, lb.router_bias_f32, sel,
                                                              /*freeze_state=*/true, nullptr, nullptr);
                        record_route_trace(sel, hp_.n_experts_used);

                        execute_shared_expert(l, base_pos + b, /*is_prefill=*/true, lb, x_in, pf_h_l2[b], hb);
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
    if (max_k > kMaxSpecBatch - 1) max_k = kMaxSpecBatch - 1;

    // 1. Native Multi-Token Prediction (MTP) Head (uses scratch proj_out_ & ffn_out_, preserves h_norm_!)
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

int32_t MokshaEngine::decode_speculative(int32_t input_token, const moksha_sample_params_t* sp_in,
                                         int32_t* out_accepted_tokens, uint32_t max_out) noexcept {
    if (!out_accepted_tokens || max_out == 0) return MOKSHA_ERR_INVALID_ARG;
    if (kv_.seq_len() >= kv_.max_seq_len()) return MOKSHA_ERR_OUT_OF_MEMORY;

    moksha_sample_params_t sp;
    if (sp_in) sp = *sp_in;
    else moksha_default_sample_params(&sp);
    if (!rng_seeded_ && sp.rng_seed != 0) {
        sample_rng_ = SplitMix64(sp.rng_seed);
        rng_seeded_ = true;
    }

    uint32_t k_cap = cfg_.max_draft_tokens ? cfg_.max_draft_tokens : 4u;
    if (k_cap + 1 > max_out) k_cap = max_out - 1;
    if (k_cap > kMaxSpecBatch - 1) k_cap = kMaxSpecBatch - 1;
    if (hp_.is_moe() && !physical_store_.is_zero_copy_resident() && k_cap > 3) {
        k_cap = 3; // SpecFit MoE paging cap
    }
    const uint32_t rem_ctx = kv_.max_seq_len() - kv_.seq_len();
    if (k_cap + 1 > rem_ctx) k_cap = rem_ctx - 1;

    const uint64_t t0 = pal::monotonic_ns();
    int32_t draft[kMaxSpecBatch];
    const uint32_t n_draft = (cfg_.enable_speculative && k_cap > 0)
                                 ? draft_tokens(input_token, k_cap, draft)
                                 : 0u;

    const uint32_t base_pos = kv_.seq_len();
    stats_.spec_verify_steps++;

    if (n_draft == 0) {
        forward_single_token_internal(input_token, base_pos, /*policy_votes=*/true, logits_buf_);
        kv_.advance_pos(1);
        record_token_history(input_token);
        gen_steps_++;

        const int32_t target_tok = sample(logits_buf_, &sp, tok_hist_, tok_hist_len_);
        if (cfg_.drafter_log_dir && !cfg_.session_no_log) {
            drafter_cap_.record_verified_step(seq_id_, base_pos, input_token, target_tok, h_norm_,
                                              logits_buf_, hp_.n_vocab, false, -1, false);
        }
        out_accepted_tokens[0] = target_tok;
        stats_.decode_tokens  += 1;
        stats_.decode_ms      += static_cast<double>(pal::monotonic_ns() - t0) * 1e-6;
        return 1;
    }

    // ------------------------------------------------------------------------
    // Transactional Checkpoint + Batched (n_draft + 1) Layer-Major Verification
    // ------------------------------------------------------------------------
    (void)kv_.checkpoint_state(0);
    logical_cache_.save_snapshot();
    ard_.save_snapshot();
    const size_t saved_route_len = route_len_;

    int32_t batch_toks[kMaxSpecBatch];
    batch_toks[0] = input_token;
    for (uint32_t i = 0; i < n_draft; ++i) batch_toks[i + 1] = draft[i];
    const uint32_t B = n_draft + 1;

    // Single-pass Layer-Major verification across all B tokens (1 SSD load per expert!)
    forward_verify_batch_internal(batch_toks, B, base_pos);

    uint32_t accepted       = 0;
    uint32_t accepted_draft = 0;
    bool     rejected_any   = false;
    int32_t  bonus_or_corr  = 0;

    for (uint32_t i = 0; i < n_draft; ++i) {
        const float* lgt_i   = spec_logits_ + static_cast<size_t>(i) * hp_.n_vocab;
        const float* hn_i    = spec_h_norm_ + static_cast<size_t>(i) * hp_.d_model;
        const int32_t cond_t = batch_toks[i];
        const int32_t d_tok  = draft[i];

        record_token_history(cond_t);

        bool accept_this = false;
        int32_t replacement_tok = d_tok;

        if (sp.temperature <= 1e-5f) {
            // Exact greedy verification
            const int32_t greedy_t = sample_greedy_argmax(lgt_i, hp_.n_vocab);
            accept_this     = (d_tok == greedy_t);
            replacement_tok = greedy_t;
        } else {
            // Exact Leviathan et al. lossless speculative rejection sampling for deterministic drafter q(x)=1[x==d_tok]:
            //   1. Accept d_tok with probability p_target(d_tok)
            //   2. On rejection, sample strictly from residual max(0, p_target(x) - q(x)) = p_target(x) * 1[x != d_tok]!
            build_target_probs(lgt_i, hp_.n_vocab, sp, tok_hist_, tok_hist_len_, sample_cands_, logits_buf_);
            const float p_draft = (d_tok >= 0 && static_cast<uint32_t>(d_tok) < hp_.n_vocab)
                                      ? logits_buf_[d_tok]
                                      : 0.0f;
            const float u = sample_rng_.next_f32_01();
            if (u < p_draft) {
                accept_this     = true;
                replacement_tok = d_tok;
            } else {
                accept_this = false;
                if (d_tok >= 0 && static_cast<uint32_t>(d_tok) < hp_.n_vocab) {
                    logits_buf_[d_tok] = 0.0f;
                }
                float rem_sum = 0.0f;
                for (uint32_t v = 0; v < hp_.n_vocab; ++v) rem_sum += logits_buf_[v];
                if (rem_sum <= 1e-12f) {
                    replacement_tok = sample_greedy_argmax(lgt_i, hp_.n_vocab);
                } else {
                    float draw = sample_rng_.next_f32_01() * rem_sum;
                    replacement_tok = 0;
                    for (uint32_t v = 0; v < hp_.n_vocab; ++v) {
                        draw -= logits_buf_[v];
                        if (draw <= 0.0f) {
                            replacement_tok = static_cast<int32_t>(v);
                            break;
                        }
                    }
                }
            }
        }

        if (!accept_this) {
            if (cfg_.drafter_log_dir && !cfg_.session_no_log) {
                drafter_cap_.record_verified_step(seq_id_, base_pos + i, cond_t, replacement_tok,
                                                  hn_i, lgt_i, hp_.n_vocab, true, d_tok, false);
            }
            out_accepted_tokens[accepted++] = replacement_tok;
            bonus_or_corr                   = replacement_tok;
            rejected_any                    = true;
            break;
        }

        if (cfg_.drafter_log_dir && !cfg_.session_no_log) {
            drafter_cap_.record_verified_step(seq_id_, base_pos + i, cond_t, d_tok,
                                              hn_i, lgt_i, hp_.n_vocab, false, -1, false);
        }
        out_accepted_tokens[accepted++] = d_tok;
        accepted_draft++;
        stats_.spec_accepted_tokens++;
    }

    const uint32_t valid_steps = accepted_draft + 1; // Positions [base_pos .. base_pos + accepted_draft]

    if (!rejected_any) {
        // All n_draft tokens accepted! Emit bonus token from position base_pos + n_draft!
        record_token_history(batch_toks[n_draft]);
        const float* lgt_last = spec_logits_ + static_cast<size_t>(n_draft) * hp_.n_vocab;
        const float* hn_last  = spec_h_norm_ + static_cast<size_t>(n_draft) * hp_.d_model;
        std::memcpy(h_norm_, hn_last, hp_.d_model * sizeof(float));
        std::memcpy(logits_buf_, lgt_last, hp_.n_vocab * sizeof(float));
        bonus_or_corr = sample(logits_buf_, &sp, tok_hist_, tok_hist_len_);
        if (accepted < max_out) {
            if (cfg_.drafter_log_dir && !cfg_.session_no_log) {
                drafter_cap_.record_verified_step(seq_id_, base_pos + n_draft, batch_toks[n_draft],
                                                  bonus_or_corr, hn_last, lgt_last, hp_.n_vocab,
                                                  false, -1, false);
            }
            out_accepted_tokens[accepted++] = bonus_or_corr;
        }
        kv_.advance_pos(B);
        gen_steps_ += B;
    } else {
        // At least one draft token was rejected: roll back rejected tail [base_pos + valid_steps .. base_pos + B - 1]!
        // All experts needed for valid_steps are ALREADY HOT in PhysicalStore RAM (0 extra SSD reads!).
        bool has_recurrent_or_stateful = false;
        for (uint32_t l = 0; l < hp_.n_layers; ++l) {
            if (hp_.layer_is_gdn(l)) has_recurrent_or_stateful = true;
        }
        if (hp_.is_moe() || ard_.mode() == MOKSHA_ARD_STATEFUL_UCB) {
            has_recurrent_or_stateful = true;
        }

        if (!has_recurrent_or_stateful) {
            // Pure Transformer KV cache: O(1) cursor rollback + restore h_norm_ of last valid step!
            (void)kv_.rollback_to(base_pos + valid_steps, -1);
            std::memcpy(h_norm_, spec_h_norm_ + static_cast<size_t>(accepted_draft) * hp_.d_model,
                        hp_.d_model * sizeof(float));
            gen_steps_ += valid_steps;
        } else {
            // Exact state rollback + fast in-RAM prefix replay for GDN / PSR LogicalCache L / ARD Track C
            // Guarantees 0-BYTE LOGIT & ROUTE DIFF vs non-speculative execution!
            (void)kv_.rollback_to(base_pos, 0);
            logical_cache_.restore_snapshot();
            ard_.restore_snapshot();
            route_len_ = saved_route_len;

            for (uint32_t s = 0; s < valid_steps; ++s) {
                forward_single_token_internal(batch_toks[s], base_pos + s, /*policy_votes=*/true, nullptr);
                kv_.advance_pos(1);
                gen_steps_++;
            }
        }
    }

    (void)bonus_or_corr;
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
    *out_stats                           = stats_;
    out_stats->drafter_segments_logged   = drafter_cap_.segments_logged();
    out_stats->drafter_segments_dropped  = drafter_cap_.segments_dropped();
    out_stats->bitplane_plane0_reads     = physical_store_.plane0_reads();
    out_stats->bitplane_plane1_upgrades  = physical_store_.plane1_upgrades();
    out_stats->arena_bytes_used          = arena_.used();
    out_stats->arena_bytes_capacity      = arena_.capacity();
}

} // namespace moksha

// ============================================================================
// Public C99 / C++20 Embedding ABI Implementation (include/moksha.h)
// ============================================================================
extern "C" {

void moksha_default_config(moksha_config_t* cfg) {
    if (!cfg) return;
    std::memset(cfg, 0, sizeof(*cfg));
    cfg->ram_budget_bytes      = 0;
    cfg->max_seq_len           = 4096;
    cfg->n_compute_threads     = 0;
    cfg->n_io_threads          = 2;
    cfg->expert_slot_fraction  = 0.0f;
    cfg->n_logical_experts     = 0;
    cfg->routing_beta          = 0.0f;
    cfg->kv_mode               = MOKSHA_KV_ROTO4;
    cfg->io_regime             = MOKSHA_IO_AUTO;
    cfg->ard_mode              = MOKSHA_ARD_EXACT_ZERO;
    cfg->ard_budget_eps        = 0.015f;
    cfg->enable_speculative    = true;
    cfg->max_draft_tokens      = 4;
    cfg->enable_vulkan_uma     = false;
    cfg->drafter_log_dir       = nullptr;
    cfg->session_no_log        = false;
    cfg->telemetry_jsonl_path    = nullptr;
    cfg->bitplane_sidecar_path   = nullptr;
    cfg->bitplane_tail_threshold = 0.0f;
    cfg->kv_sparse_top_m         = 0;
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
