#ifndef MOKSHA_VM_ENGINE_H
#define MOKSHA_VM_ENGINE_H

#include "include/moksha.h"
#include "src/ard/ard_directory.h"
#include "src/core/arena.h"
#include "src/core/telemetry.h"
#include "src/core/threadpool.h"
#include "src/core/topology.h"
#include "src/gguf/arch_registry.h"
#include "src/gguf/gguf_reader.h"
#include "src/kernels/dispatch.h"
#include "src/kernels/vulkan/vk_loader.h"
#include "src/kv/kv_cache.h"
#include "src/moe/expert_index.h"
#include "src/moe/logical_cache.h"
#include "src/moe/moe_exec.h"
#include "src/moe/physical_store.h"
#include "src/moe/predictor.h"
#include "src/tokenizer/sampler.h"
#include "src/tokenizer/tokenizer.h"
#include "src/vm/bytecode.h"
#include "src/vm/drafter_capture.h"

namespace moksha {

class MokshaEngine {
public:
    MokshaEngine() noexcept = default;
    ~MokshaEngine() noexcept { close(); }

    MokshaEngine(const MokshaEngine&) = delete;
    MokshaEngine& operator=(const MokshaEngine&) = delete;

    moksha_status_t open(const char* gguf_path, const moksha_config_t* cfg) noexcept;
    void            close() noexcept;

    moksha_status_t prefill(const int32_t* tokens, uint32_t n_tokens, float* out_logits) noexcept;
    moksha_status_t decode_step(int32_t token_id, float* out_logits) noexcept;
    int32_t         decode_speculative(int32_t input_token, const moksha_sample_params_t* sp,
                                       int32_t* out_accepted_tokens, uint32_t max_out) noexcept;
    int32_t         sample(const float* logits, const moksha_sample_params_t* sp,
                           const int32_t* recent_tokens, uint32_t n_recent) noexcept;

    size_t          export_route_trace(uint8_t* out_buf, size_t cap) const noexcept;
    uint64_t        trim_memory(uint64_t target_free_bytes) noexcept;
    void            reset_kv() noexcept;
    void            get_stats(moksha_stats_t* out_stats) const noexcept;

    uint32_t            vocab_size() const noexcept { return hp_.n_vocab; }
    int32_t             bos_token() const noexcept { return tokenizer_.bos_id(); }
    int32_t             eos_token() const noexcept { return tokenizer_.eos_id(); }
    const Tokenizer&    tokenizer() const noexcept { return tokenizer_; }
    const ModelHParams& hparams() const noexcept { return hp_; }
    const char*         last_error() const noexcept { return last_err_; }

private:
    void parallel_gemv(const TensorBinding& w, const float* x_f32, const block_q8_K* x_q8k,
                       const block_q8_0* x_q80, float* y_out, uint64_t exact_zero_mask = 0) noexcept;

    void execute_layer_attention(const LayerBindings& lb, uint32_t seq_pos,
                                 const float* h_in, float* proj_out) noexcept;

    void execute_dense_ffn(uint32_t layer, uint32_t seq_pos, bool is_prefill,
                           const LayerBindings& lb, const float* x_norm,
                           float h_mid_l2, float* ffn_out) noexcept;

    void execute_shared_expert(uint32_t layer, uint32_t seq_pos, bool is_prefill,
                               const LayerBindings& lb, const float* x_norm,
                               float h_mid_l2, float* accum_h) noexcept;

    void issue_fate_lookahead(uint32_t cur_layer, const float* h_cur_state, bool freeze_l) noexcept;

    void forward_single_token_internal(int32_t token, uint32_t seq_pos,
                                       bool policy_votes, float* out_logits) noexcept;

    // Batched Layer-Major forward pass for (K+1)-token speculative verification:
    // amortizes MoE expert disk loads to <= 1 read per expert across all B verify tokens!
    void forward_verify_batch_internal(const int32_t* tokens, uint32_t B,
                                       uint32_t base_pos) noexcept;

    void     record_token_history(int32_t tok) noexcept;
    void     record_route_trace(const SelectedExpert* sel, uint32_t k) noexcept;
    uint32_t draft_tokens(int32_t cur_token, uint32_t max_k, int32_t* out_draft) noexcept;

    moksha_config_t   cfg_{};
    CpuFeatures       cpu_{};
    KernelTable       kernels_{};
    GgufReader        gguf_;
    ModelHParams      hp_{};
    Tokenizer         tokenizer_;
    VulkanUmaContext  vk_ctx_{};
    TelemetryLogger   tlog_;

    StaticArena       arena_;
    ThreadPool        pool_;
    ModelBindings     bindings_{};

    ExpertIndex       expert_idx_;
    LogicalCache      logical_cache_;
    PhysicalStore     physical_store_;
    MoeWorkspace      moe_ws_{};

    KvCache           kv_;
    ArdController     ard_;
    DrafterCapture    drafter_cap_;
    moksha_stats_t    stats_{};

    // Static arena scratch buffers (zero hot-path heap allocs!)
    float*            h_cur_        = nullptr;
    float*            h_norm_       = nullptr;
    float*            q_buf_        = nullptr;
    float*            k_buf_        = nullptr;
    float*            v_buf_        = nullptr;
    float*            z_gate_buf_   = nullptr;
    float*            mla_latent_   = nullptr;
    float*            mla_kv_up_    = nullptr;
    float*            gdn_conv_buf_ = nullptr;
    float*            attn_out_     = nullptr;
    float*            proj_out_     = nullptr;
    float*            ffn_gate_     = nullptr;
    float*            ffn_up_       = nullptr;
    float*            ffn_out_      = nullptr;
    float*            router_lgt_   = nullptr;
    float*            logits_buf_   = nullptr;
    block_q8_K*       act_q8k_      = nullptr;
    block_q8_0*       act_q80_      = nullptr;
    CandToken*        sample_cands_ = nullptr;
    SplitMix64        sample_rng_{0x9E3779B97F4A7C15ULL};
    bool              rng_seeded_   = false;

    static constexpr uint32_t kPrefillChunk = 16;
    static constexpr uint32_t kMaxSpecBatch = 9; // Up to K=8 draft + 1 input token
    float*            pf_h_         = nullptr;
    float*            pf_ffn_in_    = nullptr;
    float*            pf_ffn_out_   = nullptr;
    float*            spec_h_norm_  = nullptr; // [kMaxSpecBatch * d_model]
    float*            spec_logits_  = nullptr; // [kMaxSpecBatch * n_vocab]
    SelectedExpert*   pf_routes_    = nullptr;

    int32_t*          tok_hist_     = nullptr;
    uint32_t          tok_hist_len_ = 0;
    uint32_t          tok_hist_cap_ = 0;

    uint16_t*         route_trace_  = nullptr;
    size_t            route_len_    = 0;
    size_t            route_cap_    = 0;

    uint32_t          gen_steps_    = 0;
    uint64_t          seq_id_       = 1;
    char              last_err_[256]{};
};

} // namespace moksha

struct moksha_context {
    moksha::MokshaEngine impl;
};

#endif // MOKSHA_VM_ENGINE_H
