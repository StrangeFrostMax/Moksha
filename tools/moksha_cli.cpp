#include "include/moksha.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Moksha v%d.%d.%d — Demoscene GGUF Disk-Streaming MoE & Dense LLM Engine\n"
        "Usage: %s --model <file.gguf> [options]\n"
        "  --prompt <text>       Input prompt string (default: \"Hello, Moksha!\")\n"
        "  --max-tokens <N>      Tokens to generate (default: 64)\n"
        "  --ctx <N>             Maximum context sequence length (default: 4096)\n"
        "  --threads <N>         Compute threads (0 = auto physical P+E cores)\n"
        "  --io-threads <N>      Async disk I/O worker threads (default: 2)\n"
        "  --ram-mb <MB>         Hard static arena budget in MiB (0 = auto)\n"
        "  --kv <mode>           KV mode: fp16 | roto4 | turbo4 | roto3 | turbo3 (default: roto4)\n"
        "  --regime <mode>       MoE/Dense I/O regime: auto | resident | paged (default: auto)\n"
        "  --slot-frac <0..1>    Fraction of experts / Dense FFN layers in RAM (default: 0 = auto)\n"
        "  --routing-beta <f>    PSR LogicalCache L cache-bias bonus (default: 0.0 = exact)\n"
        "  --ard <mode>          ARD v0.2: off | exact | cert | gate | ucb (default: exact)\n"
        "  --ard-eps <float>     ARD omission tolerance (default: 0.015)\n"
        "  --no-spec             Disable MTP / Prompt-Suffix speculative decoding\n"
        "  --draft-k <N>         Max speculative draft tokens K (default: 4)\n"
        "  --temp <float>        Sampling temperature (default: 0.0 = greedy)\n"
        "  --top-k <N>           Top-K sampling (default: 40)\n"
        "  --top-p <float>       Nucleus Top-P sampling (default: 0.95)\n"
        "  --min-p <float>       Min-P sampling threshold (default: 0.05)\n"
        "  --repeat-penalty <f>  Repetition penalty (default: 1.0 = disabled)\n"
        "  --xtc-prob <float>    XTC anti-slop probability (default: 0.0 = disabled)\n"
        "  --xtc-thresh <float>  XTC probability threshold (default: 0.1)\n"
        "  --seed <uint64>       Deterministic SplitMix64 RNG seed\n"
        "  --drafter-log <dir>   Enable Discard-Driven Drafter Refresh v3.1 capture\n"
        "  --no-log              Privacy override: never capture drafter segments\n"
        "  --sidecar <file.bp>   Stream coalesced/bitplane experts from .moksha.bp sidecar\n"
        "  --bp-tail-thresh <f>  Plane-0 2-bit MSB cold-tail routing threshold (default: 0 = full 4-bit)\n"
        "  --kv-top-m <N>        Sub-linear KVFetch POPCNT top-M sparse recall (default: 0 = dense)\n"
        "  --vulkan-uma          Probe zero-copy Vulkan 1.3 UMA iGPU co-processor\n"
        "  --telemetry <file>    Write self-describing JSONL telemetry\n",
        MOKSHA_VERSION_MAJOR, MOKSHA_VERSION_MINOR, MOKSHA_VERSION_PATCH, prog);
}

void push_recent_token(int32_t* recent, uint32_t* n_recent, uint32_t cap, int32_t tok) noexcept {
    if (!recent || cap == 0) return;
    if (*n_recent < cap) {
        recent[(*n_recent)++] = tok;
    } else {
        std::memmove(recent, recent + 1, (cap - 1) * sizeof(int32_t));
        recent[cap - 1] = tok;
    }
}

void emit_token_utf8(const moksha_context_t* ctx, int32_t tok, char* buf, size_t cap) noexcept {
    const int32_t ulen = moksha_detokenize_one(ctx, tok, buf, cap);
    if (ulen > 0) {
        (void)std::fwrite(buf, 1, static_cast<size_t>(ulen), stdout);
        std::fflush(stdout);
    }
}

} // namespace

int main(int argc, char** argv) {
    const char* model_path = nullptr;
    const char* prompt     = "Hello, Moksha!";
    uint32_t    max_tokens = 64;

    moksha_config_t cfg;
    moksha_default_config(&cfg);
    moksha_sample_params_t sp;
    moksha_default_sample_params(&sp);

    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (!std::strcmp(a, "--help") || !std::strcmp(a, "-h")) {
            print_usage(argv[0]);
            return 0;
        } else if (!std::strcmp(a, "--version") || !std::strcmp(a, "-v")) {
            std::printf("moksha %s\n", moksha_version_string());
            return 0;
        } else if (!std::strcmp(a, "--model") && i + 1 < argc) {
            model_path = argv[++i];
        } else if (!std::strcmp(a, "--prompt") && i + 1 < argc) {
            prompt = argv[++i];
        } else if (!std::strcmp(a, "--max-tokens") && i + 1 < argc) {
            max_tokens = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (!std::strcmp(a, "--ctx") && i + 1 < argc) {
            cfg.max_seq_len = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (!std::strcmp(a, "--threads") && i + 1 < argc) {
            cfg.n_compute_threads = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (!std::strcmp(a, "--io-threads") && i + 1 < argc) {
            cfg.n_io_threads = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (!std::strcmp(a, "--ram-mb") && i + 1 < argc) {
            cfg.ram_budget_bytes = std::strtoull(argv[++i], nullptr, 10) << 20;
        } else if (!std::strcmp(a, "--kv") && i + 1 < argc) {
            const char* m = argv[++i];
            if (!std::strcmp(m, "fp16"))        cfg.kv_mode = MOKSHA_KV_FP16;
            else if (!std::strcmp(m, "roto4"))  cfg.kv_mode = MOKSHA_KV_ROTO4;
            else if (!std::strcmp(m, "roto3"))  cfg.kv_mode = MOKSHA_KV_ROTO3;
            else if (!std::strcmp(m, "turbo3")) cfg.kv_mode = MOKSHA_KV_TURBO3;
            else if (!std::strcmp(m, "turbo4")) cfg.kv_mode = MOKSHA_KV_TURBO4;
            else {
                std::fprintf(stderr, "[moksha] Unknown --kv mode: %s\n", m);
                return 1;
            }
        } else if (!std::strcmp(a, "--regime") && i + 1 < argc) {
            const char* r = argv[++i];
            if (!std::strcmp(r, "resident"))   cfg.io_regime = MOKSHA_IO_RESIDENT;
            else if (!std::strcmp(r, "paged")) cfg.io_regime = MOKSHA_IO_PAGED_ASYNC;
            else if (!std::strcmp(r, "auto"))  cfg.io_regime = MOKSHA_IO_AUTO;
            else {
                std::fprintf(stderr, "[moksha] Unknown --regime: %s\n", r);
                return 1;
            }
        } else if (!std::strcmp(a, "--slot-frac") && i + 1 < argc) {
            cfg.expert_slot_fraction = std::strtof(argv[++i], nullptr);
        } else if (!std::strcmp(a, "--routing-beta") && i + 1 < argc) {
            cfg.routing_beta = std::strtof(argv[++i], nullptr);
        } else if (!std::strcmp(a, "--ard") && i + 1 < argc) {
            const char* m = argv[++i];
            if (!std::strcmp(m, "off"))        cfg.ard_mode = MOKSHA_ARD_OFF;
            else if (!std::strcmp(m, "exact")) cfg.ard_mode = MOKSHA_ARD_EXACT_ZERO;
            else if (!std::strcmp(m, "cert"))  cfg.ard_mode = MOKSHA_ARD_CERT_FROBENIUS;
            else if (!std::strcmp(m, "gate"))  cfg.ard_mode = MOKSHA_ARD_STATELESS_GATE;
            else if (!std::strcmp(m, "ucb"))   cfg.ard_mode = MOKSHA_ARD_STATEFUL_UCB;
            else {
                std::fprintf(stderr, "[moksha] Unknown --ard mode: %s\n", m);
                return 1;
            }
        } else if (!std::strcmp(a, "--ard-eps") && i + 1 < argc) {
            cfg.ard_budget_eps = std::strtof(argv[++i], nullptr);
        } else if (!std::strcmp(a, "--no-spec")) {
            cfg.enable_speculative = false;
        } else if (!std::strcmp(a, "--draft-k") && i + 1 < argc) {
            cfg.max_draft_tokens = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (!std::strcmp(a, "--temp") && i + 1 < argc) {
            sp.temperature = std::strtof(argv[++i], nullptr);
        } else if (!std::strcmp(a, "--top-k") && i + 1 < argc) {
            sp.top_k = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (!std::strcmp(a, "--top-p") && i + 1 < argc) {
            sp.top_p = std::strtof(argv[++i], nullptr);
        } else if (!std::strcmp(a, "--min-p") && i + 1 < argc) {
            sp.min_p = std::strtof(argv[++i], nullptr);
        } else if (!std::strcmp(a, "--repeat-penalty") && i + 1 < argc) {
            sp.repeat_penalty = std::strtof(argv[++i], nullptr);
        } else if (!std::strcmp(a, "--xtc-prob") && i + 1 < argc) {
            sp.xtc_probability = std::strtof(argv[++i], nullptr);
        } else if (!std::strcmp(a, "--xtc-thresh") && i + 1 < argc) {
            sp.xtc_threshold = std::strtof(argv[++i], nullptr);
        } else if (!std::strcmp(a, "--seed") && i + 1 < argc) {
            sp.rng_seed = std::strtoull(argv[++i], nullptr, 10);
        } else if (!std::strcmp(a, "--drafter-log") && i + 1 < argc) {
            cfg.drafter_log_dir = argv[++i];
        } else if (!std::strcmp(a, "--no-log")) {
            cfg.session_no_log = true;
        } else if (!std::strcmp(a, "--sidecar") && i + 1 < argc) {
            cfg.bitplane_sidecar_path = argv[++i];
        } else if (!std::strcmp(a, "--bp-tail-thresh") && i + 1 < argc) {
            cfg.bitplane_tail_threshold = std::strtof(argv[++i], nullptr);
        } else if (!std::strcmp(a, "--kv-top-m") && i + 1 < argc) {
            cfg.kv_sparse_top_m = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (!std::strcmp(a, "--vulkan-uma")) {
            cfg.enable_vulkan_uma = true;
        } else if (!std::strcmp(a, "--telemetry") && i + 1 < argc) {
            cfg.telemetry_jsonl_path = argv[++i];
        } else {
            std::fprintf(stderr, "[moksha] Unrecognized or incomplete option: %s\n", a);
            print_usage(argv[0]);
            return 1;
        }
    }

    if (!model_path) {
        print_usage(argv[0]);
        return 1;
    }

    moksha_context_t* ctx = nullptr;
    const moksha_status_t open_st = moksha_open(model_path, &cfg, &ctx);
    if (open_st != MOKSHA_OK) {
        const char* detail = moksha_last_error(nullptr);
        std::fprintf(stderr, "[moksha] Failed to open '%s': %s (%s)\n",
                     model_path, moksha_status_string(open_st),
                     (detail && detail[0]) ? detail : "no detail");
        return 1;
    }

    const uint32_t max_seq = cfg.max_seq_len ? cfg.max_seq_len : 4096u;
    const size_t   plen    = std::strlen(prompt);
    const uint32_t tok_cap = (plen + 16u > max_seq) ? static_cast<uint32_t>(plen + 16u) : max_seq;
    int32_t* prompt_ids    = static_cast<int32_t*>(std::malloc(tok_cap * sizeof(int32_t)));
    int32_t* recent        = static_cast<int32_t*>(std::malloc(max_seq * sizeof(int32_t)));
    const uint32_t V       = moksha_vocab_size(ctx);
    float* logits          = static_cast<float*>(std::malloc(V * sizeof(float)));

    if (!prompt_ids || !recent || !logits) {
        std::free(logits);
        std::free(recent);
        std::free(prompt_ids);
        moksha_close(ctx);
        return 1;
    }

    const int32_t n_prompt = moksha_tokenize(ctx, prompt, plen, true, prompt_ids, tok_cap);
    if (n_prompt <= 0 || static_cast<uint32_t>(n_prompt) >= max_seq) {
        std::fprintf(stderr, "[moksha] Tokenization failed or prompt (%d tokens) exceeds --ctx %u\n",
                     n_prompt, max_seq);
        std::free(logits);
        std::free(recent);
        std::free(prompt_ids);
        moksha_close(ctx);
        return 1;
    }

    std::printf("%s", prompt);
    std::fflush(stdout);

    if (moksha_prefill(ctx, prompt_ids, static_cast<uint32_t>(n_prompt), logits) != MOKSHA_OK) {
        std::fprintf(stderr, "\n[moksha] Prefill failed: %s\n", moksha_last_error(ctx));
        std::free(logits);
        std::free(recent);
        std::free(prompt_ids);
        moksha_close(ctx);
        return 1;
    }

    const int32_t eos = moksha_eos_token(ctx);
    uint32_t n_recent = 0;
    for (int32_t i = 0; i < n_prompt; ++i) {
        push_recent_token(recent, &n_recent, max_seq, prompt_ids[i]);
    }

    int32_t  cur       = moksha_sample(ctx, logits, &sp, recent, n_recent);
    uint32_t generated = 0;
    char     utf8[4096];

    while (generated < max_tokens && cur != eos) {
        emit_token_utf8(ctx, cur, utf8, sizeof(utf8));
        push_recent_token(recent, &n_recent, max_seq, cur);
        generated++;
        if (generated >= max_tokens) break;

        if (cfg.enable_speculative) {
            int32_t acc[16];
            const int32_t n_acc = moksha_decode_speculative(ctx, cur, &sp, acc, 16);
            if (n_acc <= 0) {
                if (n_acc < 0 && n_acc != MOKSHA_ERR_OUT_OF_MEMORY) {
                    std::fprintf(stderr, "\n[moksha] Decode error: %s\n", moksha_last_error(ctx));
                }
                break;
            }
            for (int32_t k = 0; k < n_acc - 1 && generated < max_tokens; ++k) {
                cur = acc[k];
                if (cur == eos) break;
                emit_token_utf8(ctx, cur, utf8, sizeof(utf8));
                push_recent_token(recent, &n_recent, max_seq, cur);
                generated++;
            }
            if (cur == eos || generated >= max_tokens) break;
            cur = acc[n_acc - 1];
        } else {
            const moksha_status_t dst = moksha_decode_step(ctx, cur, logits);
            if (dst != MOKSHA_OK) {
                if (dst != MOKSHA_ERR_OUT_OF_MEMORY) {
                    std::fprintf(stderr, "\n[moksha] Decode error: %s\n", moksha_last_error(ctx));
                }
                break;
            }
            cur = moksha_sample(ctx, logits, &sp, recent, n_recent);
        }
    }

    moksha_stats_t st{};
    moksha_get_stats(ctx, &st);
    const double pf_tps  = (st.prefill_ms > 0.0) ? (1000.0 * double(st.prefill_tokens) / st.prefill_ms) : 0.0;
    const double dec_tps = (st.decode_ms > 0.0)  ? (1000.0 * double(st.decode_tokens)  / st.decode_ms)  : 0.0;

    std::fprintf(stderr,
        "\n\n--- Moksha Telemetry ---\n"
        "  Prefill         : %llu tok in %.2f ms (%.1f tok/s)\n"
        "  Decode          : %llu tok in %.2f ms (%.1f tok/s)\n"
        "  Static Arena    : %.2f MiB used / %.2f MiB cap (frozen hot-path)\n"
        "  MoE L/P Cache   : L hits %llu/%llu | P hits %llu, misses %llu | Cold I/O %.2f MiB\n"
        "  ARD v0.2 Panels : %llu / %llu superblocks omitted\n",
        static_cast<unsigned long long>(st.prefill_tokens), st.prefill_ms, pf_tps,
        static_cast<unsigned long long>(st.decode_tokens),  st.decode_ms,  dec_tps,
        double(st.arena_bytes_used) / (1024.0 * 1024.0),
        double(st.arena_bytes_capacity) / (1024.0 * 1024.0),
        static_cast<unsigned long long>(st.logical_cache_hits),
        static_cast<unsigned long long>(st.logical_cache_lookups),
        static_cast<unsigned long long>(st.physical_slot_hits),
        static_cast<unsigned long long>(st.physical_slot_misses),
        double(st.cold_bytes_read) / (1024.0 * 1024.0),
        static_cast<unsigned long long>(st.ard_panels_omitted),
        static_cast<unsigned long long>(st.ard_panels_total));

    std::free(logits);
    std::free(recent);
    std::free(prompt_ids);
    moksha_close(ctx);
    return 0;
}
