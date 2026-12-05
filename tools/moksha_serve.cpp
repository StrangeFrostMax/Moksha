// ============================================================================
// moksha-serve — OpenAI-compatible HTTP server for a Moksha GGUF checkpoint.
//
//   ./build/bin/moksha-serve --model qwen3-8b-q4km.gguf --host 0.0.0.0 --port 8080
//
// Then point any OpenAI SDK at http://<host>:8080/v1 with api_key="anything".
// See docs/SERVER.md for the full endpoint matrix and curl examples.
// ============================================================================

#include "include/moksha.h"
#include "src/server/openai_server.h"

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

moksha::server::OpenAIServer* g_server = nullptr;

void on_signal(int) noexcept {
    if (g_server) g_server->request_stop();
}

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Moksha %s — OpenAI-compatible HTTP server\n"
        "Usage: %s --model <file.gguf> [options]\n"
        "\n"
        "Network\n"
        "  --host <addr>          Bind address: 127.0.0.1 (default), 0.0.0.0 (all interfaces)\n"
        "  --port <N>             TCP port (default: 8080; 0 = ephemeral)\n"
        "  --api-key <key>        Require `Authorization: Bearer <key>` (default: open)\n"
        "  --system <text>        Force this system prompt on every chat request\n"
        "  --model-id <id>        Model id reported by /v1/models (default: basename of --model)\n"

        "  --verbose              Log every request to stderr\n"
        "\n"
        "Speculative decoding (server)\n"
        "  --spec <mode>          auto | on | off (default: auto = on only if the model\n"
        "                         carries an MTP/NextN drafter; auto avoids a measured ~6%%\n"
        "                         tax on models with nothing to draft from)\n"
        "  --no-spec              Same as --spec off\n"
        "  --draft-k <N>          Max speculative draft tokens K (default: 4)\n"
        "\n"
        "Multi-request batching (server)\n"
        "  --slot-count <N>       Reserve N KV slots and decode up to N in-flight requests\n"
        "                         in ONE streamed weight pass (default: 1 = off).\n"
        "                         Measured 3.30x at N=4 on dense models; each slot's\n"
        "                         logits stay bit-identical to running it alone.\n"
        "                         Refused for models with Gated-DeltaNet layers, and\n"
        "                         the context is split N ways, so pass a larger --ctx.\n"
        "  --batch-window-ms <N>  Join window before dispatching a partial batch\n"
        "                         (default: 3; 0 dispatches immediately)\n"
        "\n"
        "Engine (identical semantics to the `moksha` CLI)\n"
        "  --ctx <N>              Maximum context length (default: 4096)\n"
        "  --ram-mb <MB>          Static arena budget (0 = auto-detect)\n"
        "  --ram-gb <GB>          Static arena budget in GiB (fractions allowed)\n"
        "  --kv <mode>            fp16 | roto4 | turbo4 | roto3 | turbo3 (default: roto4)\n"
        "  --kv-top-m <N>         Sparse recall budget per head, 0 = dense (max %u)\n"
        "  --expert-policy <csv>  lease,victims,admission (adaptive expert residency)\n"
        "  --expert-pins <K>      Pin the K hottest experts per MoE layer\n"
        "  --regime <mode>        auto | resident | paged\n"
        "  --slot-frac <0..1>     Fraction of experts / Dense FFN layers pinned in RAM\n"
        "  --threads <N>          Compute threads (0 = auto physical cores)\n"
        "  --sidecar <file.bp>    Stream from a .moksha.bp sidecar\n"
        "  --bp-tail-thresh <f>   Plane-0 MSB cold-tail threshold (0 = full 4-bit)\n"
        "  --no-spec              Disable speculative decoding\n"
        "  --loop <N>             Looped-Transformer passes per token\n"
        "  --loop-layers <N>      Loop only the first N layers\n"
        "  --loop-renorm          Renorm at loop boundaries\n"
        "  --loop-mid <tensor>    GGUF [d_model] F32 non-final loop scale\n"
        "  --loop-last <tensor>   GGUF [d_model] F32 final loop scale\n"
        "  --ard-eps <float>      ARD omission tolerance (default: 0.015)\n"
        // These three were parsed by the CLI for several versions and entirely absent
        // from the server: 16 of 45 knobs carried serve=false in the binder manifest.
        // Declaring a gap is not closing it, so they are here now, with the handler
        // and the startup-time application that makes them real.
        "  --transition-pred <N>  MoE transition predictor lookahead (0 = off)\n"
        "  --transition-topk <N>  Transition predictor per-node top-k\n"
        "  --early-exit <float>   Dynamic depth: exit when the hidden state stops\n"
        "                         moving (relative threshold; applied after open)\n"
        "  --early-exit-min <N>   Never exit before N layers have run\n"
        "  --early-exit-patience <N> Consecutive converged layers required\n"
        "\n"
        "Server limits\n"
        "  --max-tokens-cap <N>   Hard ceiling for one request (default: 16384)\n"
        "  --default-max-tokens <N>  Used when the request omits max_tokens (default: 256)\n"
        "\n"
        "Endpoints: GET /health /v1/models /v1/models/{id}\n"
        "           POST /v1/completions /v1/chat/completions   (SSE when stream=true)\n",
        moksha_version_string(), prog, MOKSHA_KV_MAX_RECALL);
}

} // namespace

int main(int argc, char** argv) {
    const char* model_path = nullptr;
    moksha::server::ServerOptions opts;
    moksha_config_t cfg;
    moksha_default_config(&cfg);

    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        auto next = [&](const char** out) -> bool {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[moksha-serve] %s requires a value\n", a);
                return false;
            }
            *out = argv[++i];
            return true;
        };
        const char* v = nullptr;
        if (!std::strcmp(a, "--help") || !std::strcmp(a, "-h")) {
            print_usage(argv[0]);
            return 0;
        } else if (!std::strcmp(a, "--version")) {
            std::printf("moksha-serve %s\n", moksha_version_string());
            return 0;
        } else if (!std::strcmp(a, "--model")) {
            if (!next(&v)) return 1;
            model_path = v;
        } else if (!std::strcmp(a, "--host")) {
            if (!next(&v)) return 1;
            opts.host = v;
        } else if (!std::strcmp(a, "--port")) {
            if (!next(&v)) return 1;
            opts.port = static_cast<uint16_t>(std::strtoul(v, nullptr, 10));
        } else if (!std::strcmp(a, "--api-key")) {
            if (!next(&v)) return 1;
            opts.api_key = v;
        } else if (!std::strcmp(a, "--system")) {
            if (!next(&v)) return 1;
            opts.system = v;
        } else if (!std::strcmp(a, "--model-id")) {
            if (!next(&v)) return 1;
            opts.model_id = v;
        } else if (!std::strcmp(a, "--verbose")) {
            opts.verbose = true;
        } else if (!std::strcmp(a, "--max-tokens-cap")) {
            if (!next(&v)) return 1;
            opts.max_tokens_cap = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (!std::strcmp(a, "--default-max-tokens")) {
            if (!next(&v)) return 1;
            opts.default_max_tokens = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (!std::strcmp(a, "--ctx")) {
            if (!next(&v)) return 1;
            cfg.max_seq_len = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (!std::strcmp(a, "--ram-mb")) {
            if (!next(&v)) return 1;
            cfg.ram_budget_bytes = std::strtoull(v, nullptr, 10) << 20;
        } else if (!std::strcmp(a, "--ram-gb")) {
            if (!next(&v)) return 1;
            const double gb = std::strtod(v, nullptr);
            cfg.ram_budget_bytes = (gb <= 0.0) ? 0ull : static_cast<uint64_t>(gb * 1073741824.0);
        } else if (!std::strcmp(a, "--kv")) {
            if (!next(&v)) return 1;
            if (!std::strcmp(v, "fp16"))        cfg.kv_mode = MOKSHA_KV_FP16;
            else if (!std::strcmp(v, "roto4"))  cfg.kv_mode = MOKSHA_KV_ROTO4;
            else if (!std::strcmp(v, "roto3"))  cfg.kv_mode = MOKSHA_KV_ROTO3;
            else if (!std::strcmp(v, "turbo3")) cfg.kv_mode = MOKSHA_KV_TURBO3;
            else if (!std::strcmp(v, "turbo4")) cfg.kv_mode = MOKSHA_KV_TURBO4;
            else {
                std::fprintf(stderr, "[moksha-serve] unknown --kv mode: %s\n", v);
                return 1;
            }
        } else if (!std::strcmp(a, "--expert-policy") && i + 1 < argc) {
            const char* m = argv[++i];
            uint32_t mask = 0;
            if (std::strstr(m, "lease")) mask |= 1u;
            if (std::strstr(m, "victims") || std::strstr(m, "rank")) mask |= 2u;
            if (std::strstr(m, "admission") || std::strstr(m, "admit")) mask |= 4u;
            cfg.expert_policy_mask = mask;
        } else if (!std::strcmp(a, "--expert-substitute") && i + 1 < argc) {
            // NOT bit-exact: see include/moksha.h. 0 (or omitted) keeps it off.
            cfg.expert_substitution_floor = static_cast<float>(std::atof(argv[++i]));
        } else if (!std::strcmp(a, "--expert-substitute-wratio") && i + 1 < argc) {
            cfg.expert_substitution_max_wratio = static_cast<float>(std::atof(argv[++i]));
        } else if (!std::strcmp(a, "--expert-pins") && i + 1 < argc) {
            cfg.expert_policy_pins = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (!std::strcmp(a, "--kv-top-m")) {
            if (!next(&v)) return 1;
            cfg.kv_sparse_top_m = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (!std::strcmp(a, "--regime")) {
            if (!next(&v)) return 1;
            if (!std::strcmp(v, "resident"))    cfg.io_regime = MOKSHA_IO_RESIDENT;
            else if (!std::strcmp(v, "paged"))  cfg.io_regime = MOKSHA_IO_PAGED_ASYNC;
            else                                cfg.io_regime = MOKSHA_IO_AUTO;
        } else if (!std::strcmp(a, "--slot-frac")) {
            if (!next(&v)) return 1;
            cfg.expert_slot_fraction = std::strtof(v, nullptr);
        } else if (!std::strcmp(a, "--slot-count")) {
            if (!next(&v)) return 1;
            cfg.n_decode_slots = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
            opts.slot_count    = cfg.n_decode_slots;
        } else if (!std::strcmp(a, "--batch-window-ms")) {
            if (!next(&v)) return 1;
            opts.batch_window_ms = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (!std::strcmp(a, "--threads")) {
            if (!next(&v)) return 1;
            cfg.n_compute_threads = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (!std::strcmp(a, "--io-threads")) {
            if (!next(&v)) return 1;
            cfg.n_io_threads = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (!std::strcmp(a, "--sidecar")) {
            if (!next(&v)) return 1;
            cfg.bitplane_sidecar_path = v;
        } else if (!std::strcmp(a, "--bp-tail-thresh")) {
            if (!next(&v)) return 1;
            cfg.bitplane_tail_threshold = std::strtof(v, nullptr);
        } else if (!std::strcmp(a, "--ard")) {
            if (!next(&v)) return 1;
            if (!std::strcmp(v, "off"))        cfg.ard_mode = MOKSHA_ARD_OFF;
            else if (!std::strcmp(v, "cert"))  cfg.ard_mode = MOKSHA_ARD_CERT_FROBENIUS;
            else if (!std::strcmp(v, "gate"))  cfg.ard_mode = MOKSHA_ARD_STATELESS_GATE;
            else if (!std::strcmp(v, "ucb"))   cfg.ard_mode = MOKSHA_ARD_STATEFUL_UCB;
            else                               cfg.ard_mode = MOKSHA_ARD_EXACT_ZERO;
        } else if (!std::strcmp(a, "--transition-pred")) {
            if (!next(&v)) return 1;
            cfg.expert_transition_pred = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (!std::strcmp(a, "--transition-topk")) {
            if (!next(&v)) return 1;
            cfg.expert_transition_topk = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (!std::strcmp(a, "--ard-eps")) {
            if (!next(&v)) return 1;
            cfg.ard_budget_eps = std::strtof(v, nullptr);
        } else if (!std::strcmp(a, "--early-exit")) {
            // Early exit is not a config field: it is a second struct applied by a
            // setter AFTER open. That is precisely why no field-parity test could
            // ever have reported it missing from the server, and why it sat in the
            // binder manifest as an unreachable knob for this long.
            if (!next(&v)) return 1;
            opts.early_exit_threshold = std::strtof(v, nullptr);
            opts.early_exit_set       = true;
        } else if (!std::strcmp(a, "--early-exit-min")) {
            if (!next(&v)) return 1;
            opts.early_exit_min_layers = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
            opts.early_exit_set        = true;
        } else if (!std::strcmp(a, "--early-exit-patience")) {
            if (!next(&v)) return 1;
            opts.early_exit_patience = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
            opts.early_exit_set      = true;
        } else if (!std::strcmp(a, "--spec")) {
            if (!next(&v)) return 1;
            if (!std::strcmp(v, "auto"))      opts.spec_mode = moksha::server::ServerOptions::SpecMode::Auto;
            else if (!std::strcmp(v, "on"))   opts.spec_mode = moksha::server::ServerOptions::SpecMode::On;
            else if (!std::strcmp(v, "off"))  opts.spec_mode = moksha::server::ServerOptions::SpecMode::Off;
            else {
                std::fprintf(stderr, "[moksha-serve] --spec must be auto|on|off\n");
                return 1;
            }
        } else if (!std::strcmp(a, "--no-spec")) {
            opts.spec_mode   = moksha::server::ServerOptions::SpecMode::Off;
            cfg.enable_speculative = false;
        } else if (!std::strcmp(a, "--draft-k")) {
            if (!next(&v)) return 1;
            cfg.max_draft_tokens = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (!std::strcmp(a, "--loop")) {
            if (!next(&v)) return 1;
            cfg.loop_count = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
            if (cfg.loop_count == 0) cfg.loop_count = 1;
        } else if (!std::strcmp(a, "--loop-layers")) {
            if (!next(&v)) return 1;
            cfg.loop_mid_layers = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (!std::strcmp(a, "--loop-renorm")) {
            cfg.loop_renorm = true;
        } else if (!std::strcmp(a, "--loop-mid")) {
            if (!next(&v)) return 1;
            cfg.loop_mid_weight = v;
        } else if (!std::strcmp(a, "--loop-last")) {
            if (!next(&v)) return 1;
            cfg.loop_last_weight = v;
        } else if (!std::strcmp(a, "--vulkan-uma")) {
            cfg.enable_vulkan_uma = true;
        } else {
            std::fprintf(stderr, "[moksha-serve] unrecognized option: %s\n", a);
            print_usage(argv[0]);
            return 1;
        }
    }

    if (!model_path) {
        print_usage(argv[0]);
        return 1;
    }
    opts.model_path = model_path;

    // The server owns one KV cache and resets it per request, so telemetry / drafter
    // logging are deliberately not enabled here (they are CLI concerns).
    cfg.telemetry_jsonl_path = nullptr;

    // Speculation is a server concern too: it is the difference between one token per
    // weight pass and up to K+1. --no-spec turns the engine's drafter off entirely.
    // --no-spec / --draft-k already existed and drive cfg directly. The server resolves
    // spec_enabled in start() from --spec, which defaults to auto.
    cfg.enable_speculative = (opts.spec_mode != moksha::server::ServerOptions::SpecMode::Off);
    opts.spec_draft_k = cfg.max_draft_tokens;

    moksha_context_t* ctx = nullptr;
    const moksha_status_t st = moksha_open(model_path, &cfg, &ctx);
    if (st != MOKSHA_OK) {
        std::fprintf(stderr, "[moksha-serve] failed to open '%s': %s (%s)\n", model_path,
                     moksha_status_string(st),
                     moksha_last_error(nullptr) ? moksha_last_error(nullptr) : "no detail");
        return 1;
    }

    std::fprintf(stderr,
                 "[moksha-serve] model=%s | vocab=%u | ctx=%u | kv=%.2f MiB | layers/pass=%u\n",
                 model_path, moksha_vocab_size(ctx), moksha_max_context(ctx),
                 static_cast<double>(moksha_kv_bytes(ctx)) / (1024.0 * 1024.0),
                 moksha_effective_layers(ctx));

    // Apply early exit after open, because that is the only way the API allows it.
    // A refusal must be a startup failure: a server that silently ignored the flag
    // would answer every request at full depth while its operator believed otherwise.
    if (opts.early_exit_set) {
        moksha_early_exit_config_t ee;
        moksha_early_exit_default(&ee);
        if (opts.early_exit_min_layers) ee.min_layers = opts.early_exit_min_layers;
        if (opts.early_exit_patience)   ee.patience   = opts.early_exit_patience;
        if (opts.early_exit_threshold > 0.0f) ee.threshold = opts.early_exit_threshold;
        ee.mode = 1;  // 1 = measured: exit when the hidden state stops moving
        const moksha_status_t est = moksha_set_early_exit(ctx, &ee);
        if (est != MOKSHA_OK) {
            std::fprintf(stderr, "[moksha-serve] --early-exit rejected: %s (%s)\n",
                         moksha_status_string(est),
                         moksha_last_error(ctx) ? moksha_last_error(ctx) : "no detail");
            moksha_close(ctx);
            return 1;
        }
        std::fprintf(stderr, "[moksha-serve] early-exit on: min_layers=%u patience=%u threshold=%.4f\n",
                     ee.min_layers, ee.patience, static_cast<double>(ee.threshold));
    }

    moksha::server::OpenAIServer server;
    g_server = &server;
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
#if !defined(_WIN32)
    std::signal(SIGPIPE, SIG_IGN); // a dropped SSE client must not kill the process
#endif

    char err[256] = {0};
    if (!server.run(ctx, opts, err, sizeof(err))) {
        std::fprintf(stderr, "[moksha-serve] failed to start: %s\n", err[0] ? err : "unknown error");
        g_server = nullptr;
        moksha_close(ctx);
        return 1;
    }

    g_server = nullptr;
    moksha_close(ctx);
    return 0;
}
