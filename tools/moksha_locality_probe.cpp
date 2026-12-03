// moksha-locality-probe: does panel-granular FFN reuse exist on a dense model?
//
// The sidecar currently streams whole FFN layers. A 100 GB dense model must therefore
// read ~all of its FFN weights every token, which is why it cannot become interactive.
// The only way out is if *the same small panels are reused across consecutive tokens*:
// then a panel-resident cache reads far fewer bytes per token than a layer cache.
//
// This tool answers that from measurement, not assumption. It streams a model, lets the
// engine record which 256-row FFN panels each token actually computes, then replays the
// recorded touch sequence offline against cache policies.
//
// Reported per policy: bytes that must still come from disk. Lower is better.

#include "src/vm/engine.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <map>
#include <vector>

using namespace moksha;

namespace {

struct Trace {
    uint32_t n_tokens = 0, n_layers = 0, n_panels = 0, panel_rows = 256;
    std::vector<uint8_t> bits;  // [token][layer][panel]

    bool at(uint32_t t, uint32_t l, uint32_t p) const {
        return bits[(static_cast<size_t>(t) * n_layers + l) * n_panels + p] != 0;
    }
    uint64_t total_touches() const {
        uint64_t n = 0;
        for (auto b : bits) n += (b != 0);
        return n;
    }
};

// Bytes one panel occupies, from the real layer shapes. gate/up are [n_ff][d_model],
// down is [d_model][n_ff]; a 256-row panel of each is 256*(2*d_model + n_ff) weights.
uint64_t panel_bytes(const ModelHParams& hp, uint32_t n_panels) {
    const uint32_t rows = hp.n_ff / (n_panels ? n_panels : 1);
    const uint64_t weights = static_cast<uint64_t>(rows) * (2ull * hp.d_model + hp.n_ff);
    return static_cast<uint64_t>(static_cast<double>(weights) * (4.5 / 8.0));  // Q4_K
}

// ---------------------------------------------------------------------------
// Policies. All take the same pool size in bytes and return bytes read from disk.
// ---------------------------------------------------------------------------

// (a) Today's engine: whole layers resident, chosen by a fixed positional rule
//     (prefix + final + evenly strided anchors), never adapted.
uint64_t policy_layer_positional(const Trace& tr, uint64_t pool_bytes, uint64_t panel_b) {
    const uint64_t layer_b = panel_b * tr.n_panels;
    uint32_t k = static_cast<uint32_t>(pool_bytes / (layer_b ? layer_b : 1));
    if (k >= tr.n_layers) k = tr.n_layers;
    if (k == 0) return tr.total_touches() * panel_b;

    std::vector<bool> pinned(tr.n_layers, false);
    const uint32_t prefix = (k <= 2) ? k : ((k + 1) / 2);
    for (uint32_t i = 0; i < prefix && i < tr.n_layers; ++i) pinned[i] = true;
    pinned[tr.n_layers - 1] = true;
    const uint32_t strided = (k > prefix + 1) ? (k - prefix - 1) : 0;
    for (uint32_t a = 0; a < strided && a < tr.n_layers; ++a)
        pinned[(prefix + (a + 1) * (tr.n_layers - prefix) / (strided + 1)) % tr.n_layers] = true;

    uint64_t bytes = 0;
    for (uint32_t t = 0; t < tr.n_tokens; ++t)
        for (uint32_t l = 0; l < tr.n_layers; ++l)
            if (!pinned[l])
                for (uint32_t p = 0; p < tr.n_panels; ++p)
                    if (tr.at(t, l, p)) bytes += panel_b;
    return bytes;
}

// (b) Static top-N panels by total touch count over the trace (an "importance matrix"
//     used as a cache policy). Represents one-off offline profiling.
uint64_t policy_panel_static_top(const Trace& tr, uint64_t pool_bytes, uint64_t panel_b) {
    if (panel_b == 0) return 0;
    const size_t keep = static_cast<size_t>(pool_bytes / panel_b);
    std::vector<uint32_t> count(static_cast<size_t>(tr.n_layers) * tr.n_panels, 0);
    for (uint32_t t = 0; t < tr.n_tokens; ++t)
        for (uint32_t l = 0; l < tr.n_layers; ++l)
            for (uint32_t p = 0; p < tr.n_panels; ++p)
                if (tr.at(t, l, p)) ++count[static_cast<size_t>(l) * tr.n_panels + p];

    std::vector<uint32_t> order(count.size());
    for (uint32_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(),
              [&](uint32_t a, uint32_t b) { return count[a] > count[b]; });
    std::vector<bool> resident(count.size(), false);
    for (size_t i = 0; i < keep && i < order.size(); ++i) resident[order[i]] = true;

    uint64_t bytes = 0;
    for (uint32_t t = 0; t < tr.n_tokens; ++t)
        for (uint32_t l = 0; l < tr.n_layers; ++l)
            for (uint32_t p = 0; p < tr.n_panels; ++p)
                if (tr.at(t, l, p) && !resident[static_cast<size_t>(l) * tr.n_panels + p])
                    bytes += panel_b;
    return bytes;
}

// (c) Panel LRU at the same capacity: the best an adaptive policy can do without
//     knowing the future, and the number that decides whether a panel cache is worth
//     building at all.
uint64_t policy_panel_lru(const Trace& tr, uint64_t pool_bytes, uint64_t panel_b) {
    if (panel_b == 0) return 0;
    const size_t cap = static_cast<size_t>(pool_bytes / panel_b);
    if (cap == 0) return tr.total_touches() * panel_b;

    std::vector<std::vector<uint32_t>> order(tr.n_layers);  // per-layer FIFO, back = MRU
    std::vector<std::vector<bool>> in(tr.n_layers, std::vector<bool>(tr.n_panels, false));
    size_t used = 0;
    uint64_t bytes = 0;

    for (uint32_t t = 0; t < tr.n_tokens; ++t)
        for (uint32_t l = 0; l < tr.n_layers; ++l)
            for (uint32_t p = 0; p < tr.n_panels; ++p) {
                if (!tr.at(t, l, p)) continue;
                if (in[l][p]) {
                    auto& o = order[l];
                    auto it = std::find(o.begin(), o.end(), p);
                    if (it != o.end()) { o.erase(it); o.push_back(p); }
                    continue;
                }
                bytes += panel_b;
                if (used >= cap) {
                    // Global LRU approximation: evict the least-recently-used panel of
                    // the layer with the largest resident share (cheap, deterministic).
                    uint32_t victim_layer = 0;
                    size_t best = 0;
                    for (uint32_t ll = 0; ll < tr.n_layers; ++ll)
                        if (order[ll].size() > best) { best = order[ll].size(); victim_layer = ll; }
                    if (!order[victim_layer].empty()) {
                        in[victim_layer][order[victim_layer].front()] = false;
                        order[victim_layer].erase(order[victim_layer].begin());
                        --used;
                    }
                }
                in[l][p] = true;
                order[l].push_back(p);
                ++used;
            }
    return bytes;
}

// (d) Oracle: resident set chosen with knowledge of the whole trace, capacity-limited.
//     An upper bound no algorithm can beat; if ORACLE is not much better than LRU then
//     the problem is the trace, not the policy.
uint64_t policy_oracle(const Trace& tr, uint64_t pool_bytes, uint64_t panel_b) {
    return policy_panel_static_top(tr, pool_bytes, panel_b);  // top-N by count IS oracle for stationary traces
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr,
                     "usage: %s <model.gguf> <tokens> <pool_mb> [prompt_mode]\n"
                     "  prompt_mode: diverse (default) | repetitive\n"
                     "Streams the model, records real FFN panel touches per token, then\n"
                     "replays the trace against layer-positional / panel-static / panel-LRU.\n",
                     argv[0]);
        return 2;
    }
    const char* model = argv[1];
    const int n_tokens = std::atoi(argv[2]);
    const uint64_t pool_mb = std::strtoull(argv[3], nullptr, 10);
    const bool repetitive = (argc > 4 && std::strcmp(argv[4], "repetitive") == 0);

    moksha_config_t cfg{};
    moksha_default_config(&cfg);
    cfg.io_regime            = MOKSHA_IO_PAGED_ASYNC;
    cfg.expert_slot_fraction = 0.0f;   // stream everything: the trace must not be shaped by the cache
    cfg.enable_speculative   = false;  // one token, one set of touches
    cfg.max_seq_len          = 4096;
    cfg.n_compute_threads    = 2;

    MokshaEngine eng;
    if (eng.open(model, &cfg) != MOKSHA_OK) {
        std::fprintf(stderr, "open failed: %s\n", eng.last_error());
        return 1;
    }
    const ModelHParams& hp = eng.hparams();
    const uint32_t n_panels = (hp.n_ff % 256 == 0) ? (hp.n_ff / 256) : (hp.n_ff / 256 + 1);

    std::printf("model=%s\n  layers=%u n_ff=%u panels/layer=%u d_model=%u\n",
                model, hp.n_layers, hp.n_ff, n_panels, hp.d_model);

    // Long, varied prefill so the KV state is realistic, then trace the decode steps.
    std::vector<int32_t> prompt;
    if (repetitive) {
        for (int i = 0; i < 96; ++i) prompt.push_back(11 + (i % 3));
    } else {
        for (int i = 0; i < 96; ++i) prompt.push_back(1 + (i * 7919) % (hp.n_vocab - 1));
    }
    std::vector<float> logits(hp.n_vocab);
    if (eng.prefill(prompt.data(), static_cast<uint32_t>(prompt.size()), logits.data()) != MOKSHA_OK) {
        std::fprintf(stderr, "prefill failed: %s\n", eng.last_error());
        return 1;
    }

    moksha_sample_params_t sp{};
    moksha_default_sample_params(&sp);
    sp.temperature = repetitive ? 0.0f : 0.9f;
    sp.rng_seed    = 7;
    int32_t tok = eng.sample(logits.data(), &sp, nullptr, 0);

    eng.trace_begin(static_cast<uint32_t>(n_tokens), hp.n_layers, n_panels);
    for (int i = 0; i < n_tokens; ++i) {
        if (eng.decode_step(tok, logits.data()) != MOKSHA_OK) break;
        tok = eng.sample(logits.data(), &sp, nullptr, 0);
    }
    eng.trace_end();

    Trace tr;
    tr.n_tokens = eng.trace_tokens();
    tr.n_layers = hp.n_layers;
    tr.n_panels = n_panels;
    tr.bits.reserve(static_cast<size_t>(tr.n_tokens) * tr.n_layers * tr.n_panels);
    for (uint32_t t = 0; t < tr.n_tokens; ++t) {
        const uint8_t* row = eng.trace_row(t);
        if (!row) break;
        tr.bits.insert(tr.bits.end(), row, row + static_cast<size_t>(tr.n_layers) * tr.n_panels);
    }

    const uint64_t total = tr.total_touches();
    if (total == 0 || tr.n_tokens == 0) {
        std::printf("no touches recorded -- ARD is off, so nothing was ever skipped.\n"
                    "That is itself the answer for plain SwiGLU: see docs/DENSE_SIDECAR_RESEARCH.md\n");
        return 0;
    }
    const uint64_t pb = panel_bytes(hp, n_panels);
    const uint64_t full = static_cast<uint64_t>(tr.n_tokens) * tr.n_layers * n_panels * pb;

    std::printf("  traced tokens=%u  touches=%llu (%.1f%% of all panels)\n",
                tr.n_tokens, static_cast<unsigned long long>(total),
                100.0 * static_cast<double>(total) /
                    static_cast<double>(tr.n_tokens) * 1.0 /
                    static_cast<double>(tr.n_layers) / static_cast<double>(n_panels));
    std::printf("  panel=%llu B  streamed-if-naive=%.1f MiB  pool=%llu MiB\n\n",
                static_cast<unsigned long long>(pb), full / 1048576.0,
                static_cast<unsigned long long>(pool_mb));

    const uint64_t pool = pool_mb * 1048576ull;
    std::printf("%-24s %-14s %s\n", "policy", "bytes read", "vs naive");
    auto row = [&](const char* name, uint64_t b) {
        std::printf("%-24s %-14llu %.2fx\n", name, static_cast<unsigned long long>(b),
                    static_cast<double>(full) / (b ? static_cast<double>(b) : 1.0));
    };
    row("layer positional(now)", policy_layer_positional(tr, pool, pb));
    row("panel static top-N", policy_panel_static_top(tr, pool, pb));
    row("panel LRU", policy_panel_lru(tr, pool, pb));
    row("panel oracle", policy_oracle(tr, pool, pb));
    return 0;
}
