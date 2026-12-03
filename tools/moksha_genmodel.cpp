// Model fixture generator for the real-checkpoint matrix and the F1 sweep.
//
// Why this exists: the interesting failures (vocabulary scale, layer depth, slot
// pressure) were only ever exercised against downloadable checkpoints, which made
// every investigation depend on a network and a 100 MiB+ transfer. These presets
// synthesise a GGUF with the same shape, so the geometry can be varied and the
// behaviour reproduced offline.
//
// This is a TEST FIXTURE. The weights are deterministic noise, not trained
// parameters. Nothing here may be used to produce a token-per-second number.
//
//   build/bin/moksha-genmodel out.gguf <preset>
//
// Presets:
//   smollm2-small   llama, vocab 512,  2 layers   (fast sanity)
//   smollm2         llama, vocab 49152, 2 layers   (real SmolLM2 vocab)
//   qwen25-small    qwen2, vocab 1024, 4 layers
//   qwen25          qwen2, vocab 151936, 4 layers  (real Qwen2.5 vocab)
//   smollm2-deep    llama, vocab 49152, 30 layers  (real SmolLM2 depth)
//   qwen25-deep     qwen2, vocab 151936, 24 layers (real Qwen2.5 depth)
//   moe-tiny        qwen3moe, 4 layers, 8 experts  (MoE sidecar fixtures)

#include "tests/synthetic_gguf.h"

#include <cstdio>
#include <cstring>

using namespace moksha;
using namespace moksha::test;

static void usage() {
    std::fprintf(stderr,
                 "usage: moksha-genmodel <out.gguf> <preset>\n"
                 "presets: smollm2-small smollm2 qwen25-small qwen25\n"
                 "         smollm2-deep qwen25-deep moe-tiny\n"
                 "         dense-large moe-large moe-twins\n");
}

int main(int argc, char** argv) {
    if (argc != 3) {
        usage();
        return 2;
    }
    const char* out    = argv[1];
    const char* preset = argv[2];

    SynthModelSpec s{};

    if (!std::strcmp(preset, "smollm2-small")) {
        s.arch = "llama"; s.n_layers = 2; s.d_model = 128; s.n_heads = 4; s.n_kv_heads = 2;
        s.n_ff = 365; s.n_vocab = 512; s.n_experts = 0;
    } else if (!std::strcmp(preset, "smollm2")) {
        s.arch = "llama"; s.n_layers = 2; s.d_model = 128; s.n_heads = 4; s.n_kv_heads = 2;
        s.n_ff = 365; s.n_vocab = 49152; s.n_experts = 0;
    } else if (!std::strcmp(preset, "qwen25-small")) {
        s.arch = "qwen2"; s.n_layers = 4; s.d_model = 128; s.n_heads = 4; s.n_kv_heads = 2;
        s.n_ff = 365; s.n_vocab = 1024; s.n_experts = 0;
    } else if (!std::strcmp(preset, "qwen25")) {
        s.arch = "qwen2"; s.n_layers = 4; s.d_model = 128; s.n_heads = 4; s.n_kv_heads = 2;
        s.n_ff = 365; s.n_vocab = 151936; s.n_experts = 0;
    } else if (!std::strcmp(preset, "smollm2-deep")) {
        // Real SmolLM2 has 30 layers; no other fixture exceeds 8.
        s.arch = "llama"; s.n_layers = 30; s.d_model = 128; s.n_heads = 4; s.n_kv_heads = 2;
        s.n_ff = 256; s.n_vocab = 49152; s.n_experts = 0;
    } else if (!std::strcmp(preset, "qwen25-deep")) {
        // Real Qwen2.5-0.5B has 24 layers.
        s.arch = "qwen2"; s.n_layers = 24; s.d_model = 128; s.n_heads = 4; s.n_kv_heads = 2;
        s.n_ff = 256; s.n_vocab = 151936; s.n_experts = 0;
    } else if (!std::strcmp(preset, "moe-tiny")) {
        s.arch = "qwen3moe"; s.n_layers = 4; s.d_model = 128; s.n_heads = 4; s.n_kv_heads = 2;
        s.n_ff = 365; s.n_vocab = 512; s.n_experts = 8; s.n_experts_used = 2;
        s.n_shared_experts = 1;
    } else if (!std::strcmp(preset, "dense-large")) {
        // ~0.5 GB dense: big enough that the arena budget has to actually matter.
        s.arch = "llama"; s.n_layers = 24; s.d_model = 1024; s.n_heads = 16; s.n_kv_heads = 8;
        s.n_ff = 2816; s.n_vocab = 8192; s.n_experts = 0;
    } else if (!std::strcmp(preset, "moe-large")) {
        // ~0.5 GB routed-expert MoE: 24 layers x 32 experts, 2 used per token.
        s.arch = "qwen3moe"; s.n_layers = 24; s.d_model = 512; s.n_heads = 8; s.n_kv_heads = 4;
        s.n_ff = 1024; s.n_vocab = 8192; s.n_experts = 32; s.n_experts_used = 2;
        s.n_shared_experts = 1;
    } else if (!std::strcmp(preset, "moe-twins")) {
        // moe-large geometry with byte-identical expert twins (2k == 2k+1). Gate N uses
        // this: when two experts really are the same weights, substituting one for the
        // other is not an approximation, so logits must not move by a single bit.
        s.arch = "qwen3moe"; s.n_layers = 24; s.d_model = 512; s.n_heads = 8; s.n_kv_heads = 4;
        s.n_ff = 1024; s.n_vocab = 8192; s.n_experts = 32; s.n_experts_used = 2;
        s.n_shared_experts = 1;
        s.twin_experts = true;
    } else if (!std::strcmp(preset, "dense-1g")) {
        // ~1 GB dense, llama-7B-shaped ratios (head_dim 64, 3 FFN matrices).
        s.arch = "llama"; s.n_layers = 16; s.d_model = 2048; s.n_heads = 32; s.n_kv_heads = 8;
        s.n_ff = 5632; s.n_vocab = 32768; s.n_experts = 0;
    } else if (!std::strcmp(preset, "moe-2g")) {
        // ~2 GB routed MoE, 64 experts / 8 used: the shape a 400 GB checkpoint has.
        s.arch = "qwen3moe"; s.n_layers = 24; s.d_model = 2048; s.n_heads = 32; s.n_kv_heads = 8;
        s.n_ff = 1536; s.n_vocab = 32768; s.n_experts = 64; s.n_experts_used = 8;
        s.n_shared_experts = 1;
    } else {
        usage();
        return 2;
    }

    // Q4_K keeps the file small enough to stay inside a transfer budget while
    // still exercising the two-plane split that the sidecar depends on.
    s.weight_type = GgmlType::Q4_K;

    if (!write_synthetic_model_gguf(out, s)) {
        std::fprintf(stderr, "failed to write %s\n", out);
        return 1;
    }

    std::printf("wrote %s (arch=%s vocab=%u layers=%u d_model=%u experts=%u)\n",
                out, s.arch, s.n_vocab, s.n_layers, s.d_model, s.n_experts);
    return 0;
}
