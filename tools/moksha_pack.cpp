#include "src/gguf/bitplane_pack.h"

#include <cstdio>
#include <cstring>

int main(int argc, char** argv) {
    const char* in_gguf = nullptr;
    const char* out_bp  = nullptr;
    bool two_planes     = true;

    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--in") && i + 1 < argc) {
            in_gguf = argv[++i];
        } else if (!std::strcmp(argv[i], "--out") && i + 1 < argc) {
            out_bp = argv[++i];
        } else if (!std::strcmp(argv[i], "--coalesce-only")) {
            two_planes = false;
        }
    }

    if (!in_gguf || !out_bp) {
        std::fprintf(stderr,
            "Usage: %s --in <model.gguf> --out <model.moksha.bp> [--coalesce-only]\n"
            "Transcodes scattered MoE expert slices OR Dense FFN layers into 4096B-aligned\n"
            "contiguous records (and optional Q4_0/Q4_K Plane-0 MSB + Plane-1 LSB bitplanes).\n",
            argv[0]);
        return 1;
    }

    bool actual_two_planes = false;
    if (!moksha::build_bitplane_sidecar(in_gguf, out_bp, two_planes, &actual_two_planes)) {
        std::fprintf(stderr, "[moksha-pack] Failed to build '%s' from '%s'\n", out_bp, in_gguf);
        return 1;
    }

    std::printf("[moksha-pack] Successfully wrote '%s' (mode: %s)\n",
                out_bp, actual_two_planes ? "2-plane MSB+LSB" : "4096B contiguous coalesce");
    return 0;
}
