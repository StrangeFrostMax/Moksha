// ============================================================================
// Gate S: a checkpoint is either executed or refused -- never silently half-run
//
// WHY THIS GATE EXISTS
//
// Two real Drive checkpoints exposed the same failure in opposite directions:
//
//   * `falcon-h1` (hybrid Mamba2 + attention) is not a registered architecture, so it
//     fell through to the MIXTRAL default. `layer_is_gdn()` was false on all 24 layers,
//     so the 168 `ssm_*` tensors its blocks need were bound into the arena and never
//     executed, while `ssm_out` was used as the attention output projection. The run was
//     fluent and fast. It produced BYTE-IDENTICAL output with every SSM payload zeroed.
//     Nothing in the engine could see that.
//
//   * `Bitnet-SmolLM-135M-Q3_K_M` has 8 tensors per block -- attn_q/k/v/output, ffn
//     gate/up/down, ffn_norm -- and no `attn_norm` at all. Zero occurrences of the string
//     anywhere in the file, and the payload is contiguous with no unexplained gaps, so
//     the data is not hiding under another name. Attention cannot be computed there.
//
// The refusals themselves were already correct for the Bitnet file; what was missing was
// a check that catches "the file presents part of a block" in general, rather than only
// when the missing tensor happens to be one the binder asks for by name.
//
// S1  An unknown architecture is REFUSED, not defaulted to Mixtral
// S2  A block presenting attention without attn_norm is REFUSED
// S3  A block presenting an incomplete recurrent group is REFUSED
// S4  The refusal names the offending tensor (a diagnosis, not just a failure)
// S5  The bare `blk.N.ffn_norm` spelling is accepted and is bit-identical to
//     `blk.N.ffn_norm.weight` (same bytes -> same output)
// S6  A complete, registered checkpoint still loads (no over-rejection)
// ============================================================================
#include "include/moksha.h"
#include "tests/synthetic_gguf.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));                 \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

namespace {

using namespace moksha::test;

// Open and report. Returns the status and copies the error text.
moksha_status_t try_open(const char* path, std::string* err) {
    moksha_config_t cfg;
    moksha_default_config(&cfg);
    cfg.ram_budget_bytes = 64ull << 20;
    moksha_context_t* ctx = nullptr;
    const moksha_status_t st = moksha_open(path, &cfg, &ctx);
    if (err) {
        const char* e = moksha_last_error(nullptr);
        *err = e ? e : "";
    }
    if (ctx) moksha_close(ctx);
    return st;
}

// Same, but also captures the open-time warnings, so a test can assert that a tolerated
// substitution was reported rather than performed silently.
moksha_status_t try_open_warn(const char* path, std::string* err, std::string* warn) {
    moksha_config_t cfg;
    moksha_default_config(&cfg);
    cfg.ram_budget_bytes = 64ull << 20;
    moksha_context_t* ctx = nullptr;
    const moksha_status_t st = moksha_open(path, &cfg, &ctx);
    if (err) {
        const char* e = moksha_last_error(nullptr);
        *err = e ? e : "";
    }
    if (warn) {
        const char* w = ctx ? moksha_open_warnings(ctx) : nullptr;
        *warn = (w && w[0]) ? w : "";
    }
    if (ctx) moksha_close(ctx);
    return st;
}

SynthModelSpec dense_spec() {
    SynthModelSpec s{};
    s.arch           = "llama";
    s.n_layers       = 2;
    s.n_experts      = 0;
    s.n_experts_used = 0;
    s.d_model        = 128;
    s.n_ff           = 256;
    s.n_heads        = 4;
    s.n_kv_heads     = 4;
    s.n_vocab        = 256;
    return s;
}

// Rebuild a GGUF with tensor names rewritten, keeping the payload byte-identical.
// Used to synthesise the malformed spellings a real converter can emit without
// hand-writing a whole GGUF.
struct TensorRec {
    std::string name;
    std::vector<uint8_t> dims_blob;
    uint32_t type = 0;
    uint64_t offset = 0;
};

bool rewrite_names(const std::string& src_path, const std::string& dst_path,
                   bool (*rename)(const std::string&, std::string*)) {
    std::FILE* f = std::fopen(src_path.c_str(), "rb");
    if (!f) return false;
    std::vector<uint8_t> d;
    {
        std::fseek(f, 0, SEEK_END);
        const long n = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        d.resize((size_t)n);
        if (std::fread(d.data(), 1, d.size(), f) != d.size()) { std::fclose(f); return false; }
    }
    std::fclose(f);

    size_t p = 8;
    auto rd_u64 = [&](size_t q) { uint64_t v; std::memcpy(&v, d.data() + q, 8); return v; };
    auto rd_u32 = [&](size_t q) { uint32_t v; std::memcpy(&v, d.data() + q, 4); return v; };
    const uint64_t n_tensors = rd_u64(p); p += 8;
    const uint64_t n_kv      = rd_u64(p); p += 8;

    auto read_str = [&](size_t q, std::string* out) {
        const uint64_t n = rd_u64(q);
        out->assign((const char*)d.data() + q + 8, (size_t)n);
        return q + 8 + (size_t)n;
    };
    // Value types used by GGUF kv; only the ones present in these fixtures matter,
    // but the walk must be exact or the tensor table is read at the wrong offset.
    // GGUF value types 0..12. An ARRAY of length 0 legally carries an UNDEFINED element
    // type (0), and `tokenizer.ggml.merges` is exactly that in this fixture. Walking the
    // elements in that case would read a bogus element width and desynchronise the whole
    // header -- which is how an earlier version of this helper produced a file that no
    // loader could parse, silently turning a "should be refused" assertion into a
    // "failed to open for an unrelated reason" pass.
    std::function<size_t(size_t, uint32_t)> skip_val = [&](size_t q, uint32_t t) -> size_t {
        if (t == 8) { const uint64_t n = rd_u64(q); return q + 8 + (size_t)n; }
        if (t == 9) {
            const uint32_t at = rd_u32(q); q += 4;
            const uint64_t n  = rd_u64(q); q += 8;
            if (n == 0) return q;
            for (uint64_t i = 0; i < n; ++i) q = skip_val(q, at);
            return q;
        }
        static const int sz[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
        return q + (size_t)sz[t];
    };

    std::vector<std::pair<std::string, std::vector<uint8_t>>> kvs;
    uint32_t align = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string k;
        p = read_str(p, &k);
        // Save the VALUE-TYPE field together with the value. An earlier version started
        // the saved span at the value, so every rewritten file was missing its 4-byte
        // type tag for every key and nothing could parse it. The test still "passed" the
        // refusal assertions because a corrupt file is also refused -- it just refused for
        // the wrong reason, which is worse than failing.
        const size_t type_off = p;
        const uint32_t t = rd_u32(p); p += 4;
        const size_t after = skip_val(p, t);
        kvs.emplace_back(k, std::vector<uint8_t>(d.begin() + (long)type_off,
                                                 d.begin() + (long)after));
        if (k == "general.alignment") align = rd_u32(p);
        p = after;
    }

    std::vector<TensorRec> ts;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorRec tr;
        p = read_str(p, &tr.name);
        const uint32_t nd = rd_u32(p);
        const size_t dims_end = p + 4 + 8 * (size_t)nd;
        tr.dims_blob.assign(d.begin() + (long)p, d.begin() + (long)dims_end);
        tr.type   = rd_u32(dims_end);
        tr.offset = rd_u64(dims_end + 4);
        p = dims_end + 12;
        ts.push_back(std::move(tr));
    }
    const size_t data_start = (p + align - 1) / align * align;

    std::FILE* o = std::fopen(dst_path.c_str(), "wb");
    if (!o) return false;
    auto put_u32 = [&](uint32_t v) { std::fwrite(&v, 4, 1, o); };
    auto put_u64 = [&](uint64_t v) { std::fwrite(&v, 8, 1, o); };
    auto put_s   = [&](const std::string& s) { put_u64(s.size()); std::fwrite(s.data(), 1, s.size(), o); };

    std::fwrite("GGUF", 1, 4, o);
    put_u32(3);
    put_u64(n_tensors);
    put_u64(n_kv);
    for (auto& kv : kvs) {
        put_s(kv.first);
        std::fwrite(kv.second.data(), 1, kv.second.size(), o);
    }
    for (auto& tr : ts) {
        std::string nn = tr.name;
        if (rename) rename(tr.name, &nn);
        put_s(nn);
        std::fwrite(tr.dims_blob.data(), 1, tr.dims_blob.size(), o);
        put_u32(tr.type);
        put_u64(tr.offset);
    }
    long pos = std::ftell(o);
    while (pos % (long)align != 0) { std::fputc(0, o); ++pos; }
    std::fwrite(d.data() + (long)data_start, 1, d.size() - data_start, o);
    std::fclose(o);
    return true;
}

bool bare_ffn_norm(const std::string& in, std::string* out) {
    const std::string suf = ".ffn_norm.weight";
    if (in.size() > suf.size() && in.compare(in.size() - suf.size(), suf.size(), suf) == 0) {
        *out = in.substr(0, in.size() - 7);
        return true;
    }
    *out = in;
    return true;
}

}  // namespace

int main() {
    const std::string base = temp_file_path("gateS_base.gguf");
    CHECK(write_synthetic_model_gguf(base.c_str(), dense_spec()), "fixture write failed");

    // ---------------------------------------------------------------- S6 first
    // No over-rejection: a complete, registered checkpoint must still open.
    {
        std::string err;
        CHECK(try_open(base.c_str(), &err) == MOKSHA_OK, "S6 a valid dense checkpoint was refused");
        std::printf("[PASS] S6 complete checkpoint opens\n");
    }

    // ---------------------------------------------------------------- S1
    {
        // Rewrite `general.architecture` to something unregistered. Same byte length
        // is not required here (the kv value is length-prefixed), so this exercises
        // the fallthrough path exactly as a real unknown checkpoint would.
        std::string p2 = temp_file_path("gateS_unknown_arch.gguf");
        std::FILE* f = std::fopen(base.c_str(), "rb");
        CHECK(f != nullptr, "S1 cannot read fixture");
        std::fseek(f, 0, SEEK_END);
        long n = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        std::vector<uint8_t> d((size_t)n);
        CHECK(std::fread(d.data(), 1, d.size(), f) == d.size(), "S1 short read");
        std::fclose(f);
        // "llama" -> "zzzzz" keeps the value length identical, so this can be patched
        // in place without rebuilding the header.
        bool patched = false;
        for (size_t i = 0; i + 5 <= d.size(); ++i) {
            if (std::memcmp(d.data() + i, "llama", 5) == 0) {
                std::memcpy(d.data() + i, "zzzzz", 5);
                patched = true;
                break;
            }
        }
        CHECK(patched, "S1 could not find the architecture string");
        std::FILE* o = std::fopen(p2.c_str(), "wb");
        CHECK(o != nullptr, "S1 cannot write");
        std::fwrite(d.data(), 1, d.size(), o);
        std::fclose(o);

        std::string err;
        const moksha_status_t st = try_open(p2.c_str(), &err);
        CHECK(st == MOKSHA_ERR_UNSUPPORTED_ARCH,
              "S1 an unknown architecture must be refused, not defaulted to Mixtral");
        std::printf("[PASS] S1 unknown architecture refused (%s)\n",
                    moksha_status_string(st));
        std::remove(p2.c_str());
    }

    // ---------------------------------------------------------------- S2 + S4
    {
        // Delete every attn_norm tensor. The payload stays contiguous, so offsets
        // remain valid -- the same shape as the real Bitnet file.
        std::string p3 = temp_file_path("gateS_no_attn_norm.gguf");
        // rename() returning false means "drop this tensor"; rewrite_names only ever
        // renames, so do the drop by rewriting through a pass that maps the name to an
        // empty marker and then filtering. Simpler: write with a distinct spelling the
        // binder does not know, which is what "missing" looks like to the contract.
        bool ok = rewrite_names(base.c_str(), p3.c_str(), [](const std::string& in, std::string* out) {
            // Byte-for-byte same LENGTH as ".attn_norm.weight" (17 chars), because a GGUF
            // string is
            // length-prefixed and this helper rewrites in place. An earlier version used
            // "_absent", which is longer, shifted the header by one byte per tensor, and
            // the file failed to parse at all -- which would have made S2 pass for the
            // wrong reason if the check were any looser.
            const std::string suf = ".attn_norm.weight";
            if (in.size() > suf.size() && in.compare(in.size() - suf.size(), suf.size(), suf) == 0) {
                *out = in.substr(0, in.size() - suf.size()) + ".attn_norm.XXXXXX";
                return true;
            }
            *out = in;
            return true;
        });
        CHECK(ok, "S2 rewrite failed");
        // S2 WAS "attention without attn_norm must be refused". That assertion encoded a
        // belief that turned out to be false, and it is the reason a real, complete,
        // published checkpoint was rejected for three rounds.
        //
        // ighoshsubho/Bitnet-SmolLM-135M -- the base of mradermacher's Bitnet-SmolLM-135M
        // GGUFs -- declares 66,065,664 parameters, which accounts exactly for its
        // embeddings, its six layers of attention/FFN projections, and SEVEN 768-wide norm
        // vectors (six ffn_norm + one output_norm). There is no pre-attention gain in that
        // checkpoint: it was never trained. Its measured ffn_norm values sit at mean 1.0006
        // while output_norm, which does real work, is at 1.24.
        //
        // So the file is refused no longer. The gain is reconstructed as the constant 1.0
        // -- which is exact for RMSNorm, not an approximation -- and the substitution is
        // reported. What S2 asserts now is that the substitution happens AND that it is
        // never silent, because a quiet acceptance would have been just as hard to
        // diagnose as the wrong refusal was.
        std::string err, warn;
        const moksha_status_t st = try_open_warn(p3.c_str(), &err, &warn);
        CHECK(st == MOKSHA_OK, "S2 attention without attn_norm now loads (gain reconstructed)");
        CHECK(warn.find("attn_norm") != std::string::npos,
              "S4 the substitution must name attn_norm in the warnings");
        CHECK(warn.find("1.0") != std::string::npos,
              "S4 the warning must state the reconstructed value");
        std::printf("[PASS] S2 attention without attn_norm loads with a reconstructed unit gain\n");
        std::printf("[PASS] S4 warning names the tensor: \"%s\"\n", warn.c_str());
        std::remove(p3.c_str());
    }

    // ---------------------------------------------------------------- S3
    {
        // Present a recurrent sub-block without its companions. `ssm_in` alone is the
        // trigger; conv1d/alpha/a/norm/out are all absent.
        std::string p4 = temp_file_path("gateS_partial_ssm.gguf");
        // Build it by renaming a dense file's q projection into an ssm_in-shaped name.
        // The geometry will not match, but the contract check runs on NAMES, before any
        // bind, which is exactly the property under test.
        bool ok = rewrite_names(base.c_str(), p4.c_str(), [](const std::string& in, std::string* out) {
            const std::string suf = ".attn_q.weight";
            if (in.size() > suf.size() && in.compare(in.size() - suf.size(), suf.size(), suf) == 0) {
                // ".attn_q.weight" -> ".ssm_in.weight" is a same-length swap; keep it so.
                static_assert(sizeof(".attn_q.weight") == sizeof(".ssm_in.weight"),
                              "S3 rename must not change the string length");
                *out = in.substr(0, in.size() - suf.size()) + ".ssm_in.weight";
                return true;
            }
            *out = in;
            return true;
        });
        CHECK(ok, "S3 rewrite failed");
        std::string err;
        const moksha_status_t st = try_open(p4.c_str(), &err);
        CHECK(st == MOKSHA_ERR_UNSUPPORTED_ARCH, "S3 an incomplete recurrent group must be refused");
        CHECK(err.find("ssm_") != std::string::npos, "S3 the refusal should name an ssm tensor");
        std::printf("[PASS] S3 incomplete recurrent group refused: \"%s\"\n", err.c_str());
        std::remove(p4.c_str());
    }

    // ---------------------------------------------------------------- S5
    {
        // The bare `blk.N.ffn_norm` spelling is what Falcon-H1 GGUFs carry. Same bytes,
        // so accepting it must change nothing about the output.
        std::string p5 = temp_file_path("gateS_bare_ffn_norm.gguf");
        CHECK(rewrite_names(base.c_str(), p5.c_str(), bare_ffn_norm), "S5 rewrite failed");
        std::string err;
        CHECK(try_open(p5.c_str(), &err) == MOKSHA_OK,
              "S5 bare blk.N.ffn_norm must be accepted as ffn_norm.weight");

        // Bit-identical: prefill the same prompt on both and compare final logits.
        auto logits_of = [](const char* path, std::vector<float>* out) -> bool {
            moksha_config_t cfg;
            moksha_default_config(&cfg);
            cfg.ram_budget_bytes = 64ull << 20;
            moksha_context_t* ctx = nullptr;
            if (moksha_open(path, &cfg, &ctx) != MOKSHA_OK || !ctx) return false;
            std::vector<int32_t> pr;
            for (int32_t i = 0; i < 12; ++i) pr.push_back((i * 17 + 3) % 200 + 1);
            if (moksha_prefill(ctx, pr.data(), (uint32_t)pr.size(), nullptr) != MOKSHA_OK) {
                moksha_close(ctx);
                return false;
            }
            out->assign((size_t)moksha_vocab_size(ctx), 0.0f);
            const bool ok = moksha_decode_step(ctx, 7, out->data()) == MOKSHA_OK;
            moksha_close(ctx);
            return ok;
        };
        std::vector<float> a, b;
        CHECK(logits_of(base.c_str(), &a), "S5 baseline decode failed");
        CHECK(logits_of(p5.c_str(), &b), "S5 bare-name decode failed");
        CHECK(a.size() == b.size(), "S5 logits width differs");
        bool same = true;
        double worst = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double dd = std::fabs((double)a[i] - (double)b[i]);
            if (dd > worst) worst = dd;
            if (dd != 0.0) same = false;
        }
        CHECK(same, "S5 the alias must be bit-identical to the suffixed spelling");
        std::printf("[PASS] S5 bare ffn_norm accepted, bit-identical (max |dlogit| = %.1f)\n",
                    worst);
        std::remove(p5.c_str());
    }

    // ---------------------------------------------------------------- S7
    //
    // DeepSeek-V3.2-Exp (`deepseek32`) and V4.1 (`deepseek41`) are MLA + MoE whose
    // attention is SPARSE by construction: a lightning indexer (`blk.N.indexer_*`)
    // scores every past position and only the top-k are attended to. This engine has no
    // indexer, so it computes full attention.
    //
    // Until v1.11 neither tag had a case, so BOTH matched the `deepseek2` PREFIX and ran
    // as an ordinary MLA model -- with every indexer tensor bound into the arena and read
    // by nothing. That is a different function, not a slower one: the model attends to
    // positions it was trained to ignore.
    //
    // Both must now be REFUSED, and the refusal must say which mechanism is missing. The
    // file here is the llama fixture with its architecture string swapped, which is a
    // stand-in for the tag rather than a real checkpoint -- what is under test is the
    // registry's decision, which is made before any tensor is touched.
    {
        struct Case { const char* from; const char* to; };
        // Both replacements are length-preserving so the header is patched in place;
        // "deepseek32" and "deepseek41" are 10 characters, like "tiny-llama" below.
        static const Case cases[] = {
            {"llama", "deepseek32"},
            {"llama", "deepseek41"},
        };
        for (const Case& c : cases) {
            std::string p = temp_file_path((std::string("gateS_sparse_") + c.to + ".gguf").c_str());
            std::FILE* f = std::fopen(base.c_str(), "rb");
            CHECK(f != nullptr, "S7 cannot read fixture");
            if (!f) continue;
            std::fseek(f, 0, SEEK_END);
            const long n = std::ftell(f);
            std::fseek(f, 0, SEEK_SET);
            std::vector<uint8_t> d((size_t)n);
            CHECK(std::fread(d.data(), 1, d.size(), f) == d.size(), "S7 short read");
            std::fclose(f);

            bool patched = false;
            for (size_t i = 0; i + 5 <= d.size(); ++i) {
                if (std::memcmp(d.data() + i, "llama", 5) == 0) {
                    // The value is length-prefixed, so the replacement must be wrapped:
                    // rewrite the 5-byte value into a 10-byte one is NOT possible in
                    // place. Instead append the tail of the new tag over the bytes that
                    // follow, and fix the length prefix.
                    const uint64_t new_len = std::strlen(c.to);
                    // length prefix is the 8 bytes immediately before the string
                    if (i < 8) break;
                    std::memcpy(d.data() + i - 8, &new_len, 8);
                    const size_t tail = i + 5;
                    if (tail + (new_len - 5) > d.size()) break;
                    // shift everything after the value by (new_len - 5)
                    const size_t grow = new_len - 5;
                    const size_t old_size = d.size();
                    d.resize(old_size + grow);
                    std::memmove(d.data() + tail + grow, d.data() + tail, old_size - tail);
                    std::memcpy(d.data() + i, c.to, new_len);
                    patched = true;
                    break;
                }
            }
            CHECK(patched, "S7 could not find the architecture string");
            std::FILE* o = std::fopen(p.c_str(), "wb");
            CHECK(o != nullptr, "S7 cannot write");
            if (o) {
                std::fwrite(d.data(), 1, d.size(), o);
                std::fclose(o);
            }

            std::string err;
            const moksha_status_t st = try_open(p.c_str(), &err);
            char label[128];
            std::snprintf(label, sizeof(label),
                          "S7 '%s' is REFUSED, not run as full attention", c.to);
            CHECK(st == MOKSHA_ERR_UNSUPPORTED_ARCH, label);
            std::snprintf(label, sizeof(label),
                          "S7 the '%s' refusal names the indexer", c.to);
            CHECK(err.find("indexer") != std::string::npos, label);
            std::printf("[PASS] S7 %s refused: \"%s\"\n", c.to, err.c_str());
            std::remove(p.c_str());
        }
    }

    std::remove(base.c_str());
    std::printf("\nGate S: no checkpoint is silently half-run.\n");
    return 0;
}
