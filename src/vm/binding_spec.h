#ifndef MOKSHA_VM_BINDING_SPEC_H
#define MOKSHA_VM_BINDING_SPEC_H

#include "src/gguf/arch_registry.h"
#include "src/gguf/gguf_reader.h"

#include <cstddef>
#include <cstring>
#include <cstdint>

namespace moksha {

// ============================================================================
// What the model file MUST contain, and what the binder MUST check.
//
// WHY THIS IS A SEPARATE HEADER. The binder used to answer "does this tensor
// exist?" and the answer was consumed as a bool whose false value was, in seven
// places, discarded with `(void)`. A missing shared expert, a missing dense FFN
// gate, a missing GDN decay projection: all bound to nullptr, all opened, all
// prefilled, all decoded. The model ran forward with a tensor the architecture
// file promised and the forward pass silently omitted, because every consumer of
// a binding treats nullptr as "this model does not have one of those" -- which is
// a legitimate state for optional tensors and never a legitimate state for
// required ones.
//
// The fix is not "check more return values". It is to make the set of required
// tensors a DECLARATION (this file) rather than the accident of which lines the
// author remembered to check, and to make each entry carry the shape it must
// have. Then there is one loop that enforces the whole declaration, and a
// requirement stated once is enforced once.
//
// This header depends only on ModelHParams and GgufReader, so a gate can test
// the specification without opening a model.
// ============================================================================

// Tensor purpose. Carries no information the binder does not already have; it
// exists so a failure names the ROLE ("the dense FFN gate") as well as the
// tensor name, because the role is what explains the consequence.
enum class TensorRole : uint8_t {
    TOKEN_EMBD,
    OUTPUT_NORM,
    OUTPUT_HEAD,
    ATTN_NORM,
    Q_PROJ,
    K_PROJ,
    V_PROJ,
    QKV_PROJ,
    O_PROJ,
    Q_NORM,
    K_NORM,
    Q_A_PROJ,
    Q_A_NORM,
    Q_B_PROJ,
    KV_A_PROJ,
    KV_A_NORM,
    KV_B_PROJ,
    FFN_NORM,
    FFN_GATE,     // dense FFN gate, or shared-expert gate on a MoE layer
    FFN_UP,
    FFN_DOWN,
    FFN_ROUTER,
    FFN_GATE_INP_SHEXP,
    GDN_IN,
    GDN_GATE,
    GDN_ALPHA,
    GDN_BETA,
    GDN_CONV_W,
    GDN_CONV_B,
    GDN_A_LOG,
    GDN_DT_BIAS,
    GDN_NORM,
};

// How hard a missing or misshapen tensor is.
enum class Severity : uint8_t {
    // The forward pass consumes this tensor on every token of this layer. If it is
    // absent, the arithmetic changes and nothing says so. Refuse the file.
    REQUIRED,
    // The forward pass tolerates absence by design and *documented* fallback: the
    // result is a different, still-well-defined computation rather than a silent
    // drop. Reported as a warning on open, never silently accepted.
    TOLERATED,
    // Genuinely optional (linear biases that many checkpoints omit, the MTP head
    // on a model without one). Absence is normal and silent.
    OPTIONAL,
};

// One declared tensor requirement.
//
// Shape is declared as (cols, rows) in the same orientation the binder already
// exposes through TensorBinding -- cols is ne[0] (innermost/contiguous), rows is
// ne[1]. A zero means "any value is acceptable", used where the true extent is a
// function of another bound tensor rather than of the hyper-parameters.
struct TensorRequirement {
    char        name[96]   = {};
    TensorRole  role       = TensorRole::FFN_UP;
    Severity    severity   = Severity::REQUIRED;
    uint32_t    want_cols  = 0;   // 0 = unchecked
    uint32_t    want_rows  = 0;   // 0 = unchecked
    // Second acceptable row count, 0 = none. Needed for exactly one tensor: a Qwen
    // 3.5-style query projection that packs an interleaved output gate writes
    // 2 * n_heads * head_dim rows instead of n_heads * head_dim, and the binder
    // already detects that case (`wq_has_interleaved_gate`). Both extents are
    // correct for their own architecture, so a single expected value would reject a
    // checkpoint the forward pass handles -- found by Gate E, which loads a hybrid
    // Qwen3.5 fixture whose attn_q is [128, 256] against a 128-row expectation.
    uint32_t    want_rows_alt = 0;
    uint8_t     layer      = 0xFF; // 0xFF = not layer-indexed (this engine's models
                                   // have far fewer than 255 layers; kMaxLayers is
                                   // the binding constraint and it is below 255)
};

// Human-readable name for a role, for error and warning text. Lives here so the
// engine and the gate describe a failure the same way.
const char* role_name(TensorRole role) noexcept;

// A resolved requirement, paired with the outcome of checking it against a file.
// `binding` is non-null for entries that were bound, so a caller can go on to
// require the absence of nullptr without re-deriving which entry is which.
struct ResolvedRequirement {
    TensorRequirement req;
    bool              present   = false;
    bool              shape_ok  = false;
    uint32_t          actual_cols = 0;
    uint32_t          actual_rows = 0;
    const char*       detail      = nullptr;  // static string, never allocated
};

// The full set for one model. Sized from kMaxLayers at compile time so the
// binder's declaration is allocation-free, matching the rest of open().
//
// Budget: per layer the worst case is a GDN+MLA+MoE hybrid, which declares about
// 24 tensors, plus 6 model-level entries.
// A set of interchangeable spellings of the SAME projection, at least one of which
// must be present. The GDN input projection is written three ways across exporters
// (fused ssm_in, fused attn_qkv, or separate q/k/v) and the binder accepts all three;
// a declaration that named one of them REQUIRED would reject checkpoints this engine
// currently loads and runs correctly. A declaration that named all three OPTIONAL and
// stopped there would accept a file with NONE of them, which is a silently
// zero-input attention layer -- so the group is checked as a group.
//
// Found by Gate AD6: `attn_q` was declared OPTIONAL to leave room for the fallback
// chain, which made a dense layer with a wrong-sized Q projection pass. The lesson is
// that "optional" has to be scoped to the case that actually makes it optional.
struct AnyOfGroup {
    static constexpr uint8_t kMaxMembers = 6;
    char     name[kMaxMembers][96] = {};
    // Each member carries its own extents: the three spellings of the GDN input
    // projection are not the same matrix (a fused ssm_in and a separate attn_q have
    // different row counts), so a group cannot have one shared shape. Carrying them
    // here is what lets the streaming check decide "present AND shaped right" without
    // the flat array the array-form checker uses -- and that distinction is load
    // bearing: a group that accepted mere presence let a wrongly-sized Q projection
    // through, which is exactly what Gate AD6 caught.
    uint32_t cols[kMaxMembers]     = {};
    uint32_t rows[kMaxMembers]     = {};
    uint32_t rows_alt[kMaxMembers] = {};
    uint8_t  n           = 0;
    uint8_t  layer       = 0xFF;
    Severity severity    = Severity::REQUIRED;
};

struct BindingSpec {
    static constexpr uint32_t kMaxPerLayer = 32;
    static constexpr uint32_t kMaxGroups   = ModelHParams::kMaxLayers;

    // Zeroes only the live parts. Deliberately NOT "BindingSpec{}" assigned into an
    // existing object: that constructs a whole spec on the stack and memcpys from it,
    // which gave build_binding_spec a 115 KiB frame -- measured, not guessed, with
    // -fstack-usage -- and a segfault at a 96 KiB stack. build_binding_spec takes an
    // out-parameter precisely so the caller owns the storage; reintroducing a
    // temporary of the same size defeats the point of the signature.
    void reset() noexcept {
        n_model         = 0;
        n_groups        = 0;
        n_layer_entries = 0;
        for (uint32_t l = 0; l < ModelHParams::kMaxLayers; ++l) n_layers[l] = 0;
    }

    TensorRequirement model[kMaxPerLayer] = {};
    uint32_t          n_model             = 0;

    TensorRequirement layers[ModelHParams::kMaxLayers][kMaxPerLayer] = {};
    AnyOfGroup        groups[kMaxGroups] = {};
    uint32_t          n_groups          = 0;
    uint8_t           n_layers[ModelHParams::kMaxLayers]             = {};
    uint32_t          n_layer_entries                  = 0;

    bool add_model(const char* name, TensorRole role, Severity sev,
                   uint32_t cols, uint32_t rows) noexcept {
        if (n_model >= kMaxPerLayer) return false;
        TensorRequirement& r = model[n_model++];
        fill(r, name, role, sev, cols, rows, false);
        return true;
    }

    bool add_layer(uint32_t l, const char* name, TensorRole role, Severity sev,
                   uint32_t cols, uint32_t rows) noexcept {
        if (l >= ModelHParams::kMaxLayers || n_layers[l] >= kMaxPerLayer) return false;
        TensorRequirement& r = layers[l][n_layers[l]++];
        fill(r, name, role, sev, cols, rows, true);
        r.layer = static_cast<uint8_t>(l);
        return true;
    }

    bool add_group(uint32_t l, Severity sev, const char* a, const char* b,
                   const char* c = nullptr) noexcept {
        if (n_groups >= kMaxGroups) return false;
        AnyOfGroup& g = groups[n_groups++];
        const char* src[3] = {a, b, c};
        for (uint32_t i = 0; i < 3 && src[i]; ++i) {
            std::size_t k = 0;
            for (; src[i][k] && k + 1 < sizeof(g.name[i]); ++k) g.name[i][k] = src[i][k];
            g.name[i][k] = '\0';
            ++g.n;
        }
        g.layer    = static_cast<uint8_t>(l < 255 ? l : 254);
        g.severity = sev;
        return true;
    }

    uint32_t total() const noexcept {
        uint32_t n = n_model;
        for (uint32_t l = 0; l < ModelHParams::kMaxLayers; ++l) n += n_layers[l];
        return n;
    }

private:
    static void fill(TensorRequirement& r, const char* name, TensorRole role,
                     Severity sev, uint32_t cols, uint32_t rows, bool indexed) noexcept {
        std::size_t i = 0;
        if (name) {
            for (; name[i] && i + 1 < sizeof(r.name); ++i) r.name[i] = name[i];
        }
        r.name[i]  = '\0';
        r.role     = role;
        r.severity = sev;
        r.want_cols = cols;
        r.want_rows = rows;
        (void)indexed;
    }
};

// ============================================================================
// Enumerate the declaration for one model, one requirement at a time.
//
// This is the single source of truth. `build_binding_spec()` below fills an array
// with it and `check_binding_spec()` compares it to a file; both go through this
// function, so the two cannot disagree about what a model must contain.
//
// A VISITOR rather than an array because the full declaration is about 1 MiB
// (256 layers x 32 entries x ~112 B) and it was briefly built on the stack inside
// MokshaEngine::open() -- which would have blown the 1 MiB default Windows thread
// stack on the first model with enough layers. Enumerating on the fly keeps open()'s
// frame flat, and the array remains available for callers that want to inspect the
// whole thing (Gate AD does).
//
// `visit` is called as visit(TensorRequirement) and visit_group(AnyOfGroup).
// Returns false only if the hyper-parameters are unusable (no layers, no d_model).
// ============================================================================
struct RequirementSink {
    // Both may be null: a caller that only wants one of them can ignore the other.
    void (*on_tensor)(void* ctx, const TensorRequirement&) noexcept = nullptr;
    void (*on_group)(void* ctx, const AnyOfGroup&) noexcept          = nullptr;
    void* ctx = nullptr;
    // Aggregate initialisation order is positional and two of these are function
    // pointers, so a silent transposition would still compile. It is written out
    // here rather than left to the reader.
};

bool enumerate_binding_requirements(const GgufReader& gguf, const ModelHParams& hp,
                                    bool stream_dense_ffn,
                                    const RequirementSink& sink) noexcept;

// ============================================================================
// The declaration for one model.
//
// This REPLACES the sequence of bind call sites as the authoritative statement of
// what must be in the file. The bind call sites still do the binding -- but each
// one now registers its own requirement, so the two cannot drift: a tensor that
// is bound without a requirement fails the spec-vs-binding cross-check, and a
// requirement without a binding fails the requirement check. Both directions are
// asserted in Gate AD.
//
// `stream_dense_ffn` is passed because a streamed dense FFN deliberately binds
// metadata only (ptr stays null while the bytes are read per-layer); the
// requirement for such a layer is "the tensor exists in the index", not "its
// bytes are resident".
// ============================================================================
bool build_binding_spec(const GgufReader& gguf, const ModelHParams& hp,
                        bool stream_dense_ffn, BindingSpec* out) noexcept;

// ============================================================================
// Check a declaration against a file.
//
// Returns the number of REQUIRED entries that are absent or misshapen. TOLERATED
// and OPTIONAL misses do not fail the call; the caller inspects `out` to report
// them. `first_detail` receives a static description of the first REQUIRED
// failure, suitable for moksha_last_error().
//
// This is a pure function of (file index, hyper-parameters, declaration): it
// touches no arena, allocates nothing, and reads no tensor bytes. That is what
// lets Gate AD drive it with hand-built declarations for tensors no fixture
// contains, instead of needing a fixture for every failure mode.
// ============================================================================
uint32_t check_binding_spec(const GgufReader& gguf, const BindingSpec& spec,
                            ResolvedRequirement* out, uint32_t out_cap,
                            const char** first_detail) noexcept;

// The same check without materialising the declaration: walks the enumeration and
// reports the first REQUIRED failure. This is what MokshaEngine::open() calls, so
// that the open path carries no large object; check_binding_spec() is the array form
// and exists for callers -- and gates -- that want every outcome at once.
//
// `out_name`/`out_role`/`out_state` receive the first failure, or are left untouched
// when the return value is 0.
struct RequiredFailure {
    char       name[96]  = {};
    TensorRole role      = TensorRole::Q_PROJ;
    bool       present   = false;   // true = present but misshapen
};
uint32_t check_required_tensors(const GgufReader& gguf, const ModelHParams& hp,
                                bool stream_dense_ffn,
                                RequiredFailure* first) noexcept;

} // namespace moksha

#endif // MOKSHA_VM_BINDING_SPEC_H
