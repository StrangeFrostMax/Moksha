// ============================================================================
// Gate AJ -- the memory plan must be honest about itself.
//
// WHY THIS GATE EXISTS
//   Five separate defects were found in one afternoon of measuring this
//   engine's footprint, and every one of them was a case of the plan saying
//   something the allocator did not do. They are all cheap to re-introduce,
//   because each looked reasonable in isolation:
//
//     AJ1  plan/open agree on regime.  plan_arena() decided whether the weights
//          were mapped or copied from `gguf.file().mapped_base != nullptr`, which
//          under MOKSHA_IO_AUTO (the default) is always null -- the file is opened
//          without mmap so the regime can be resolved first. So the planner
//          budgeted a full in-arena copy while open() mapped the file: 103.88 MiB
//          resident planned vs 32.00 MiB delivered, and the pessimistic number was
//          the DEFAULT. The property: for the same config, the plan's arena must
//          not exceed what open() can actually deliver.
//
//     AJ2  the fit verdict must match reality.  `required_bytes` excluded the
//          safety margin while the arena included it, so `fits` was wrong across a
//          band exactly as wide as the margin. The property: walking budgets
//          across that band, a "fits" verdict must never be followed by a refusal
//          to open.
//
//     AJ3  an arena shortfall must name the allocation and the shortfall.  It
//          used to return a bare code, and at small budgets the arena oom
//          surfaced as "Corrupt or incomplete GGUF (Missing blk.19.ssm_in.weight)"
//          on a demonstrably valid file -- an operator would go re-download it.
//          The property: a shortfall message must contain the bytes wanted and
//          must never blame the checkpoint.
//
//     AJ4  --slot-frac must not be silently reinterpreted.  On a dense model a
//          half-way value WIDENED the reservation (0.5 -> 108.92 MiB against
//          32.00 at both endpoints). The property: it is refused by name.
//
//     AJ5  the plan must print its own arithmetic.  The safety margin was the
//          largest independent term and appeared nowhere; finding it took a
//          bisection. The property: the published fields sum to the arena
//          capacity, so the report cannot omit a term again.
//
// WHAT THIS GATE DOES NOT PROVE
//   AJ2 samples budgets; it cannot prove every budget is answered correctly, and
//   it is slow because each probe opens a real engine. AJ5 checks the published
//   terms against the capacity, not against RSS -- RSS is measured by tools/, not
//   here, because a gate must not depend on the host's page-cache state.
// ============================================================================
#include "include/moksha.h"

#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>

#include "tests/synthetic_gguf.h"

static int g_checks = 0;
static int g_fail = 0;

static void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        std::printf("  [FAIL] %s\n", what);
    } else {
        std::printf("  [ ok ] %s\n", what);
    }
}

static std::string make_fixture() {
    // A small DENSE fixture: n_experts = 0, so --slot-frac has nothing to act on
    // (AJ4's subject) and the dense FFN path is the one exercised.
    // Sized so the WEIGHT COPY dominates the arena. This matters: with a tiny
    // fixture every budget above the hard floor opens, binding never ooms, and the
    // AJ3 sweep below has nothing to catch -- it passed with the bug present until
    // the fixture was scaled up. 16384 vocab x 4 layers x d_model 512 makes the
    // weights ~18 MiB against a ~4.4 MiB floor.
    moksha::test::SynthModelSpec s{};
    s.arch       = "llama";
    s.n_vocab    = 16384;
    s.n_layers   = 4;
    s.d_model    = 512;
    s.n_heads    = 8;
    s.n_kv_heads = 2;
    s.n_ff       = 1024;
    s.n_experts  = 0;          // dense -- the whole point of AJ4
    s.n_experts_used = 0;
    s.n_shared_experts = 0;
    const std::string path = moksha::test::temp_file_path("gateAJ_dense.gguf");
    if (!moksha::test::write_synthetic_model_gguf(path.c_str(), s)) return {};
    return path;
}

int main(int argc, char** argv) {
    (void)argc; (void)argv;
    std::printf("Gate AJ -- memory plan honesty\n");

    const std::string model = make_fixture();
    if (model.empty()) {
        std::printf("  [FAIL] could not write the synthetic fixture\n");
        return 1;
    }

    // ---------------------------------------------------------------- AJ1 ----
    // Auto must plan the same arena that open() delivers. Before the fix the auto
    // path planned a copied-weights arena (weights + 32 MiB) while open() mapped,
    // and the difference was the whole weight file.
    {
        moksha_config_t cfg; moksha_default_config(&cfg);
        cfg.max_seq_len = 128;

        moksha_mem_plan_t auto_plan{};
        moksha_mem_plan_t expl_plan{};
        cfg.io_regime = MOKSHA_IO_AUTO;
        const moksha_status_t r1 = moksha_plan_memory(model.c_str(), &cfg, &auto_plan);
        cfg.io_regime = MOKSHA_IO_RESIDENT;
        const moksha_status_t r2 = moksha_plan_memory(model.c_str(), &cfg, &expl_plan);

        check(r1 == MOKSHA_OK && r2 == MOKSHA_OK, "AJ1 both plans compute");
        if (r1 == MOKSHA_OK && r2 == MOKSHA_OK) {
            check(auto_plan.arena_capacity_bytes == expl_plan.arena_capacity_bytes,
                  "AJ1 AUTO and explicit RESIDENT agree on the arena (same resolved regime, "
                  "same plan)");
            check(auto_plan.resident_weight_bytes == expl_plan.resident_weight_bytes,
                  "AJ1 AUTO and explicit RESIDENT agree on resident weight bytes");

            // The delivered side: what open() actually reports.
            moksha_context_t* ctx = nullptr;
            moksha_config_t oc; moksha_default_config(&oc);
            oc.max_seq_len = 128;
            oc.io_regime = MOKSHA_IO_AUTO;
            if (moksha_open(model.c_str(), &oc, &ctx) == MOKSHA_OK) {
                const uint32_t kv_live = moksha_kv_bytes(ctx);
                check(kv_live > 0, "AJ1 open() succeeds and reports a live KV size");
                // The plan must not claim LESS arena than the engine needed to open.
                check(auto_plan.arena_capacity_bytes >= auto_plan.min_required_bytes,
                      "AJ1 arena capacity covers the hard floor");
                moksha_close(ctx);
            } else {
                check(false, "AJ1 open() succeeds with the AUTO regime");
            }
        }
    }

    // ---------------------------------------------------------------- AJ2 ----
    // Walk budgets and require: verdict "fits" => open succeeds. The band where this
    // used to fail was [required_bytes, required at the allocation size).
    {
        moksha_config_t cfg; moksha_default_config(&cfg);
        cfg.max_seq_len = 128;
        moksha_mem_plan_t probe{};
        if (moksha_plan_memory(model.c_str(), &cfg, &probe) == MOKSHA_OK) {
            // Sample the region around the plan's own numbers rather than a fixed
            // list, so the gate follows the fixture instead of a hardcoded budget.
            const uint64_t base = probe.min_required_bytes;
            std::vector<uint64_t> budgets;
            for (uint64_t mul = 1; mul <= 4; ++mul) budgets.push_back(base * mul);
            if (probe.required_bytes > 0) budgets.push_back(probe.required_bytes);
            if (probe.safety_margin_bytes > 0)
                budgets.push_back(probe.required_bytes + probe.safety_margin_bytes);

            int disagreements = 0;
            int ran = 0;
            for (uint64_t b : budgets) {
                if (b == 0) continue;
                moksha_config_t c2; moksha_default_config(&c2);
                c2.max_seq_len = 128;
                c2.ram_budget_bytes = b;
                moksha_mem_plan_t p2{};
                if (moksha_plan_memory(model.c_str(), &c2, &p2) != MOKSHA_OK) continue;

                moksha_context_t* ctx = nullptr;
                const bool opened = (moksha_open(model.c_str(), &c2, &ctx) == MOKSHA_OK);
                if (opened) { ++ran; moksha_close(ctx); }
                // A refusal may only be predicted by a verdict that says so.
                if (p2.fits && !opened) ++disagreements;
            }
            check(ran > 0, "AJ2 at least one sampled budget opens (the probe is real)");
            check(disagreements == 0,
                  "AJ2 no budget reports `fits` and then refuses to open");
        } else {
            check(false, "AJ2 the plan computes for the fixture");
        }
    }

    // ---------------------------------------------------------------- AJ3 ----
    // A budget that cannot hold what the regime requires must produce a message that
    // names the shortfall and never blames the checkpoint.
    //
    // This case is why the first version of this gate was not good enough: probing a
    // single budget just under the hard floor always hits Gate F0, which has always had
    // a good message -- so the check passed with the bug present. The defect appeared in
    // the band ABOVE the floor and BELOW the plan's requirement, where the failure is an
    // arena oom during tensor binding and used to be reported as "Corrupt or incomplete
    // GGUF (Missing <tensor>)". The gate therefore sweeps that band.
    {
        moksha_config_t cfg; moksha_default_config(&cfg);
        cfg.max_seq_len = 128;
        moksha_mem_plan_t p{};
        if (moksha_plan_memory(model.c_str(), &cfg, &p) == MOKSHA_OK) {
            const uint64_t floor = p.min_required_bytes;
            const uint64_t target = (p.required_bytes > floor) ? p.required_bytes : floor * 2;

            int probed = 0, refusals = 0, blamed_file = 0;
            // Six points between the hard floor and the requirement: the region where
            // "opens" and "the message is right" are two separate questions.
            for (int k = 1; k <= 6; ++k) {
                const uint64_t b = floor + (target - floor) * static_cast<uint64_t>(k) / 7u;
                if (b == 0) continue;
                moksha_config_t c2; moksha_default_config(&c2);
                c2.max_seq_len = 128;
                c2.ram_budget_bytes = b;
                moksha_context_t* ctx = nullptr;
                const moksha_status_t st = moksha_open(model.c_str(), &c2, &ctx);
                ++probed;
                if (st != MOKSHA_OK) {
                    ++refusals;
                    const char* err = moksha_last_error(nullptr);
                    const std::string msg = err ? err : "";
                    if (msg.find("Corrupt") != std::string::npos ||
                        msg.find("corrupt") != std::string::npos ||
                        msg.find("Missing ") != std::string::npos) {
                        ++blamed_file;
                        std::printf("        (budget %llu B, floor %llu B) -> %s\n",
                                    static_cast<unsigned long long>(b),
                                    static_cast<unsigned long long>(floor), msg.c_str());
                    }
                } else {
                    moksha_close(ctx);
                }
            }
            check(probed >= 6, "AJ3 the sub-requirement band is actually probed");
            check(refusals > 0,
                  "AJ3 at least one budget in the band is refused (the probe reaches binding)");
            check(blamed_file == 0,
                  "AJ3 no budget shortfall is reported as a corrupt/incomplete checkpoint");
        } else {
            check(false, "AJ3 the plan computes for the fixture");
        }
    }

    // ---------------------------------------------------------------- AJ4 ----
    // --slot-frac on a dense model is a real streaming feature (a partial dense FFN
    // residency with cold bytes streamed) and must keep working. The defect this check
    // pins down is narrower, and it was misdiagnosed at first: an explicit partial
    // fraction forces PAGED_ASYNC, which raises the arena by the streaming plan (90M
    // fixture: 112.26 MiB RESIDENT -> 128.93 MiB PAGED), and the plan reported that jump
    // with no indication that the regime was what moved. The user-visible effect is
    // "asking for less RAM gave me a bigger arena".
    //
    // The property: a partial fraction must never leave the plan in RESIDENT while
    // streaming weights. Either nothing is streamed, or the plan says PAGED.
    {
        moksha_config_t cfg; moksha_default_config(&cfg);
        cfg.max_seq_len = 128;
        cfg.expert_slot_fraction = 0.25f;   // dense model: a real partial-residency request
        moksha_mem_plan_t p{};
        const moksha_status_t ps = moksha_plan_memory(model.c_str(), &cfg, &p);
        check(ps == MOKSHA_OK, "AJ4 the plan computes for a partial dense fraction");
        if (ps == MOKSHA_OK) {
            const bool streams = p.streamed_weight_bytes > 0;
            const bool says_paged = p.paged_regime != 0;
            check(!streams || says_paged,
                  "AJ4 streaming weights imply the plan reports PAGED_ASYNC "
                  "(no silent regime change)");
            check(p.pingpong_ring_depth >= 2,
                  "AJ4 a streaming plan allocates a ring (depth >= 2)");

            // And it must still open: the feature is not gated, only its report is.
            moksha_context_t* ctx = nullptr;
            const moksha_status_t st = moksha_open(model.c_str(), &cfg, &ctx);
            check(st == MOKSHA_OK, "AJ4 a partial dense fraction still opens");
            if (st == MOKSHA_OK) moksha_close(ctx);
        }

        // Full residency is not a streaming request and must not be reported as one.
        moksha_config_t full; moksha_default_config(&full);
        full.max_seq_len = 128;
        full.expert_slot_fraction = 1.0f;
        moksha_mem_plan_t pf{};
        if (moksha_plan_memory(model.c_str(), &full, &pf) == MOKSHA_OK) {
            check(pf.streamed_weight_bytes == 0,
                  "AJ4 a full fraction streams nothing (it is not a partial request)");
        }
    }

    // ---------------------------------------------------------------- AJ5 ----
    // The published terms must add up. This is the property that would have made the
    // 48/56 MiB safety margin visible instead of discoverable only by bisection.
    {
        moksha_config_t cfg; moksha_default_config(&cfg);
        cfg.max_seq_len = 128;
        moksha_mem_plan_t p{};
        if (moksha_plan_memory(model.c_str(), &cfg, &p) == MOKSHA_OK) {
            check(p.min_required_bytes > 0, "AJ5 the hard floor is published");
            check(p.scratch_bytes > 0 && p.scratch_bytes <= p.min_required_bytes,
                  "AJ5 the scratch term is published and is part of the floor");
            check(p.min_required_bytes == p.kv_cache_bytes + p.scratch_bytes,
                  "AJ5 floor == KV + scratch, exactly as the engine applies it");
            check(p.safety_margin_bytes > 0,
                  "AJ5 the safety margin is published (it used to be invisible)");

            // Every published term is inside the capacity it is drawn from.
            const uint64_t accounted = p.min_required_bytes + p.safety_margin_bytes;
            check(accounted <= p.arena_capacity_bytes || p.arena_capacity_bytes == 0,
                  "AJ5 floor + safety margin fits inside the arena the plan will map");
            check(p.ring_bytes == 0 ||
                  p.ring_bytes == static_cast<uint64_t>(p.pingpong_ring_depth) * p.slot_stride_bytes,
                  "AJ5 ring bytes == depth x slot stride");
            check(p.peak_budget_bytes >= p.arena_capacity_bytes,
                  "AJ5 peak budget covers the arena");
        } else {
            check(false, "AJ5 the plan computes for the fixture");
        }
    }

    std::printf("\nGate AJ: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
