# TODO — GPU half of activation-aware expert balancing

**Status: PARTIALLY IMPLEMENTED, NOT VALIDATED ON HARDWARE.**
Code: [`src/kernels/vulkan/vk_expert_affinity.{h,cpp}`](../src/kernels/vulkan/vk_expert_affinity.cpp).
Search the tree for the tag **`MOKSHA_TODO_VULKAN_EXPERT`** — every incomplete or unverified
piece carries it, at the exact line where the work belongs.

This document exists so that the next person (or agent) can finish the feature without
reverse-engineering what was already decided and why. It states plainly what is done, what is
stubbed, what cannot be answered without a device, and how to prove the result.

---

## 1. What "the GPU half" means here, and why the design is constrained

The CPU half (shipped in v1.6.0) decides **which expert stays resident**. The GPU half decides
**which device executes that expert's GEMM**. Two hard constraints shape it:

1. **The Vulkan path can only see the imported host arena.** `VK_EXT_external_memory_host` imports
   one contiguous range (the `StaticArena`). Quantized expert weights live in a GGUF mapping,
   outside that range, so a GPU-routed expert must first be **dequantized into an arena-resident
   F32 mirror**.
2. **The only shader in the tree is F32 × F32** (`kMokshaSpirvUmaGemm`, `src/kernels/vulkan/`,
   pre-assembled SPIR-V 1.3, no glslang dependency). There is no quantized GEMV shader and writing
   one is a separate project.

**Consequence, stated honestly:** a F32 mirror is **not bit-identical** to the quantized integer
path. So the GPU half is gated behind `--vulkan-experts-approx`, and without that flag the
constructor **refuses to enable** (returns `false`). The 0-byte determinism guarantee enforced by
`Gate B` and `Gate J` is never weakened; an approximate run must also expose a distinct route
digest so it cannot be mistaken for an exact one.

---

## 2. Done and gated (works today, no device needed)

Covered by `Gate K` (`tests/test_gateK_vulkan_expert_affinity.cpp`):

| Item | Where |
| :--- | :--- |
| Mirror budget math + `plan_mirror_bytes()` so `--plan` can report cost before `open()` | `VulkanExpertAffinity::plan_mirror_bytes` |
| Refusal when `approx_allowed == false` (never a silent approximation) | `init()` |
| Arena allocation failure → feature cleanly off, no partial enable | `init()` |
| Heat-ranked hot-set selection with promote/demote hysteresis | `refresh_hot_set()` |
| Refresh cadence (bounded dequantize cost) | `cfg.refresh_interval` |
| COPE crossover gate (`matched_tokens < min_batch_tokens` → keep on CPU) | `should_dispatch()` |
| Deterministic CPU reference implementation of the routed GEMM (the oracle the device must match) | `cpu_reference_expert()` |
| Forced CPU fallback whenever anything is missing — never wrong results, never a crash | `execute_expert_moe()` |
| `device_ready()` returns `false` until mirrors are actually bound | `device_ready()` |

The CPU reference is deliberately the simplest correct implementation (naive triple loop). It is
not fast; its job is to be an unambiguous oracle.

---

## 2b. Engine wiring status

The *mirroring* half is now wired: `PhysicalStore::set_expert_mirror()` accepts an
`VulkanExpertAffinity*`, and `release_layer_leases()` calls `mirror_expert()` when one is attached.
The engine still does not instantiate it, because `device_ready()` is `false` and configuration
plumbing does not exist yet — so nothing changes at runtime, and `make check` stays byte-identical
with the feature off. That ordering is deliberate:

* `device_ready()` returns `false` today, so wiring it into `moe_exec.cpp` would add a call per
  expert that always falls through to the CPU — cost without benefit on the hot path.
* Exposing `--vulkan-experts` before §3.3 lands would ship a flag that does nothing, which is how
  users end up believing a feature works.

Wire the lifecycle (`Engine::open` / `Engine::close`, config plumbing from
`moksha_config_t`) **together with** §3.3, not before.

---

## 3. TODO — in dependency order

### 3.1 Wire the dequantize step — **DONE** (no device required)

`VulkanExpertAffinity::mirror_expert()` dequantizes an expert's gate/up/down into its F32 mirror
via `KernelTable::dequant_row`, laying them out `[gate][up][down]` with 256 B padding so every
offset satisfies `minStorageBufferOffsetAlignment`. It is hooked into
`PhysicalStore::release_layer_leases()` — the point where the weights are still resident in a slot
and the lease is about to drop, so the copy needs no second disk read and cannot race a reclaim.

- [x] Row-loop dequantize for all 22 `GgmlType` formats (no new numerics).
- [x] 256-byte-aligned `gate_off` / `up_off` / `down_off` inside the mirror region.
- [x] `stats_.mirror_refresh_bytes` accounting.
- [x] Refuses experts outside the hot set, and refuses on geometry disagreement — a slot is either
      fully mirrored or not mirrored at all, never half-filled.
- [x] **`Gate K9`** proves the mirror is bit-identical to an independent `dequant_row` of the same
      GGUF, and catches a mis-strided read (verified by injecting a one-row shift).
- [x] **Geometry contract validated against `ne[]` (Gate K10).** `ExpertSlice` now carries
      `rows`/`cols` taken from the real tensor metadata (`rows = ne[1]`, `cols = ne[0]`), and
      `ExpertIndex::init()` rejects any slice whose `rows`/`cols` or implied byte length disagree
      with the assumed `[n_ff][d_model]` (gate/up) / `[d_model][n_ff]` (down) convention. A
      transposing or ragged arch now fails at load instead of silently producing garbage.
      Verified on a real MoE checkpoint (`ffn_gate_exps`/`ffn_up_exps` = `ne=[768,2048,2]`,
      `ffn_down_exps` = `ne=[2048,768,2]`, i.e. exactly this convention), and Gate K10 proves the
      guard has teeth: with the check disabled, the transposed fixture is accepted and K10 fails.

### 3.2 Give the mirror a descriptor (blocks all device work — still open)

`init()` documents the blocker: `vk_uma_ctx.cpp` enforces the spec *floor* of
`maxStorageBufferRange` (128 MiB) per descriptor, and any real mirror exceeds it.

- [ ] Either import a **second** host buffer for mirrors with its own descriptor set, or
- [ ] Use dynamic-offset descriptors chunked under the adapter's real
      `maxStorageBufferRange` (query `VkPhysicalDeviceLimits`, do not hardcode 128 MiB).
- [ ] Flip `device_ready()` to `vk_->pipeline_ready && mirror_bound_`.

### 3.3 The dispatch itself (`execute_expert_moe`, device branch)

Recommended first step — **offload only `down`**, because:

* it needs no new shader,
* no readback (the input `mid` is already on the CPU),
* for small `d_model` it is where the arithmetic intensity actually is.

Then, in order:

- [ ] `down` only: dispatch `kMokshaSpirvUmaGemm` with `M=d_model, N=n_matched, K=n_ff`,
      barrier COMPUTE → HOST, accumulate `y += w * down`.
- [ ] `up` + `gate`: dispatch twice, then either
      (a) a new pre-assembled SPIR-V elementwise `silu(g)*u` module, or
      (b) readback + CPU activation (simple, costs `2 * n_ff` floats per expert per batch).
- [ ] Set `stats_.gpu_dispatches++` and return `true` only on a real successful submission.
- [ ] Keep `return false` on ANY error — the caller's CPU path is always correct.

### 3.4 Validation (the part that makes it true)

- [ ] On UMA hardware (Intel 135H / 235U Xe-LPG, Adreno, Mali): compare device output against
      `cpu_reference_expert()` on the same mirror. Report max abs error, not "looks right".
- [ ] Measure the COPE crossover `N*` for real instead of the inherited guess. The existing
      heuristic in `vk_uma_ctx.cpp` (`24` / `16` / `32` / `128` by device class) is a starting
      point, not a measurement.
- [ ] Report tok/s at B = 1, 8, 16, 32, 64 for CPU vs device, with the mirror cost amortized.
      **Do not** put a speedup number in the README before this exists.
- [ ] Confirm the approximate path's route digest differs from the exact path's (it should — it is
      different arithmetic) and document that in `docs/SERVER.md` / `USER_GUIDE.md` §24.

### 3.5 CLI + docs

- [ ] `--vulkan-experts <K>` and `--vulkan-experts-approx` in `tools/moksha_cli.cpp` and
      `tools/moksha_serve.cpp` (parse only; they must be rejected with a clear message until 3.3
      lands, so nobody believes the flag does something).
- [ ] `--plan` should print `mirror_bytes` from `plan_mirror_bytes()`.
- [ ] `moksha_stats_t`: expose `vk_expert_dispatches` / `vk_expert_fallbacks`.
- [ ] Update the research-backlog row for *activation-aware CPU/GPU expert balancing* from
      "CPU half" to "both halves" **only when 3.4 has numbers**.

---

## 4. Traps already discovered (do not re-learn these)

1. **Do not return `true` from the device branch without dispatching.** It would produce silently
   wrong logits — the exact failure mode this project refuses to ship. The stub returns `false`
   on purpose.
2. **Pins/leases starve pools.** In the CPU half, unbounded pinning *raised* misses from 411 to
   534 at 15% residency, and hard-excluding leased slots regressed 425 → 510. Expect the same
   class of problem here: a mirror budget that is "free" on paper can evict the very experts the
   GPU path was going to accelerate. Measure, do not assume.
3. **`policy_votes` is hardcoded `true`** by `moe_exec`. An admission-style check keyed on it never
   fires (that bug shipped and was caught only by a gate asserting a non-zero delta). Check
   preconditions against real state, not against a flag that is always the same value.
4. **The arena is frozen after `open()`.** Mirrors must be allocated during `init()`, sized from
   `plan_mirror_bytes()`, or the whole approach fails at the first refresh.
5. **No exceptions.** Every failure path in this file is `return false` / clean shutdown.

---

## 5. Definition of done

- [ ] `device_ready()` can return `true` and a test exercises the device path on CI-visible
      hardware (or is explicitly skipped with a printed reason, like `Gate I` on Windows).
- [ ] Device vs CPU-reference max-abs-error reported in the gate output.
- [ ] A measured `N*` and a tok/s table exist in the docs.
- [ ] Zero `MOKSHA_TODO_VULKAN_EXPERT` tags remain in the device branch (they may remain on
      platform-specific caveats).
- [ ] With `--vulkan-experts 0` (default), behaviour is byte-identical to v1.6.0 — already true,
      keep it that way.
