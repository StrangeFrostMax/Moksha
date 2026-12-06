# AGENTS_VULKAN — building Moksha's Vulkan backend without breaking it

**Audience:** a coding agent (or a human) working on this checkout with a local GPU.
**Scope:** how to build, verify and then *extend* `src/kernels/vulkan/`.
**Line numbers** below are from commit `5dd5a28` and will drift. **Symbol names will not —
trust the symbol, re-grep the line.**

---

## 0. Read this before you type anything

Three facts decide almost every mistake made here. They are not obvious from the code.

1. **There is no Vulkan SDK, and that is deliberate.** The tree ships no `vulkan.h`, links no
   loader, and compiles no shader at build time. `src/kernels/vulkan/vk_loader.cpp` re-declares
   the C ABI it needs (`VkApplicationInfo`, `VkInstanceCreateInfo`, `vkCreateInstance`, …) and
   `dlopen("libvulkan.so.1")` / `LoadLibraryA("vulkan-1.dll")` at runtime. The compute shader is a
   pre-assembled SPIR-V 1.3 word array in `src/kernels/vulkan/vk_spirv_gemm.h`.
   **The build has zero GPU dependencies. It works on a machine with no GPU and no driver.**
   If you "fix" the build by adding `find_package(Vulkan)` you have regressed the project.

2. **A green build proves nothing about the GPU.** The Vulkan sources compile and link everywhere.
   `--vulkan-uma` then probes at runtime and, if the probe declines, execution silently continues
   on the CPU. That silence is the single biggest source of wasted work here.

3. **Two of three rasterisation APIs are not in this tree at all.** There is no ROCm/HIP backend
   and no DirectX/D3D12 backend — `grep -ri "rocm\|hip_\|d3d12"` over `src/` returns nothing for
   compute. Vulkan here is one narrow, iGPU-only, F32-only co-processor path. Do not begin a task
   on the belief that a HIP or D3D12 path exists to extend.

---

## 1. TL;DR — the five commands

```bash
# 1. Does this machine have a device the path would accept, and if not, why?
make build/bin/moksha-vk-probe && ./build/bin/moksha-vk-probe

# 2. Build everything (no GPU required, no SDK required)
make -j"$(nproc)"

# 3. Confirm you did not break the contract
make check

# 4. Confirm memory safety (required for any change that touches hand-rolled structs)
make check-asan

# 5. Confirm the prose still matches the code
./scripts/check_doc_claims.sh
```

If step 1 prints `[ FAIL ] libvulkan.so.1 not found`, stop and install a loader **before** reading
further — everything downstream will look like a code bug and will not be one.

---

## 2. Ground truth: how the path is wired

```
tools/moksha_cli.cpp  --vulkan-uma           → cfg.enable_vulkan_uma = true
src/vm/engine.cpp     engine::open()         → init_vulkan_uma(&vk_ctx_, arena_.base(), arena_.capacity())
src/kernels/vulkan/vk_loader.cpp             → dlopen loader, create 1.3 instance,
                                               enumerate ≤8 devices, pick one
src/kernels/vulkan/vk_uma_ctx.cpp            → import StaticArena via VK_EXT_external_memory_host,
                                               build pipeline from kMokshaSpirvUmaGemm
src/vm/engine.cpp     gemm_f32_batched()     → if should_offload_batch_to_uma(vk_ctx_, B) → dispatch
src/vm/engine.cpp     MoE router GEMM        → same test, same dispatch
```

The shader (`kMokshaSpirvUmaGemm`) is **F32 × F32 only**, `LocalSize = (64,1,1)`, one invocation
per output element, a plain scalar dot product, no shared memory, no barrier, no vector loads.

Both dispatch call sites additionally require `w.type == GgmlType::F32`. Real GGUF weights
(Q4_K / Q6_K / Q8_0) therefore **never** take the GPU path — only an F32 router or a small F32
tensor can. Do not expect `--vulkan-uma` to speed up a quantized model; it cannot today.

---

## 3. Build it

### Linux

```bash
# Runtime pieces only. `libvulkan-dev` (headers) is NOT needed and NOT used.
sudo apt install libvulkan1 mesa-vulkan-drivers    # AMD / Intel
# NVIDIA: the driver package provides its own ICD.
```

Then:

```bash
make -j"$(nproc)"
```

### Windows

The loader is `vulkan-1.dll`, shipped by the GPU driver. Nothing to install for the build; MSVC
needs no Vulkan SDK either. CMake is supported (`CMakeLists.txt`), and the probe is a target there
too:

```powershell
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target moksha-vk-probe
```

> Windows' default `rdbuf` is not UTF-8 for the probe's `printf` output. It only emits ASCII, so no
> action is needed — but do not add non-ASCII to it.

### What NOT to add

| Do not | Why |
| --- | --- |
| `#include <vulkan/vulkan.h>` | ends the zero-SDK property; the tree has no header |
| `target_link_libraries(... Vulkan::Vulkan)` | same; the loader is `dlopen`ed on purpose |
| `glslangValidator` / `glslc` in the build | SPIR-V is a checked-in word array |
| `find_package(Vulkan REQUIRED)` | makes a GPU a build prerequisite, which it is not |
| a `-lvulkan` in `LDFLAGS` | same |
| `#include <vulkan/vulkan.h>` in *tests* too | gate K and Gate AO must build with no ICD present |

### Optional: a Vulkan spec oracle for the agent (`mcp-Vulkan`)

When the question is "what is the real value of this `sType` / VUID / SPIR-V capability", you can
query the Khronos corpus directly instead of trusting a comment in the source:

```sh
git clone https://github.com/gpx1000/mcp-Vulkan   # Python, SQLite + FTS5
# then register docs-index/mcp_server.py as an MCP server (stdio), per its README
```

It indexes the whole Vulkan-Docs site and every refpage, and adds exact VUID lookup, extension
promotion/deprecation metadata, struct/enum field descriptions, SPIR-V opcode lookup, and a
`gpuinfo_client`/`profile_builder` pair that compiles a Vulkan Profile from real device reports on
`vulkan.gpuinfo.org`. Every answer is derived mechanically from the registry, which is the right
property for this tree.

Three caveats, all of them practical:
- **Not a build dependency, ever.** Dev-time only, same rule as the SDK.
- **No `LICENSE` file in that repo** as of 2026-12-06. Query it; do not copy code out of it.
- Its `profile_builder` is genuinely useful for us: feeding it reports for the target GPUs answers
  "is `VK_EXT_external_memory_host` actually exposed on gfx1030 / gfx1201, and does a
  `HOST_VISIBLE|DEVICE_COHERENT` heap exist" (traps T1 and T4) with data rather than a guess. That
  needs a machine with those cards; it cannot be answered from CI.

The offline substitute, which is what Gate AO uses and what you should reach for first, is the
`VkStructureType` enum in the published refpage —
<https://docs.vulkan.org/refpages/latest/refpages/source/VkStructureType.html> — and
`vulkan_core.h` in `KhronosGroup/Vulkan-Headers`.

---

## 4. Verify it — and know what the verification is worth

| Step | Command | What a pass actually proves |
| --- | --- | --- |
| Compiles | `make -j"$(nproc)"` | the hand-rolled structs still typecheck. Nothing else. |
| Contract | `make check` | 42 gates, incl. Gate K (expert affinity) and Gate AG (binder vs `tools/*.cpp`). **Runs with no device.** |
| Safety | `make check-asan` | no UB/overflow in the C-ABI structs you touched — with **no driver** in the loop |
| Prose | `./scripts/check_doc_claims.sh` | doc counters still match the binary list |
| Device | `./build/bin/moksha-vk-probe` | a device exists and whether the gate would accept it |
| **Actual compute** | *nothing in this repo* | — |

**There is no test in this tree that has ever proven the Vulkan path computes correct numbers.**
`tests/test_gateK_vulkan_expert_affinity.cpp` says so in its own header, and
`VulkanExpertAffinity::device_ready()` in `src/kernels/vulkan/vk_expert_affinity.cpp` returns
`false` unconditionally with the note "Returning false here is what keeps every call on the CPU
path and therefore keeps results correct today."

So: **never claim a Vulkan change is correct because `make check` passed.** It passed before your
change for the same reason. Say plainly that the device path is unverified unless you ran it.

There is also **no counter for GPU dispatches** in the engine. `stats_.gpu_dispatches` exists only
in `VulkanExpertStats` (`vk_expert_affinity.h`), and the expert path never runs. So if you are
asked "is the GPU being used", the honest answer today is: run the probe, and add a counter before
quoting anything.

---

## 5. The traps. Each one has cost someone a day.

### T1 — `deviceType == 1` excludes every discrete GPU

`vk_uma_ctx.cpp`, in the device-selection loop:

```cpp
const bool is_igpu = (props.deviceType == 1);   // 1 = INTEGRATED_GPU
...
ctx->unified_memory = is_igpu;
```

and

```cpp
bool should_offload_batch_to_uma(const VulkanUmaContext& ctx, uint32_t batch_tokens) {
    return ctx.available && ctx.unified_memory && ctx.external_host_mem && ...
}
```

Discrete cards report `deviceType == 2`. **On an RX 6700 XT, RX 9070 XT, RTX 4090 or Arc A770
the GPU path is dead before any driver feature is consulted.** Vulkan runs on those cards fine;
Moksha simply never asks them to do anything. If a user says "the GPU isn't being used", this is
the answer, and it is not a driver problem.

### T2 — the selection loop prefers an iGPU and `break`s

`if (is_igpu) break;` — the first integrated device wins and the scan stops. On a laptop with an
iGPU **and** a discrete card, the discrete card is never considered; on a headless box where an
iGPU enumerates second, a discrete device may be selected with `unified_memory = false`, i.e. an
armed-looking context that can never dispatch. Re-run the probe with the target GPU forced
(`VK_ICD_FILENAMES` / `VK_LOADER_DRIVERS_SELECT`) when diagnosing this.

### T3 — a hand-rolled `VkPhysicalDeviceProperties` you must not "clean up"

`vk_uma_ctx.cpp` declares:

```cpp
struct VkPhysicalDeviceProperties {
    uint32_t apiVersion, driverVersion, vendorID, deviceID, deviceType;
    char     deviceName[256];
    uint8_t  uuid_limits_sparse[600];   // really pipelineCacheUUID[16] + limits + sparseProperties
};
```

Verified against the spec layout: `deviceType` is at offset 16 and `deviceName` at 20 in **both**,
so the fields actually read are read correctly — the struct is merely 60 bytes oversized at the
tail, which is harmless because the driver writes 816 bytes into it. **The consequence that does
bite is that `limits` is an opaque blob: you cannot read `maxStorageBufferRange` out of it by
name.** To read a limit you must define a named struct with exact padding. `limits` starts at
byte 292 (verified), and within it `maxStorageBufferRange` sits at word **80** (↔ blob offset
292 + 320 = 612; verified by computing the spec field layout, with the one unknown being
`sparseProperties`' 20-byte tail *after* `limits`, which does not affect this offset).

**Two rules, both learned the hard way:**
- Derive each offset from the spec's declared order, and **check it with a `static_assert` on a
  fully-specified struct** — do not type a number you have not computed.
- Never "tidy" the blob into a *partial* struct with guessed offsets. The driver writes all 816
  bytes regardless of how much of the struct you declared; a short, wrongly-padded struct means the
  driver overruns your stack frame and ASan cannot see it, because the write is inside the driver.

### T4 — no flush/invalidate exists, and `HOST_COHERENT` is mandatory

Memory-type selection requires `(flags & 0x06) == 0x06`, i.e. `HOST_VISIBLE | HOST_COHERENT`.
There is **no** `vkFlushMappedMemoryRanges` and **no** `vkInvalidateMappedMemoryRanges` anywhere in
the tree (verified by grep). A host-visible-but-not-coherent memory type is therefore rejected
today — correctly, because the code has no way to make it safe. If you add non-coherent memory
support you must add both calls in the same change, or you will read stale weights and produce
plausible-but-wrong logits.

This matters **specifically for Resizable BAR work**: a large-BAR heap being `HOST_VISIBLE |
DEVICE_LOCAL` says nothing about coherence. Check the flag before believing it.

### T5 — `kMinSpecStorageRange` is a cap, not a limit

```cpp
constexpr size_t kMinSpecStorageRange = 128ULL << 20;  // Vulkan spec FLOOR for maxStorageBufferRange
...
wb <= kMinSpecStorageRange && xb <= kMinSpecStorageRange && yb <= kMinSpecStorageRange
```

The comment is right — 128 MiB is the **floor** the spec guarantees. Using it as a **ceiling**
means any GEMM whose operand exceeds 128 MiB silently falls back to the CPU, on *every* device,
including ones that advertise far more. This is a real bug and the cheapest correct fix in the
file: read `maxStorageBufferRange` from `VkPhysicalDeviceLimits` (see T3) and store it in the
context.

### T6 — a dispatch is fully synchronous

Every call does `vkUpdateDescriptorSets` + record + `vkQueueSubmit` + **`vkQueueWaitIdle`**. There
is no ring of command buffers, no fences, no pipelining. Any expectation of overlap with CPU work
is wrong; any change towards pipelining must keep a single-token `B < crossover_batch_n_star` path
bit-identical.

### T7 — F32 only, and both call sites check it

`engine.cpp` guards with `w.type == GgmlType::F32` (generic batched GEMM) and
`lb.w_router.type == GgmlType::F32 && !lb.w_router.hadamard_fwd` (MoE router). The shader has no
dequant of any kind. "Make it faster" for a Q4_K model is not a tuning task, it is a new kernel
plus a dequant design, and the result will not be bit-identical unless the integer path is exact.

### T8 — `--vulkan-experts` does not exist

`vk_expert_affinity.{h,cpp}` is written but never instantiated from the CLI, and
`device_ready()` returns `false` unconditionally. `docs/VULKAN_EXPERT_AFFINITY_TODO.md` §3.5 is
the handoff. Do not add the flag before the mirror is bound to a descriptor set — a flag that does
nothing is exactly the failure mode that document exists to prevent. Note `docs/USER_GUIDE.md`
§22 still describes those flags as if they existed; that is a known doc bug, tracked in
`docs/TEST_PLAN_AND_STATUS.md` (D3).

### T9 — there are no validation layers anywhere (and this has already cost us)

`grep -i "VK_LAYER\|validation"` over `src/`, `tools/`, `tests/` returns nothing. Everything in
`vk_uma_ctx.cpp` is hand-written `sType` integers (buffer = 12, device = 3, descriptor write = 35,
…). One wrong integer is an `INVALID_STRUCTURE_TYPE` the driver may ignore rather than reject.

**This is not hypothetical.** On 2026-12-06 the buffer path was found chaining
`1000072001` — `VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_**IMAGE**_CREATE_INFO` — into a
`VkBufferCreateInfo`, where the correct value is `1000072000`. It compiled, passed all 42
device-free gates, and was invisible on hardware without a layer, because
`VkExternalMemoryBufferCreateInfo` and its image sibling are both 24 bytes with identical
`(sType, pNext, handleTypes)` layout: the assignment type-checks whatever the number is. A driver
that ignores the unrecognized struct creates a *non-external* buffer, and the host-pointer import
then has nothing valid to bind to — one more silent reason the zero-copy path may never have armed.

Two things now stand in for the missing layer:

- **`Gate AO`** (`tests/test_gateAO_vulkan_struct_constants.cpp`, 41 checks) pins every constant
  against the Khronos registry, cross-checks the buffer chain through the typed struct, and
  **re-scans the sources so a new hardcoded `sType` cannot be added without being pinned**. It was
  verified able to fail by reverting the constant (2 checks fail) and by changing a literal
  (2 checks fail). Extend it when you add a struct.
- **Phase A of any device work** should be a run under `VK_LAYER_KHRONOS_validation`: set
  `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation` in the environment and the loader enables it
  with no code change. If layers are not installed, install `vulkan-validationlayers` first.
  Adding `enabledLayerCount` support to the loader is acceptable **only** if it is env-gated and
  defaults to off.

Rule that follows: **never introduce an `sType` as a bare literal.** Name it as a `kVkStructureType*`
constant in `vk_loader.h` (where Gate AO can assert it) or add it to `kPins` with a comment. A
number typed inline is a number nothing checks.

### T10 — the arena must stay page-aligned

The import path requires the host pointer and size to be aligned to `minImportedHostPointerAlignment`
(at least 4096, possibly larger, read from `VkPhysicalDeviceExternalMemoryHostPropertiesEXT`).
`StaticArena` gets this from `pal::vm_alloc` → `mmap` (page-aligned) plus `align_up(capacity,
kSectorSize)`. **Do not introduce a `malloc`-based arena or a sub-allocated base pointer** for the
Vulkan path; it will fail the alignment check and silently fall back to CPU. If you need a
sub-range, round it up to the required alignment rather than passing the raw pointer.

### T11 — `-Werror` and the stale-binary trap

`CXXFLAGS` includes `-Wall -Wextra -Werror`. A build that *fails* leaves the previous binary in
place, so `make check` then tests the **old** code and passes. Always check the build log before
trusting a gate run:

```bash
make -j"$(nproc)" 2>&1 | grep -E "error|Error" ; # empty means a real binary
```

---

## 6. Definitions of done

Pick the smallest one that satisfies the request. Do not silently do a bigger one.

### A. "Make sure it builds with Vulkan" (the common ask)

Done when: `make` clean under `-Werror`; `make check` green; `make check-asan` green;
`moksha-vk-probe` runs and its output is pasted into the report.
**Deliberately out of scope:** anything that touches the device. Say so in the report.

### B. "Make the decline visible" (smallest real code change)

Add a `const char* decline_reason` to `VulkanUmaContext`, set it at each `return false` in the
selection loop (discrete device / no `VK_EXT_external_memory_host` / no coherent memory type /
alignment), and print it once at open under the existing warnings channel. Gate it: extend Gate K
with checks that each reason string is reachable and that behaviour with no device is unchanged.
Still no device required — this is CI-provable.

### C. "Use my discrete card"

Larger than it looks. Requires (a) dropping the `deviceType == 1` test in favour of
`HOST_VISIBLE|DEVICE_LOCAL` heap detection, (b) device-local buffers with a staging path **or** a
verified large-BAR import, (c) the flush/invalidate pair from T4 for any non-coherent heap, (d) a
shader that can plausibly beat AVX2 — the current one cannot, it is one scalar dot product per
invocation with no shared memory. Expect to write tiled GEMM in SPIR-V. **Do not begin this
without measuring part B first**; otherwise there is no way to tell "no dispatch" from "slow
dispatch".

### D. "Make it faster"

Blocked on a counter. Add `gpu_dispatches` / `gpu_ns` to engine stats and print them before
optimising anything, or you cannot demonstrate that a change did anything.

---

## 7. Rules for agents working in this tree

1. **Never report an unmeasured number.** No "N× faster", no token rates, from a build that has
   not run here. State what could not be verified and why.
2. **Distinguish "compiles" from "runs" from "computes correctly".** They are three different
   claims and this subsystem has only ever earned the first.
3. **Don't claim a GPU capability is missing because a card is AMD.** The block on discrete AMD
   cards in this tree is `deviceType == 1` (T1), not the vendor.
4. **Opt-in only, default bit-identical.** Any new behaviour goes behind a config flag whose
   default reproduces current output exactly.
5. **Feature work ships with a gate.** Extend Gate K rather than adding an unguarded path.
6. **Never require the SDK** (§3).
7. **`make check` and `make check-asan` must both be green**, and `scripts/check_doc_claims.sh`
   must pass, before any PR.
8. **If you add a doc claim, make it mechanically checkable** — that script exists because prose
   silently rotted last time.

---

## 8. File map

| Path | Lines | Role |
| --- | --- | --- |
| `src/kernels/vulkan/vk_loader.h` | 69 | `VulkanUmaContext` fields, the two exported entry points |
| `src/kernels/vulkan/vk_loader.cpp` | 133 | dlopen / `LoadLibraryA`, instance creation, ABI declarations |
| `src/kernels/vulkan/vk_uma_ctx.cpp` | 822 | device selection, host-pointer import, pipeline, dispatch, CPU fallback |
| `src/kernels/vulkan/vk_spirv_gemm.h` | 208 | `kMokshaSpirvUmaGemm` + `validate_uma_spirv_module()` (offline SSA check) |
| `src/kernels/vulkan/vk_expert_affinity.{h,cpp}` | 280 + 468 | GPU half of expert balancing; `device_ready()` always false (T8) |
| `tools/moksha_vk_probe.cpp` | 363 | **this runbook's probe** — says why a device was declined |
| `tests/test_gateK_vulkan_expert_affinity.cpp` | — | expert-affinity gate; device-free by design |
| `tests/test_gateAO_vulkan_struct_constants.cpp` | — | **Gate AO** — pins every `sType` against the registry, re-scans sources (T9) |
| `docs/VULKAN_EXPERT_AFFINITY_TODO.md` | — | step-by-step handoff for the expert path (T8) |
| `docs/USER_GUIDE.md` §17, §24.5 | — | user-facing description; §22's flags do not exist (T8) |

Build files that must be kept in sync when adding a source or test:

- `Makefile`: `CORE_SRCS` (library), `TOOLS`, `TESTS`, the per-target link rules, and the `check`
  recipe — **four places**, and `scripts/check_doc_claims.sh` fails if the `check` recipe does not
  start each gate's own command line.
- `CMakeLists.txt`: `MOKSHA_SRCS` and the `foreach(t …)` gate list.
