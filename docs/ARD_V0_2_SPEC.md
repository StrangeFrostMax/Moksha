# Activation Relevance Directory (ARD)

**Concept specification / research proposal**  
**Status:** Exploratory; unvalidated hypothesis  
**Version:** 0.2 (redesigned proposal; mathematical and hardware claims flagged for validation)  
**Date:** 1 December 2026

---

## 1. Executive summary

The **Activation Relevance Directory (ARD)** is a compact metadata structure accompanying a dense neural network. It tracks input-dependent activity and estimated computational relevance of regions as information propagates through the network.

The full model architecture and parameters remain intact. The directory may help identify computation that is exact-zero, safely bounded, statistically low-contribution, uncertain, or worth evaluating. Dormant regions remain available and can be reconsidered.

The central hypothesis is:

> Dense neural networks may contain substantial input-dependent computational redundancy. A compact, resident relevance directory, updated during computation, may estimate which regions need to participate in a particular forward pass and reduce the computational footprint without permanently modifying the model architecture or parameters.

**ARD v0.2 narrows the original proposal.** The persistent predictive directory is not assumed to be necessary or profitable. Research must first establish whether exact-zero marking, cheap certificates, and stateless screening can identify meaningful opportunities. Stateful prediction is a later track and must demonstrate incremental benefit over simpler methods.

ARD is **not a claim of novelty, accuracy, or speedup**. Conditional computation, activation sparsity, dynamic structured sparsity, and predictive skipping have substantial prior art. The research question is whether the specific combination of resident relevance state, continuous updates, confidence, predictive relevance, and reactivation/reassessment provides additional measurable value.

## 2. Goals

### 2.1 Primary goals

- Track compact input-dependent activity/relevance metadata for computational regions.
- Produce activity metadata while activations are already being calculated, where practical.
- Distinguish exact-zero opportunities, mathematically bounded omission, statistical screening, and prediction.
- Estimate contribution or downstream relevance rather than using activation magnitude as a sufficient criterion.
- Preserve the complete model and permit dormant regions to reactivate.
- Measure actual omitted work, memory traffic, overhead, quality impact, and wall-clock benefit.
- Compare every dynamic method with simple static compute-reduction baselines at matched measured latency or compute budget.

### 2.2 Non-goals

- Permanent pruning or deletion of parameters.
- Replacing dense models with a fixed sparse model.
- Defining ARD as an MoE router or expert-selection system.
- Assuming small activation means small contribution.
- Treating stochastic audits as a complete safety guarantee.
- Claiming a universal sparsity threshold or speedup.
- Prescribing a particular inference engine, programming language, processor, or deployment platform.

## 3. Terminology

| Term | Definition |
|---|---|
| Computational region | A structured group of activation dimensions, neurons, channels, matrix tiles, or operations that can be selected as a unit. |
| Activity | A descriptor of current activation magnitude, distribution, or exact-zero state. |
| Contribution | The actual or estimated effect of a region on a downstream result. |
| Influence / sensitivity | Estimate of how perturbations in a region affect later outputs. |
| Relevance | Combined estimate of whether computation for a region is necessary or materially useful for the current input. |
| Directory | Compact metadata containing activity/relevance state, optional confidence, prediction, and history. |
| Dormant candidate | Region estimated to be low relevance. This is not proof of irrelevance or permanent deletion. |
| Uncertain | Evidence is insufficient to justify omission. |
| Oracle analysis | Retrospective analysis using full computation to determine actual contribution/relevance. Not available to a real online decision. |
| Certificate | A mathematically valid bound that supports an omission decision under stated assumptions. |
| Statistical screen | A calibrated predictor of low contribution, not a deterministic guarantee. |
| Reassessment | Re-evaluation of previously dormant regions to reduce stale-state and blind-spot risk. |

## 4. Revised conceptual architecture

ARD v0.2 separates three research tracks instead of bundling all mechanisms:

```text
                    Full dense model
                           |
                           v
                 Activation production
                           |
          +----------------+----------------+
          |                |                |
          v                v                v
     Track A            Track B            Track C
  Exact activity     Stateless screen    Persistent state
  /zero metadata     + certificates      + prediction
          |                |                |
          v                v                v
   Exact-zero skip   Bounded/statistical  History, confidence,
   (if layout allows)  candidate omission  reassessment, recovery
          |                |                |
          +----------------+----------------+
                           |
                           v
                  Selective execution
                           |
                           v
             Measure error and actual benefit
```

**Track A:** Exact activity directory.  
**Track B:** Stateless contribution screening and certificates.  
**Track C:** Persistent predictive relevance directory.

Each track must independently demonstrate incremental value before the next is justified.

## 5. Directory state model

The directory should not duplicate activation values; the activation tensor already contains them. It stores compact decision-oriented metadata.

A conceptual region state may contain:

- Activity state.
- Relevance class.
- Confidence/uncertainty.
- Optional predicted relevance.
- Evidence freshness.
- Reassessment flag.
- Optional historical evidence.

### 5.1 States

| State | Meaning | Default policy |
|---|---|---|
| Active | Known or strongly estimated relevant | Compute |
| Exact-zero | Activation is mathematically zero for the operation | Skip contribution if dependency/layout supports exact omission |
| Dormant candidate | Low estimated relevance | Eligible for a validated screen/certificate, not automatic omission |
| Uncertain | Evidence is insufficient | Compute conservatively |
| Predicted active | Likely to matter based on available evidence | Compute or prepare, subject to validation |
| Reassessment required | Dormant state may be stale | Re-evaluate or increase coverage |

Four states can be represented in two bits, but practical metadata may need more than two bits for confidence, freshness, scores, or audit information. Compactness is a goal, not a fixed encoding requirement.

## 6. Region granularity and physical work

Region size is a trade-off:

- Small regions increase selection precision but can add metadata, scheduling, fragmented accesses, and vectorisation loss.
- Large regions reduce control overhead but can include both relevant and irrelevant work.

**A computational region must map to physical work that can actually be avoided.** Logical sparsity alone does not guarantee that weight bytes, cache lines, decoding operations, or arithmetic are eliminated.

Region granularity must be swept experimentally. Do not assume one block size or one minimum byte size is universally optimal. Report alignment, packing, cache-line behaviour, quantisation block layout, prefetch behaviour, and whether loads are actually omitted.

### 6.1 Memory-layout implications

For row-major matrices, skipping arbitrary input-column slices can leave adjacent cache lines fetched by hardware prefetch or by the remaining active elements. Fine-grained column masks may therefore reduce arithmetic while saving little or no DRAM traffic and adding branch/mask overhead.

Contiguous output-row tiles may offer better physical omission opportunities for projections stored row-major. However, FFN projections have different memory orientations:

- Gate/up projections: output-row tiles may be contiguous.
- Down projection: the corresponding activation region is represented along input columns.

A gate/up skip does not automatically imply that the corresponding down-projection work or traffic can be skipped efficiently. Evaluate the entire FFN path and layout, not a single matrix in isolation.

## 7. Relevance estimation

Activity magnitude is not a sufficient relevance criterion. A small activation may be amplified by weights; a large activation may have small or cancelling downstream effect.

### 7.1 Activity signals

Possible low-cost descriptors:

- Maximum absolute activation.
- RMS or L2 norm.
- Exact-zero count/rate.
- Near-zero count/rate under an experimental threshold.
- Quantile or distribution summaries.
- Change from previous activity state.

These are screening signals, not proof of irrelevance.

### 7.2 Contribution

For a partitioned linear operation:

\[
 y = \sum_{i=1}^{N} W_i x_i
\]

Actual region contribution:

\[
 c_i = W_i x_i
\]

Contribution magnitude:

\[
 C_i = \|c_i\|_2
\]

Contribution is more informative than activation magnitude but can require the computation that the method hopes to avoid. The research must distinguish oracle contribution from information genuinely available before omission.

### 7.3 Influence / sensitivity

For \(y=f(x)\), local sensitivity is represented by:

\[
 J=\frac{\partial y}{\partial x}
\]

A region-specific sensitivity proxy may approximate \(\|J_i\|\). Full Jacobian analysis is a diagnostic/oracle tool, not a runtime requirement.

### 7.4 Combined relevance

A conceptual score:

\[
 R_i=f(A_i,C_i,I_i,P_i,U_i,H_i)
\]

where activity \(A_i\), contribution estimate \(C_i\), influence \(I_i\), prediction \(P_i\), uncertainty \(U_i\), and history \(H_i\) are optional evidence sources. No universal scoring function is assumed. Simpler methods must be baselines.

## 8. Exact-zero activity marking (Track A)

For activation functions that produce mathematical exact zeros, such as ReLU:

\[
 a_i=\max(0,z_i)
\]

If a region is exactly zero:

\[
 a_i=0 \implies W_i a_i=0
\]

Omitting the zero contribution is exact, provided the operation's dependencies and implementation semantics support it.

### 8.1 Fused marking

Where possible, produce exact-zero/activity metadata while activation values are already being computed or quantised, avoiding a separate full activation scan.

### 8.2 Separate validation gates

- **A0 — Mask-production cost:** Is metadata generation effectively free in the tested path?
- **A1 — Useful zero density:** Does the mask identify enough zero regions?
- **A2 — Physical omission:** Can downstream weight loads/decoding/arithmetic be omitted?
- **A3 — Memory traffic:** Are cache-line/DRAM reads actually reduced?
- **A4 — End-to-end benefit:** Does total latency or energy improve?

A low-cost bitmask is not itself proof of a downstream speedup. Exact-zero marking should be instrumented first, then selective execution tested independently.

## 9. Stateless screening and norm certificates (Track B)

Track B must be evaluated before persistent state.

### 9.1 Frobenius-norm certificate

For a region:
\[
\|W_i x_i\|_2\leq\|W_i\|_F\|x_i\|_2
\]

Precompute and retain:
\[
 n_i=\|W_i\|_F
\]

At runtime, obtain the activation norm:
\[
 a_i=\|x_i\|_2
\]

Then:
\[
 b_i=n_i a_i
\]

is a valid upper bound on that region's contribution under the stated partition and arithmetic assumptions.

### 9.2 Cumulative omission budget

Per-region thresholds do not imply a layer-level bound. If a set \(D\) is omitted:
\[
 e=\sum_{i\in D}W_i x_i
\]

and a conservative bound is:
\[
 \|e\|_2\leq\sum_{i\in D}\|W_i\|_F\|x_i\|_2
 =\sum_{i\in D}b_i
\]

Therefore, certified omission must use a **shared cumulative error budget**:
\[
 \sum_{i\in D}b_i\leq\epsilon_l
\]

or a justified alternative budget allocation. Do not permit each skipped region to independently consume the full layer tolerance.

### 9.3 Certificate limitations

- Frobenius bounds can be conservative and may certify very few omissions.
- The bound's usefulness must be measured, not assumed.
- Compare Frobenius bounds, spectral-norm estimates, empirical contribution, and oracle contribution.
- A certificate for one operation does not automatically bound final logits or sequence-level quality.
- Layer-local bounds do not automatically account for nonlinear propagation, residuals, normalisation, attention, or KV-cache effects.

Use norm metadata in oracle/shadow analysis first. Certified skipping is an experiment until useful coverage and total error behaviour are demonstrated.

## 10. Stateless statistical screening

A statistical screen predicts low contribution based on current input and calibrated evidence. It is not a deterministic guarantee.

Possible screens:

- Activation magnitude.
- Gate magnitude.
- Gate plus calibrated up-projection estimate.
- Offline weight statistics.
- Lightweight predictor.
- Empirical contribution distributions.

Each method must state exactly what it knows before skipping, what computation it has already paid for, and what omitted contribution is not bounded.

### 10.1 SwiGLU caveat

For:
\[
 g=\operatorname{SiLU}(W_gx),\quad u=W_ux,\quad a=g\odot u
\]

A small gate alone does not mathematically guarantee a small final activation unless the up-projection term is also bounded or otherwise justified.

Useful inequalities include:
\[
 \|g\odot u\|_2\leq\|g\|_\infty\|u\|_2
\]

and:
\[
 \|g\odot u\|_2\leq\|g\|_2\|u\|_\infty
\]

But \(u\) may be the expensive quantity the screen seeks to avoid. Gate-only screening must therefore be labelled **statistical/approximate**, not exact or certified, unless a valid bound on the missing term is available.

Evaluate at least:

| Screen | Evidence | Classification |
|---|---|---|
| Gate-only magnitude | Gate values | Statistical |
| Gate + calibrated up estimate | Gate and approximate up information | Statistical |
| Gate + valid upper bound | Gate and mathematically bounded up term | Potentially certified |
| Full contribution oracle | Complete calculation | Oracle only |

## 11. Persistent predictive relevance (Track C)

Only proceed after Track A/B demonstrate a meaningful opportunity and measurable online relevance accuracy.

Track C may retain:

- Prior activity/relevance state.
- Evidence freshness.
- Confidence.
- Prediction of future relevance.
- Reassessment history.
- Error/audit observations.

The key comparison is **stateful ARD versus the best stateless baseline**. Historical state must demonstrate incremental value after accounting for predictor, metadata, audit, and recovery costs.

## 12. Confidence, uncertainty, and selection policy

| Estimated relevance | Confidence | Default policy |
|---|---|---|
| High | High | Compute |
| High | Low | Compute |
| Low | High | Eligible for a validated screen/certificate |
| Low | Low | Compute conservatively or reassess |

Low relevance plus low confidence is not equivalent to safe dormancy. False dormancy is the principal correctness risk.

Selection may be budget-based rather than a single threshold:
\[
 S=\operatorname{Select}(R_i,B,\epsilon)
\]
where \(B\) is a compute budget and \(\epsilon\) is an error/relevance budget where a meaningful bound is available.

## 13. Continuous update, auditing, and recovery

Where practical, activity metadata is updated while activations are produced. This avoids a separate scan, but does not by itself establish profitable selective execution.

### 13.1 Online update

1. Produce activation values.
2. Store values normally.
3. Derive activity metadata during/immediately after production.
4. Update directory state.
5. Combine new evidence with prior state only in Track C.

### 13.2 Stochastic dormant-region auditing

Randomly auditing dormant regions can provide evidence about predictor/calibration errors and missed contribution. Sampling must have known probabilities and a correctly designed estimator if unbiased estimates are claimed.

A sampled region does **not** guarantee detection of rare dangerous regions. Stochastic auditing is a discovery/calibration mechanism, not the sole safety guarantee.

For a region sampled with probability \(p_i\), a Horvitz-Thompson-style contribution estimator may use:
\[
 \hat c_i=\frac{c_i}{p_i}
\]
under the estimator's sampling assumptions. Estimating the norm of a total omitted vector is more difficult because contributions may align or cancel. Do not claim an unbiased omitted-norm estimate without a derivation.

### 13.3 Anti-blind-spot policy

- Dormant state must not become permanent.
- Confidence must decay or be refreshed according to evidence and input change.
- Uncertain regions receive conservative treatment.
- Periodic or randomized reassessment is evaluated for cost and detection quality.
- Input distribution change may trigger broader computation.
- Recovery cost must be measured; a second full pass may erase multi-token savings.

## 14. Component applicability and sequence effects

| Component | Preliminary assessment | Notes |
|---|---|---|
| ReLU/ReLU² FFN | Exact-zero candidate | Exact omission possible for zero terms; physical benefit must be measured. |
| SwiGLU FFN | Statistical screening research | Native activations are generally dense; gate-only screen is not a certificate. |
| Dense FFN | Oracle/stateless research target | Measure contribution concentration before stateful design. |
| Dense/shared components | Possible Track C candidates | Repeated execution may help evidence freshness, but must be demonstrated. |
| MoE experts | Defer intra-expert ARD | Existing coarse routing already reduces work; incremental benefit/state freshness uncertain. Not categorically impossible. |
| Attention | Later, higher-risk track | Small changes can affect scores, softmax, context, and downstream values. |
| Residual pathways | Conservative | Include residual contribution and propagation in error analysis. |
| Output/logit layer | High sensitivity | Small changes can alter ranking; evaluate separately. |

### 14.1 Decode versus prefill/batching

Begin with batch-1 decode experiments. Do not extrapolate decode sparsity directly to prefill.

For batched tokens, a tile may be skipped only if the execution scheme can omit it for the relevant token group. The union of active regions across diverse tokens may approach dense coverage:
\[
 M_{\mathrm{batch}}=\bigcup_{t=1}^{B}M_t
\]

Token grouping, reordering, or token-specific execution may preserve opportunities but add overhead. Evaluate separately:

- Batch-1 decode.
- Small-batch decode.
- Prefill at multiple lengths.
- Diverse versus homogeneous token groups.
- Mixed prompt lengths.

### 14.2 KV-cache contamination

An approximation at token \(t\) may change hidden states and retained keys/values:
\[
 (K_t,V_t)\rightarrow(\tilde K_t,\tilde V_t)
\]
Those altered cache entries can affect later tokens even if later computation is full. Measure sequence-level effects, not only layer-local error.

Initial policy: full computation during prefill; ARD may operate in shadow mode to collect statistics. Approximate skipping during decode is the first selective-execution target. This is an experimental policy, not a claim that prefill is inherently impossible to optimise.

## 15. Research phases and tracks

### Phase 0 — Prior-art and baseline review

Review conditional computation, dynamic activation sparsity, structured block skipping, gate screening, predictive methods, and negative results. Define comparisons and matched-budget baselines before experiments.

### Phase 1 — Full-observation activation and contribution statistics

No skipping. Collect activation distributions, exact/near-zero rates, contribution statistics, block correlations, pattern stability, layer variation, decode/prefill differences, and oracle sensitivity where feasible.

### Phase 2 — Oracle upper bound

Use full computation to determine the best achievable selective-computation trade-off for each region size and error/quality budget. This is an oracle analysis, not an online method.

### Phase 3 — Exact-zero activity metadata (Track A)

Instrument fused exact-zero marking. Test mask cost, zero density, downstream physical omission, memory traffic, and end-to-end impact as separate gates.

### Phase 4 — Stateless screening and certificates (Track B)

Evaluate activation/gate screens, offline weight norms, valid cumulative bounds, and statistical screens. No historical state. Measure certificate coverage and conservatism.

### Phase 5 — Online shadow directory

Make decisions using only information available at runtime, but still execute the full model. Compare against oracle decisions and measure false-dormant rate, calibration, overhead, and potential savings.

### Phase 6 — Simulated selective execution

Apply online decisions in a reference/simulation path. Measure layer-local error, cumulative error, final logits, task quality, KV-cache impact, and recovery frequency.

### Phase 7 — Real selective execution

Only proceed if prior gates justify it. Measure physical weight reads/traffic, actual work omitted, end-to-end latency/throughput, metadata, scheduling, fragmentation, audit, and recovery overhead.

### Phase 8 — Stateful/predictive ARD (Track C, optional)

Compare persistent state and prediction against the best stateless method. Proceed only if it adds measurable benefit after overhead.

## 16. Mandatory baselines

At minimum:

1. Full dense baseline.
2. **Static uniform width/rank reduction** at matched compute and matched measured latency.
3. **Static prefix/contiguous-width reduction** where relevant to physical layout.
4. Static structured block reduction.
5. Exact-zero skipping, if mathematically applicable.
6. Stateless activation-magnitude screen.
7. Stateless gate screen for gated FFNs.
8. Norm-certificate screen, with cumulative budget.
9. Oracle contribution selection (upper bound; not an online baseline).
10. Stateful ARD, only after stateless methods, compared directly against the best stateless baseline.

Dynamic methods must not be celebrated for FLOP reduction alone. Compare at matched measured wall-clock latency or compute budget, and report both quality and actual resource use.

## 17. Evaluation metrics

### 17.1 Computation and memory

- Estimated FLOPs removed.
- Actual operations removed, where measurable.
- Region omission rate.
- Weight bytes/cache lines not fetched, if instrumentable.
- DRAM/cache traffic.
- End-to-end latency and throughput.
- Metadata, selection, predictor, audit, and recovery overhead.
- Energy/power, only with reliable measurement.

### 17.2 Relevance quality

- False-dormant rate.
- False-active rate.
- Precision/recall against oracle labels.
- Contribution-weighted omission.
- Certificate coverage and conservatism.
- Confidence calibration.
- Predictor accuracy.
- Audit detection rate and cost.
- Dormant-region reactivation behaviour.

### 17.3 Output and sequence quality

- Layer-wise absolute/relative error.
- Final representation/logit error.
- Top-k changes and ranking stability.
- Distribution divergence.
- Task quality.
- Error accumulation.
- KV-cache perturbation and later-token effects.
- Recovery behaviour.

### 17.4 Robustness

- Distribution shift.
- Rare inputs.
- Long sequences.
- Extended dormancy followed by relevance.
- Diverse batches/prefill.
- Pathological activation and contribution patterns.

## 18. Acceptance gates

Numeric limits must be pre-registered for the model/task and not chosen after observing results.

- **Gate 0 — Baselines:** Full dense and matched-wall-clock static baselines exist.
- **Gate 1 — Opportunity:** Oracle analysis shows meaningful contribution concentration and potential benefit.
- **Gate 2 — Activity metadata:** Fused metadata cost is measured independently.
- **Gate 3 — Physical omission:** Actual weight traffic or computation is eliminated, not merely masked.
- **Gate 4 — Relevance quality:** Online decisions approximate oracle decisions within defined tolerance.
- **Gate 5 — Certificate utility:** Bound coverage and conservatism are quantified; cumulative error budget is respected.
- **Gate 6 — Quality:** Output/task/sequence impact stays within predeclared tolerance.
- **Gate 7 — Overhead:** Metadata, screening, selection, audit, recovery, and fragmentation cost less than the avoided work.
- **Gate 8 — Wall-clock benefit:** End-to-end latency, throughput, or energy improves against matched-budget baselines.
- **Gate 9 — Stateful increment:** Track C improves over the best stateless method after all state/prediction costs.

A failed gate is a valid result and may terminate or narrow a track.

## 19. Risks and mitigations

| Risk | Mitigation / test |
|---|---|
| Activation magnitude misrepresents contribution | Contribution/oracle analysis and sensitivity diagnostics. |
| Small activation amplified by weights | Weight-aware estimates or valid norm certificates. |
| Per-region bounds accumulate | Shared layer-level omission budget. |
| Frobenius bounds are too conservative | Measure certificate coverage; compare alternative proxies without mislabeling guarantees. |
| Gate-only SwiGLU screen misses up projection | Label statistical; test calibrated estimate and valid bound variants. |
| Logical skip does not reduce memory traffic | Instrument bytes/cache lines and verify physical load omission. |
| Fine-grained skips fragment execution | Sweep region sizes/layouts and matched-wall-clock baselines. |
| Down-projection layout defeats paired skipping | Evaluate complete FFN/layout; don't assume gate/up/down savings are symmetric. |
| Stateful directory becomes stale | Freshness, confidence decay, input-shift triggers, reassessment. |
| Dormant region never observed | Controlled stochastic audit/coverage; audit is not sole safety guarantee. |
| Recovery requires expensive second pass | Measure recovery cost and avoid policies whose recovery erases savings. |
| Approximation contaminates KV cache | Full prefill initially; decode sequence-level tests. |
| Batch/prefill union becomes dense | Separate batch/prefill studies and token-grouping cost. |
| Dynamic method loses to static reduction | Matched-wall-clock static baselines. |
| Novelty overstated | Prior-art review; claim only demonstrated distinctions. |

## 20. Preliminary algorithm sketches

### 20.1 Track A: exact-zero marking

```text
produce activation region
store activation values
while activation values are already being produced:
    mark exact-zero/activity state
pass metadata to downstream operation
if region is exactly zero and operation permits exact omission:
    omit its contribution
measure physical loads, compute, and total latency
```

### 20.2 Track B: stateless screening

```text
for each region:
    obtain current activation evidence
    obtain offline weight metadata if available
    estimate relevance or calculate a valid contribution bound

select candidate regions under:
    compute budget
    and/or cumulative error budget

compute selected regions
label decisions as certified or statistical
measure output error and actual saved work
```

### 20.3 Track C: persistent directory

```text
for each stage:
    read available input and previous directory state
    estimate relevance, confidence, freshness, and prediction
    compute high-relevance and uncertain regions conservatively
    select dormant candidates only under validated policy
    compute selected regions
    update observed evidence and history
    audit/reassess dormant regions according to policy
    if uncertainty or policy limit is exceeded:
        expand coverage or use conservative fallback
```

These sketches do not prescribe a final score, predictor, encoding, threshold, or kernel.

## 21. Research questions

1. How concentrated is actual downstream contribution across regions for a given input?
2. Does activation magnitude predict contribution, and where does it fail?
3. How useful are offline norm bounds, and how conservative are they?
4. Can cumulative layer error budgets certify meaningful omissions?
5. Can a gate-only or other stateless screen save work without unacceptable error?
6. Can online relevance estimate approximate oracle selection without future/full-computation information?
7. Does persistent state improve over stateless screening?
8. How often must dormant regions be reassessed?
9. Can audit strategies detect rare dangerous regions at useful cost?
10. Which region sizes and physical layouts provide real load/compute omission?
11. Does selective computation improve wall-clock time at matched quality/budget?
12. What are sequence-level and KV-cache error effects?
13. How does prefill/batch union affect the available sparsity?
14. Which components benefit, and which should remain dense?
15. What aspects, if any, are distinct from existing conditional-computation and dynamic-sparsity methods?

## 22. Expected outcomes

- **Positive Track A:** Exact-zero marking is cheap and physical skipping yields benefit in suitable activation/layout combinations.
- **Positive Track B:** Stateless screening or certificates identify useful omissions at lower total cost and acceptable quality.
- **Positive Track C:** Persistent state/prediction improves over the best stateless method after overhead.
- **Mixed:** Opportunity exists, but metadata, fragmentation, or recovery overhead limits benefit; narrow to suitable regions/layouts.
- **Negative:** Contribution is not sufficiently concentrated/predictable, certificates are too conservative, or dynamic execution loses to static baselines. Reject or narrow the hypothesis.
- **Component-specific:** The mechanism works only in particular layers, activation types, batch regimes, or layouts; restrict claims to demonstrated cases.

## 23. Prior art and reading links

These sources are adjacent research and must be reviewed before novelty claims. Links are supplied as reading starting points; exact claims, versions, and reported results should be checked against the papers.

### Conditional computation and dynamic sparsity

1. **Conditional Computation in Neural Networks for Faster Models (2015)** — early input-dependent selective computation.  
   https://arxiv.org/abs/1511.06297

2. **DejaVu: Contextual Sparsity for Efficient LLMs (2023)** — contextual sparsity and prediction-based selective computation.  
   https://arxiv.org/abs/2310.17157

3. **PowerInfer (2023)** — activation locality and heterogeneous inference using hot/cold neuron behaviour.  
   https://arxiv.org/abs/2312.12456

4. **PowerInfer-2 (2024)** — related neuron-cluster and mobile/heterogeneous inference work.  
   https://arxiv.org/abs/2406.06282

5. **GRIFFIN: Prompt-prompted Adaptive Structured Pruning for Efficient LLM Generation (2024)** — directly relevant sequence-level selection of FFN components.  
   https://arxiv.org/abs/2404.01365

### Stateless activation/gate screening

6. **CATS (2024)** — contextual activation sparsity / threshold-based skipping.  
   https://arxiv.org/abs/2404.08763

7. **TEAL (2024)** — training-free activation sparsity and thresholding.  
   https://arxiv.org/abs/2408.14690

8. **DSTI / dynamic activation-sparsity work** — verify title, version, and overlap before relying on this citation; the supplied identifier has been associated with more than one description in prior summaries.  
   https://arxiv.org/abs/2310.04361

### Structured dynamic computation and baselines

9. **WIDE (2026)** — token-level dynamic width/structured pruning; investigate physical layout, prefix/contiguous execution, and mask/kernel co-design.  
   https://arxiv.org/abs/2607.28418

10. **Don't Skip the Baseline (2026)** — cited as a negative-result study of dynamic MoE expert skipping versus static reduction at matched cost. Its MoE conclusions should not be treated as direct proof about dense ARD.  
    https://arxiv.org/abs/2610.28369

11. **Threshold-Based Early Stopping of Accumulations (2026)** — cited as microkernel-level early stopping of dot-product accumulations; verify scope and statistical guarantees.  
    https://arxiv.org/abs/2608.06177

### General background

12. **Sparsity in Deep Learning (JMLR survey, 2021)** — broad review of sparse and dynamic methods.  
    https://www.jmlr.org/papers/v22/21-0366.html

13. **Conditional computation in neural networks: Principles and research trends (2024)** — survey/background.  
    https://doi.org/10.3233/IA-240035

14. **Dynamic Convolutions: Exploiting Spatial Sparsity for Faster Inference (CVPR 2020)** — conditional computation and structured gating.  
    https://openaccess.thecvf.com/content_CVPR_2020/papers/Verelst_Dynamic_Convolutions_Exploiting_Spatial_Sparsity_for_Faster_Inference_CVPR_2020_paper.pdf

15. **Exploration of block-wise dynamic sparseness (2021)** — dynamic block omission and language-model/matrix-vector settings.  
    https://doi.org/10.1016/j.patrec.2021.08.013

16. **Exploiting neuro-inspired dynamic sparsity for energy-efficient intelligent perception (2025)** — taxonomy/background on dynamic sparsity.  
    https://www.nature.com/articles/s41467-025-65387-7

## 24. Naming and positioning

Working name: **Activation Relevance Directory (ARD)**.

Alternative descriptive names:

- Dynamic Relevance Directory (DRD)
- Resident Relevance Map (RRM)
- Progressive Activation-Relevance State (PARS)

ARD is a working label. Naming does not imply novelty, priority, or validated benefit.

## 25. Bottom line

The compact directory is easy to represent; reliable relevance estimation and profitable physical omission are the difficult research problems.

The revised evaluation order is:

\[
\boxed{\text{Exact zeros}\rightarrow\text{Certificates}\rightarrow\text{Stateless screens}\rightarrow\text{Persistent prediction}}
\]

1. Establish matched-wall-clock static baselines.
2. Measure full-model activation and contribution distributions.
3. Determine the oracle upper bound for selective computation.
4. Test exact-zero metadata and physical omission independently.
5. Evaluate stateless screening and cumulative norm certificates.
6. Test online shadow decisions against the oracle.
7. Simulate omissions and measure local, final, and sequence-level errors.
8. Implement selective execution only if the evidence justifies it.
9. Add persistent state/prediction only if it beats the best stateless method after all overheads.

ARD succeeds only if it identifies a useful relevance signal and removes actual computation or memory traffic with acceptable output/sequence impact and measurable end-to-end benefit. Negative results should narrow or reject the hypothesis rather than be worked around.


# 21. ARD v0.2 Redesigned Architecture (First-Principles Proposal)

This section incorporates the proposed redesign based on raw 2024–2026 paper-dump mining, numerical linear algebra, statistical sampling theory, and GGUF/cache-line geometry. It supersedes earlier v0.2 mechanisms where explicitly stated, while retaining the experimental caution and falsification framework above.

**Status:** research proposal. The mechanisms below are not treated as proven speedups or unconditional mathematical guarantees. Claimed microbenchmarks, paper results, constants, and hardware properties require reproducible validation in the target implementation.

## 21.1 Design objectives

The redesigned ARD aims to: 

- avoid a full second pass over a layer to discover omitted contributions;
- keep the directory small and cache-resident;
- use sampling to maintain feedback on dormant regions;
- estimate downstream effect, not just activation magnitude;
- account for residual-stream scale and layer depth;
- select regions that correspond to contiguous, physically omittable memory/compute panels;
- retain deterministic, reproducible execution;
- enforce conservative execution zones and explicit falsification gates.

## 21.2 Coupled 256-neuron panels

Partition the intermediate FFN axis into coupled panels of size \(B=256\):

\[
M = \lceil n_{\mathrm{ff}}/256 \rceil.
\]

For panel \(i\), the conceptual additive contribution is:

\[
u_i(x)=W_{\mathrm{down}}^{(:,i)}\,\phi(W_{\mathrm{gate}}^{(i)}x, W_{\mathrm{up}}^{(i)}x),
\quad u(x)=\sum_i u_i(x).
\]

The intended mapping is to coupled gate/up neuron panels and their corresponding down-projection panel. The proposal is to align panel boundaries with the 256-element GGUF K-quant superblock geometry where the tensor layout and kernel permit it. This is a layout/kernel co-design requirement, not an automatic property of every GGUF tensor: physical byte contiguity, quantisation block boundaries, row/column orientation, alignment, padding, and prefetch behaviour must be verified for each supported format.

The proposed panel is preferred over fine-grained K-axis holes because fine-grained skips may not prevent cache-line or prefetch fetches. The exact skipped-byte count must be measured from the actual packed layout.

## 21.3 Residual-normalised relevance score

The proposed relevance target is normalised by the live post-attention residual scale:

\[
\rho_i^\star(t)=\frac{\|u_i(x_t)\|_2}{\|h_\ell^{\mathrm{mid}}(t)\|_2+\epsilon}.
\]

This provides a scale-aware score that can make an equal absolute perturbation more significant in a low-norm residual stream than in a high-norm one.

**Important limitation:** residual normalisation is a heuristic for scale comparability, not a complete bound on downstream model error. The claimed RMSNorm perturbation inequality must state its assumptions, including the exact RMSNorm definition, epsilon, learned scale vector, and norm conventions. Residual normalisation alone does not guarantee logit stability, token stability, or sequence-level quality.

## 21.4 Downstream sensitivity metadata

At model load, estimate per-panel downstream sensitivity for the corresponding columns of \(W_{\mathrm{down}}\), using a small number of randomized power-iteration steps or another low-cost estimator. Store compact scalars such as:

- \(\gamma_i\): estimated top singular value/operator sensitivity;
- \(\bar\gamma_i\): scaled Frobenius or related aggregate norm estimate.

The proposed load-time method uses four power-iteration steps. These do **not** produce an exact top singular value in general. A power-iteration estimate is normally an approximation and may be a lower estimate of the largest singular value. A certified upper bound must be separately constructed if it is to be used as a mathematical certificate. Frobenius norm is an upper bound on spectral norm, but the scaling/normalisation and storage precision must be documented.

The proposal's stated metadata target is four bytes per region for sensitivity metadata. Actual bytes, load time, accuracy, and memory overhead are to be benchmarked.

## 21.5 Rank-4 INT8 input-subspace sketches

The proposed screening metadata uses rank-4 INT8 input-subspace sketches for gate and up projections, \(P_{\mathrm{gate}}^{(i)}\) and \(P_{\mathrm{up}}^{(i)}\), to estimate panel input/activation energy before accessing the large projection weights. The intended fast path is a single AVX-VNNI dot-product micro-pass.

Proposed operating modes:

- **Mode S (sketch screen):** estimate region energy/relevance from the compact sketch and skip the panel's large weight reads when the screen declares it dormant.
- **Mode G (gate-exact screen):** compute the gate projection exactly for the panel, then use a screening decision to omit the up/down work when permitted. The claimed byte reduction is layout- and execution-dependent.

Sketch predictions are not certificates by themselves. Calibration-free operation means no additional training dataset or learned predictor training is required; it does not mean the sketch has zero false-negative risk. Sketch calibration, quantisation error, projection drift, and distribution shift need to be measured. The claimed sub-3-microsecond pass is a benchmark target, not a portable guarantee.

## 21.6 Dormant-region stochastic audit

When at least one region is dormant, the proposal audits one dormant region per layer and token. Let \(D_t\) be the dormant set and let \(q_{t,i}\) be the audit selection probability:

\[
q_{t,i}=(1-\xi)\frac{\rho_i^{\mathrm{UCB}}}{\sum_{j\in D_t}\rho_j^{\mathrm{UCB}}}+\frac{\xi}{|D_t|},\quad i\in D_t,
\]

with \(\xi>0\), ensuring positive selection probability for each dormant region. Select one panel using deterministic SplitMix64 keyed by token position and layer ID (and any additional stream/model identity required to avoid accidental seed collisions). This makes the audit reproducible while preserving pseudo-random sampling behaviour.

### Sampling estimator correction

For target total squared omitted contribution \(S_t=\sum_{i\in D_t}(\rho_i^\star)^2\), the single-sample Horvitz-Thompson estimator is:

\[\widehat S_t=\frac{(\rho_j^\star)^2}{q_{t,j}},\quad j\sim q_t.
\]

This is unbiased for \(S_t\), provided the target contributions are defined for the sampling frame and the sampling probabilities are correct. The square-root estimator \(\sqrt{\widehat S_t}\) is **not generally unbiased** for \(\sqrt{S_t}\), because square root is nonlinear. Also, the previously proposed expression \(\sqrt{\max(0,(\rho_j^\star)^2/q_{t,j}-(\rho_j^\star)^2)}\) is not established as an unbiased estimator of total omitted distortion; it must be derived against a clearly defined target or replaced.

Sampling gives positive probability of revisit, but it does not guarantee that every dormant region is audited within a finite time or that rare high-contribution regions are promptly detected. The audit is a statistical feedback mechanism, not a deterministic safety proof. Its compute cost is approximately 1/M only under equal-cost panels and when audit work is comparable to ordinary panel work.

## 21.7 Online confidence and relevance controller

The proposed compact directory entry is eight bytes:

| Field | Proposed encoding | Purpose |
|---|---:|---|
| \(\kappa_i\) | FP16 | Sketch-to-observed gain calibration |
| \(r_i^{\mathrm{EB}}\) | FP16 | Empirical-Bernstein residual/radius metadata |
| \(\rho_i^{\mathrm{last}}\) | FP16 | Last observed contribution/relevance |
| Staleness \(\Delta t_i\) | U8 | Tokens since last observation |

For at most 64 panels, the raw entries occupy 512 bytes, or eight 64-byte cache lines. This is a compactness target. Actual cache residency and cache-line behaviour must be measured in the real access pattern.

Proposed score:

\[
\rho_i^{\mathrm{UCB}}(t)=\kappa_i(t)\hat\rho_i^{\mathrm{raw}}(t)+\beta_{\mathrm{ucb}}r_i^{\mathrm{EB}}(t)+\lambda_{\mathrm{shift}}\delta_x(t)\min(\Delta t_i,\Delta_{\max})\rho_i^{\mathrm{last}}.
\]

The proposed input-shift detector is:

\[
\delta_x(t)=\frac{\|\Pi_{16}(x_t-x_{t-1})\|_2}{\|\Pi_{16}x_t\|_2+\epsilon}.
\]

A shift spike raises stale-region relevance and may force reactivation. The exact projection \(\Pi_{16}\), its storage, precision, and cost must be specified. This UCB expression is a proposed predictor, not automatically a statistically valid confidence bound. Empirical-Bernstein guarantees require assumptions about boundedness, sampling, and the update process. Those assumptions must be explicit and tested.

The per-layer budget \(\tau_\ell(t)\) is proposed to adapt through Online Adaptive Conformal Inference (ACI), using the audit feedback. The specification must distinguish empirical long-run calibration objectives from formal guarantees. ACI does not, without its conditions and precise update/feedback definition, guarantee the desired exceedance rate on every arbitrary non-stationary stream. Define the calibration target, loss, exceedance event, update rule, risk level, reset policy, and feedback availability.

## 21.8 Safe execution zones

The proposal forces exact dense execution (\(\tau_\ell=0\)) in conservative zones:

- attention-sink positions (proposed \(pos<64\));
- system and chat-template spans;
- the first eight decode tokens;
- tokens with a tight preceding logit margin, when a reliable margin is available and the threshold is defined.

These are policy safeguards to test, not universal constants. Their effectiveness, interaction, and cost must be measured. Exact execution in these zones can provide full-observation calibration samples, but such samples are not free: the full computation is still performed, and calibration overhead is part of the system cost.

## 21.9 Memory and byte geometry

The intended panel geometry is to avoid small fragmented holes that remain inside cache lines or are fetched by prefetchers. A panel skip is credited only when instrumentation demonstrates that its associated bytes and operations are not fetched/executed.

Proposed layout targets include:

- 256-neuron coupled panels;
- alignment with relevant quantisation superblocks where tensor geometry supports it;
- a panel-major/repacked down-projection layout when needed to make skipped columns physically contiguous;
- mode-specific byte accounting for gate, up, and down projections.

The cited per-panel byte counts and 110.6 KiB total contiguous-skip target are hypotheses to verify against tensor dimensions, quantisation formats, packing, padding, and actual kernel access. They must not be hard-coded as universal GGUF properties.

## 21.10 Falsification gate ARD-4: byte-matched, wall-clock-matched comparison

ARD is not accepted on FLOP counts alone. The proposed rejection/acceptance comparison should include:

1. Dense baseline at the same model quality target.
2. Dense Q4_K plus ARD.
3. Dense Q3_K baseline (quantisation-quality and byte trade-off).
4. Static \(\gamma_i\)-based width/panel pruning.
5. Stateless CATS-style gate screening.
6. Frozen prompt-flock/sequence-level selection baseline, where applicable.
7. Existing exact activation-zero superblock skipping as a separately reported Tier-0 method.

Compare at matched measured wall-clock latency and report DRAM bytes/token, quality, output/logit distortion, perplexity or task metrics, token-level and sequence-level failure rates, determinism, memory overhead, calibration cost, and recovery/audit cost. Static and dynamic baselines must use comparable tuning budgets.

The target scope is dense fallback models and always-on MoE shared-expert paths where dense work remains. Routed MoE experts should remain a separate experiment because expert routing already creates conditional sparsity.

## 21.11 Revised experimental sequence

| Gate | Experiment | Required evidence |
|---|---|---|
| ARD-0 | Dense and static baselines | Matched latency/bytes/quality controls |
| ARD-1 | Full-observation panel stats | Activation, contribution, sketch and residual-scale distributions |
| ARD-2 | Oracle headroom | Full-compute contribution analysis; no skipping |
| ARD-3 | Sensitivity/sketch validation | Estimate error, bound coverage if claimed, calibration drift |
| ARD-4 | Selective execution falsification | Byte-matched and wall-clock-matched comparison; quality gates |
| ARD-5 | Stateful controller | Incremental benefit over stateless screen, audit cost, shift response |
| ARD-6 | Sequence and KV impact | Long-context, prefill/decode, cache contamination and recovery |

Failure at any gate stops escalation to more complex stateful mechanisms.

## 21.12 Revised research verdict

The redesigned ARD is more concrete than the original concept because it jointly considers statistical feedback, scale normalisation, compact state, and physically skippable memory panels. Its strongest ideas are the panel geometry, deterministic audit sampling, residual-aware relevance, and a strict byte/wall-clock falsification criterion.

The principal unresolved risks are: (1) whether the rank-4 sketches predict true contribution reliably enough; (2) whether estimated sensitivity values can support conservative bounds; (3) whether the proposed HT distortion expression is correctly derived; (4) whether ACI's guarantee applies to the defined feedback and stream; (5) whether panel skipping truly reduces DRAM traffic in each packed format; and (6) whether the stateful controller beats stateless/static baselines after calibration and audit costs.

**Updated hypothesis:** a small, deterministic, continuously calibrated relevance controller may make structured FFN panel omission practical on dense/shared paths, but it earns acceptance only if it beats static and stateless alternatives at matched measured wall-clock and bytes/token while preserving specified quality and sequence-level constraints.

---

## 21.13 v3.1 Engineering Addendum (`docs/DENSE_STREAMING_SPEC.md` Alignment)

Subsequent systems and mathematical audits resolved five concrete physical constraints from §§21.4–21.9 for Moksha's v3.1 implementation (normatively specified in [`docs/DENSE_STREAMING_SPEC.md`](DENSE_STREAMING_SPEC.md)):

1. **Exact Coupled Panel Byte Math (§21.9 Correction):** At `d_model = 5,120`, `Q4_K` (`144 B` per 256-weight superblock), a single neuron spans `3 × (5,120 / 256) = 60` superblocks (`8,640 B`), so a **256-neuron coupled panel (`gate_p | up_p | down_T_p`) is `256 × 8,640 B = 2,211,840 B` (`2.109 MiB` = `540 × 4096 B` pages, `0.00%` `O_DIRECT` alignment waste)** — split into `1,228,800 B` (`1.172 MiB`) `Plane-0` MSB and `983,040 B` (`0.938 MiB`) `Plane-1` LSB.
2. **Breaking the SwiGLU CLT Trap via Super-Weight Quarantine + Spherical $k$-Means:** Unpermuted 256-neuron SwiGLU slices average ~128 active channels by the Central Limit Theorem, while scattered massive-activation ("super-weight") neurons inflate panel Frobenius norms `10×`. `moksha-pack --dense-panels --permute-ffn` isolates top-256 coupled-norm ($s_i = \|W_{\text{down}}[:, i]\|_2 \|W_{\text{gate}}[i, :]\|_2$) neurons into permanently pinned **Panel 0** and clusters remaining neurons via round-robin balanced spherical $k$-means (`--dense-panels` alone performs a `0-byte`-lossless `block_q4_K` gather/transpose without re-quantization).
3. **Segregated `[All P0]` / `[All P1]` Disk Layout + 1-Gap Bridge Coalescing:** Avoids interleaving `[P0_0 | P1_0 | P0_1 | ...]` so adjacent active panels merge into sequential `io_uring` / `IoRing` bursts (bridging isolated 1-panel `<= 1.2 MiB` gaps on mobile UFS / consumer NVMe).
4. **Pre-Baked FWHT-256 `u8` Sketches (`~14 MB` Across 64 Layers):** Compresses `d_model` input sketches via Moksha's in-register `TurboQuant` FWHT butterfly and stores pre-computed sensitivity norms + `u8` sketches inside `.moksha.bp`, cutting mobile sketch RAM `20×` (`283 MB -> 14 MB`) and eliminating `moksha_open()` full-model scan latency.
5. **Two-Stage Cross-Layer Lookahead Screening (`l - 1 -> l`):** Evaluates Layer `l`'s FWHT-256 sketch at the end of Layer `l - 1` on `RMSNorm_l(h[l-1])` to submit async DMA *before* `Attention[l]` begins, followed by an L1 post-`Attention[l]` exact UCB delta check (`0–2` delta panels), preserving full DMA-compute overlap without weakening the UCB certificate.

