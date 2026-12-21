# GPTQv2 port pull request drafts

Twelve draft titles and bodies for the 16 local commits in `c6af5ac..aa0c765`.
The table maps local commits to the proposed review order. Start copying a body
at **Based on**. The test commands target each proposed PR's scope and should be
run from the repository root on its own branch before posting results.
The notebook and environment changes in the base commit are outside this series.
[Samsung/TICO PR #1160](https://github.com/Samsung/TICO/pull/1160)

| PR | Task | Local commits | Review after |
| --- | --- | --- | --- |
| 1 | T2 | `478878f` | Base |
| 2 | T3a | `a4b6dd9` | Base |
| 3 | T3b | `859a7ff` | PR 2 |
| 4 | T4 | `76b1666` | Base |
| 5 | T8b | `941dac8` | Base |
| 6 | T8d, T8e | `808b98e`, `c4ae4db` | PR 5 for the shared classic GPTQ code |
| 7 | T8c | `6e91cb9` | Base |
| 8 | T10 | `68d9617` | PR 7 |
| 9 | T11 | `2381e3e` | PR 8 |
| 10 | T5 | `44079ec`, `aa0c765` | PRs 4 and 8 |
| 11 | T12 | `d3c7a68` | PR 8 |
| 12 | T6, T9, presets | `54eb0b6`, `e927977`, `de41e2d` | PRs 1, 3, 7 and 11 |

Keep `aa0c765` in PR 10 with the gradient scheduler it fixes. In PR 12,
review the selector commit before the presets that consume those selectors.

## PR 1 · [quantization] Legalize mixed-width affine and MX domains in Circle export

**Based on** Samsung/TICO#782\
**Issue** Samsung/TICO#1152 (T2)

### What

Fixes Circle lowering for mixed `UINT4`, `UINT8` and `INT16` affine
subtraction, extends mixed-width concatenation to `UINT4` and legalizes
`UINT4` boundaries around MX operations.

### Why

Subtraction operands can have different scales and zero points. Moving a
narrow operand directly onto the result grid can round it before subtraction
and change the value. Concatenation also needs explicit conversions to its
destination grid while other consumers keep their original inputs.

### Key Design Decisions

- Widen narrow operands on their own affine grids and requantize the subtraction result at the output boundary.
- Requantize concatenation inputs at the consumer edge. Shared branches retain their source grids.
- Preserve explicit `UINT4` qparams around MX operations through legalization and serialization. Validate affine execution numerically and MX export structurally.

### Changes

- `tico/quantization/passes/insert_quantize_on_dtype_mismatch.py` handles mixed subtraction and the additional concatenation dtype.
- `tico/quantization/passes/legalize_mx_affine_domains.py` and the Circle quantize serializer carry the `UINT4` boundary through export.

### Tests

Pass-level graph checks and synthetic exports exercise operand and output
grids, shared branches, and an affine-to-MX-to-affine round trip.

```bash
python -m unittest \
  test.quantization.passes.test_insert_quantize_on_dtype_mismatch \
  test.quantization.passes.test_mixed_dtype_sub_export \
  test.quantization.passes.test_mixed_dtype_concat_export \
  test.quantization.passes.test_legalize_mx_affine_domains \
  test.quantization.passes.test_legalize_mx_affine_domains_export
```

### Example Scripts

The mixed subtraction and concatenation export tests contain self-contained
modules. For MX boundaries, use the existing `legalize_mx_affine_domains`
compile option.

## PR 2 · [quantization] Add dataset-wide MSE calibration to WrapQ

**Based on** Samsung/TICO#782\
**Issue** Samsung/TICO#1152 (T3a)\
**Calibration design** Samsung/TICO#1155

### What

Adds the opt-in `dataset_mse` affine observer. It selects a clipping grid by
scoring fixed candidates over the full calibration dataset.

### Why

Merging independently fitted batch ranges gives batch boundaries an influence
on the final clipping policy. A single dataset objective makes the selection
meaningful across both small and large batches.

### Key Design Decisions

- Declare `range` and `candidate_error` steps. The first pass fixes the candidate grid. The replay sums squared fake-quantization errors per element and keeps only aggregates.
- Put MinMax first and retain the first candidate on an exact tie. Regrouping batches preserves the objective, with ordinary floating-point accumulation differences possible.
- Let the shared calibration runner schedule collection and let `convert()` install qparams through transactional freeze. Retain the existing `mse` observer for per-batch behavior.

### Changes

- `tico/quantization/wrapq/observers/dataset_mse.py` implements bounded candidate scoring, lifecycle checks and candidate derivation.
- `tico/quantization/config/specs.py` registers the new affine observer.

### Tests

Checks cover the score and selected grid, tie order, batch regrouping,
incomplete collection and the `prepare → calibrate → convert` path.

```bash
python -m unittest \
  test.quantization.wrapq.observers.test_dataset_mse \
  test.quantization.wrapq.test_dataset_mse_calibration
```

### Example Scripts

Select the observer in an affine PTQ activation spec.

```yaml
activation:
  kind: affine
  dtype: int16
  observer: dataset_mse
```

## PR 3 · [quantization] Add matmul-aware calibration for Linear and LLaMA attention

**Based on** Samsung/TICO#782\
**Issue** Samsung/TICO#1152 (T3b)\
**Calibration design** Samsung/TICO#1155

### What

Adds `mse_matmul` for Linear inputs and `mse_batched_matmul` for the LLaMA
attention compute sites `present_key` and `present_value`.

### Why

Two candidate grids with similar input error can produce different output
errors because Linear weights, attention queries and attention probabilities
amplify different directions. Scoring the actual product captures that effect.

### Key Design Decisions

- Reuse the dataset MSE candidate grid and score the local matmul output. Use the current Linear weight, post-RoPE queries or attention probabilities as the counterpart, depending on the observation site.
- Declare counterpart context at the wrapper boundary and validate its shape and availability. Grouped-query attention pairs each KV head with its query heads, including connected decode.
- Preserve separate `new_k` and `new_v` storage grids. Protect explicit mask sites and fully masked rows and enforce per-tensor activations in the `npu_export` profile.

### Changes

- `tico/quantization/wrapq/observers/mse_matmul.py` and `matmul_context.py` implement bounded output-error scoring and typed context.
- The Linear and LLaMA attention wrappers supply the observation context. The PTQ configuration exposes the observers and checks the export profile.

### Tests

Covers direct matmul-error oracles, missing or invalid context, grouped-query
mapping, prefill and connected decode, attention masks and export-profile validation.

```bash
python -m unittest \
  test.quantization.config.test_matmul_specs \
  test.quantization.wrapq.observers.test_mse_matmul \
  test.quantization.wrapq.test_matmul_calibration \
  test.quantization.wrapq.wrappers.llama.test_attention_masks
```

### Example Scripts

`tico/quantization/examples/configs/llama_matmul_ptq_only.yaml` shows the
per-site overrides for Linear inputs and attention compute operands.

## PR 4 · [quantization] Add OCTAV clipping observers to WrapQ

**Based on** Samsung/TICO#782\
**Issue** Samsung/TICO#1152 (T4)\
**Calibration design** Samsung/TICO#1155

### What

Adds a pure OCTAV solver, the two-pass `mse_octav` observer and the
per-batch `mse_octav_merge` observer.

### Why

OCTAV provides a clipping estimate from the distribution of observed values.
A dataset-wide histogram keeps aggregate statistics without retaining every
observed tensor. Some recipes also need the original per-batch interval-union policy.

### Key Design Decisions

- Fix histogram bin edges in the first pass and accumulate counts, value sums and exact zero mass in the second. Solve symmetric and asymmetric clipping using the shared OCTAV solver.
- Give interval-union merging its own explicit observer name. Its objective is defined over the intervals each batch selects.
- Pass the selected bounds through the existing affine qparam derivation and transactional freeze.

### Changes

- `tico/quantization/wrapq/observers/octav.py` contains the histogram solver and its degenerate-case handling.
- `tico/quantization/wrapq/observers/mse_octav.py` implements the observers. The affine registry and WrapQ documentation expose both selections.

### Tests

Covers direct-solver comparisons, fixed histogram edges, symmetric zero mass,
degenerate inputs, the batch merge rule and calibration through conversion.

```bash
python -m unittest \
  test.quantization.wrapq.observers.test_octav \
  test.quantization.wrapq.observers.test_mse_octav \
  test.quantization.wrapq.test_mse_octav_calibration
```

### Example Scripts

```yaml
activation:
  kind: affine
  dtype: int16
  observer: mse_octav
```

## PR 5 · [quantization] Batch the GPTQ-adjusted FPI grid search

**Based on** Samsung/TICO#782\
**Issue** Samsung/TICO#1152 (T8b)\
**Related** Samsung/TICO#1160

### What

Adds `GPTQConfig.chunk_size` for the classic GPTQ `mse_for_gptq` and
`smse_for_gptq` modes. A positive size scores a bounded batch of FPI
candidates at once. The default `0` uses the existing sequential solver.

### Why

The GPTQ-adjusted search calls the FPI solver once per scale/zero candidate.
Processing candidates together can reduce solver dispatch overhead. The
chunk size bounds candidate buffers even when the grid is large.

### Key Design Decisions

- Batch at the boundary between grid search and `iterate_GPTQ`. Keep the ordered candidate updates and the existing `mse_tolerance` rule.
- Use the complete sequential optimizer as the comparison target, including the selected scales and zero points and the final quantized weights.
- Leave `mse` and `smse` on their direct-quantization paths. Non-default chunking is available through the classic layer-by-layer config.

### Changes

- `tico/quantization/algorithm/fpi_gptq/util.py` adds the batched FPI kernel.
- `tico/quantization/algorithm/gptq/quant.py` integrates it at the candidate-scoring boundary. The classic quantizer passes through the config field.

### Tests

Compares the full optimizer in both GPTQ-adjusted modes against the scalar
reference and covers chunking, winner selection and config validation.

```bash
python -m unittest test.quantization.algorithm.test_gptq_batched_grid_search
```

### Example Scripts

```python
from tico.quantization.config.gptq import GPTQConfig

config = GPTQConfig(weight_bits=4, mse="mse_for_gptq", chunk_size=8)
```

## PR 6 · [quantization] Add adaptive GPTQ damping and Hessian early stopping

**Based on** Samsung/TICO#782\
**Issue** Samsung/TICO#1152 (T8d, T8e)

### What

Adds opt-in `adaptive_percdamp` for classic GPTQ and `early_stop` for
supported Hessian collectors. Both options default to `False`.

### Why

A fixed damping value can be a poor fit for some Hessians. Separately, a
stable effective rank can be a useful signal for skipping further Gram
contractions once a sufficient number of observations has been processed.

### Key Design Decisions

- Estimate the condition number deterministically and preserve fixed damping by default. Validate the adaptive option on the classic GPTQ path.
- Track `trace(H)^2 / ||H||_F^2` and require a minimum number of observations and a window of stable updates. A late change resets the stability window.
- Gate early stopping by core capability. The GPTQv2 core rejects it because the asymmetric correction is outside the statistic's assumptions. The optimization skips Gram contractions, with replay forwards still executed.

### Changes

- `tico/quantization/algorithm/gptq/adaptive_damping.py` and `effective_rank.py` implement the numerical policies.
- Classic GPTQ threads the options into quantization and Hessian collection. Universal GPTQ checks core support and reports processed observations and stop reasons.

### Tests

Checks cover spectral references, difficult Hessians, deterministic damping,
stable and late-changing streams, disabled behavior and unsupported cores.

```bash
python -m unittest \
  test.quantization.algorithm.test_gptq_t8d_adaptive_damping \
  test.quantization.algorithm.test_gptq_t8e_early_stop
```

### Example Scripts

```python
from tico.quantization.config.gptq import GPTQConfig

config = GPTQConfig(weight_bits=4, adaptive_percdamp=True, early_stop=True)
```

## PR 7 · [quantization] Add weighted Hessian replay to Universal GPTQ

**Based on** Samsung/TICO#782\
**Issue** Samsung/TICO#1152 (T8c)

### What

Adds opt-in calibration weights to Universal GPTQ. The GPTQv2 core applies the
weights to both the Hessian and the paired native-input correction.

### Why

Calibration examples can represent different amounts of data. Repeating an
example to express its weight increases replay work. Applying its mass during
accumulation also keeps the Hessian and the native-input correction aligned.

### Key Design Decisions

- Pair native and quantized observations by replay identity so equal-shaped, skipped or repeated calls are handled correctly.
- Apply the same diagonal weight matrix `D` once in `Xᵀ D X` and `(X_fp - X)ᵀ D X`. Accept a scalar batch weight or one weight per example. Reject invalid or zero-total mass.
- Require an explicit weighted-capable GPTQ core. The default Universal GPTQ path remains unweighted.

### Changes

- `tico/quantization/algorithm/universal_gptq/quantizer.py` associates weights and paired inputs with replay observations.
- `tico/quantization/algorithm/qwen3_vl_gptq/gptq.py` accumulates weighted statistics and handles reduced-precision inputs.
- `tico/quantization/wrapq/observers/affine_base.py` adds eager MPS affine fake quantization support for the subsequent PTQ stage.

### Tests

Synthetic CPU cases compare weighted statistics with repeated examples and
exercise input pairing, invalid and zero weights and reduced-precision
inputs. MPS-specific tests run when the device is available.

```bash
python -m unittest \
  test.quantization.algorithm.test_gptq_t8c_weighted \
  test.quantization.wrapq.observers.test_minmax
```

### Example Scripts

Add `weighted: true` to the existing Universal GPTQ stage and select the
GPTQv2 factory `tico.quantization.algorithm.qwen3_vl_gptq.gptq.GPTQ`.
The replay caller provides example weights. PR 8 connects the LLaMA recipe adapter.

## PR 8 · [quantization] Add reusable calibration datasets for LLaMA recipes

**Based on** Samsung/TICO#782\
**Issue** Samsung/TICO#1152 (T10)

### What

Adds ordered calibration-source mixing, optional perplexity filtering and a
save/load path for selected LLaMA token windows. Rebatching preserves example
identity and weights.

### Why

Reproducing an experiment requires the selected token windows as well as the
dataset name. A saved selection lets quantization and evaluation replay the
same examples even when their batch sizes differ.

### Key Design Decisions

- Resolve the same ordered source plan for role validation, loading and provenance. Apply optional PPL filtering with the floating-point model before batching.
- Save selected windows, IDs, source information and weights. Validate the resolved source plan when loading and regroup the stored examples without rerunning selection.
- Let the adapter supply sample metadata and map weights into Universal GPTQ replay. For default MPS model placement, load on CPU before moving to MPS.

### Changes

- `tico/quantization/recipes/data/calibration.py`, `dataset_usage.py` and `llm.py` implement sample records, source validation and persisted selections.
- The LLaMA adapter wires dataset selection and replay into the recipe. `recipes/stages/gptq.py` checks support for weighted calibration.

### Tests

Covers source order and validation, save/load, rebatching, filtering and
adapter integration with synthetic inputs.

```bash
python -m unittest \
  test.quantization.recipes.data.test_calibration \
  test.quantization.recipes.adapters.test_llama_adapter
```

### Example Scripts

```yaml
calibration:
  datasets:
    - dataset: Salesforce/wikitext
      config: wikitext-2-raw-v1
      split: train
      n_samples: 32
  output_path: calibration-windows.pt
```

To replay the selection, use the same source settings with
`input_path: calibration-windows.pt` and choose the desired `batch_size`.

## PR 9 · [quantization] Compress LLaMA calibration with weighted K-Means representatives

**Based on** Samsung/TICO#782\
**Issue** Samsung/TICO#1152 (T11)

### What

Adds deterministic K-Means compression of calibration windows and uses the
resulting cluster sizes as GPTQ weights. Adds a weighted sensitivity
computation for SMSE.

### Why

Using representative windows can reduce replay work when examples are
similar. Cluster sizes preserve how much of the original calibration set each
representative covers. The sensitivity calculation needs the same weights to
stay consistent with the weighted Hessian.

### Key Design Decisions

- Select real windows using pooled embeddings, the decoder layer with the best silhouette score, or concatenated decoder-layer features. CPU PCA is optional.
- Require a weighted-capable Universal GPTQ stage and feed cluster sizes through the example-weight contract. PTQ still collects its activation statistics from the selected windows.
- Use the per-example weighted mean of squared last-token gradients for SMSE with `sensitivity.mode: compute`. The hidden-state feature modes require a floating-point forward per window.

### Changes

- `tico/quantization/analysis/compression.py` implements clustering, feature selection and projection.
- The LLaMA adapter records representative IDs and cluster sizes. The GPTQ stage and sensitivity utility carry the weights into the SMSE calculation.

### Tests

Covers deterministic representatives, cluster sizes, feature modes,
projection and weighted sensitivity against repeated examples.

```bash
python -m unittest \
  test.quantization.analysis.test_compression \
  test.quantization.recipes.data.test_calibration
```

### Example Scripts

With a weighted Universal GPTQ stage, set these calibration options.

```yaml
calibration:
  compression:
    n_representatives: 8
    feature_mode: best_layer
    projection_components: 4
```

## PR 10 · [quantization] Add opt-in gradient calibration and gradient-weighted OCTAV

**Based on** Samsung/TICO#782\
**Issue** Samsung/TICO#1152 (T5)\
**Calibration design** Samsung/TICO#1155

### What

Extends WrapQ's scheduler to run declared gradient-dependent collection
steps through an experimental entry point. Adds `mse_grad_octav` and
wires it into LLaMA PTQ.

### Why

Unweighted clipping scores every activation equally. The task-loss gradient
can identify activation errors that matter more for the chosen calibration
objective. The adapter can supply that objective while the scheduler owns
replay and observer lifecycle.

### Key Design Decisions

- Collect ordinary ranges without gradients. The subsequent histogram step weights each activation by `|dL/dx|` and reuses the OCTAV solver.
- Capture gradients per consumer call so shared tensors and equal-shaped calls keep distinct observations. Restore existing parameter gradients and release per-sample state.
- Use teacher-forced next-token loss for LLaMA prefill and connected decode. Keep gradient collection behind an explicit recipe opt-in and preserve transactional conversion.

### Changes

- `tico/quantization/wrapq/grad_calibration.py`, `grad.py` and the calibration scheduler manage gradient replay and observation delivery.
- `tico/quantization/wrapq/observers/mse_octav.py` adds the gradient-weighted variant. The LLaMA adapter provides the loss, and the Circle RMSNorm registration supports autograd.
- The observer lifecycle resolves gradient steps only for observers whose collection was armed.

### Tests

Checks cover a direct weighting formula, shared and repeated calls,
gradient-state isolation, retries, inference-mode handling, atomic freeze
and connected LLaMA prefill/decode.

```bash
python -m unittest \
  test.quantization.wrapq.observers.test_mse_grad_octav \
  test.quantization.wrapq.test_grad_calibration \
  test.quantization.wrapq.test_grad_capture
```

### Example Scripts

Enable `experimental_grad_calibration: true` on the LLaMA PTQ stage and
select `observer: mse_grad_octav` in an affine spec for the intended
activation site.

## PR 11 · [quantization] Validate staged LLaMA export and report calibration perplexity

**Based on** Samsung/TICO#782\
**Issue** Samsung/TICO#1152 (T12)

### What

Adds checkpoint-to-Circle regression coverage for per-layer LLaMA export and
linked prefill/decode. Adds optional calibration perplexity to the recipe and
standalone evaluation flows.

### Why

A successful checkpoint load alone leaves export and KV handoff unchecked.
Calibration perplexity also helps diagnose a quantized model on the exact
windows it saw during calibration.

### Key Design Decisions

- Exercise the actual staged export and linked execution from a quantized checkpoint on a small synthetic model.
- Compute perplexity from summed next-token loss and total scored-token count. This preserves the objective when window batches are regrouped.
- Resolve or reload calibration windows using the floating-point model before loading the checkpoint in standalone evaluation. Keep the calibration diagnostic separate from held-out perplexity.

### Changes

- `tico/quantization/recipes/evaluation/llm.py` computes calibration perplexity. The LLaMA adapter publishes it as a recipe artifact.
- `tico/quantization/examples/evaluate.py` obtains the calibration inputs when the diagnostic is enabled. Export tests exercise the staged checkpoint path.

### Tests

Uses local synthetic checkpoints and token windows to check artifact layout,
linked execution, evaluation selection and the token-weighted score.

```bash
python -m unittest \
  test.quantization.recipes.evaluation.test_evaluation_selection \
  test.quantization.recipes.export.test_export_llama
```

### Example Scripts

```yaml
evaluation:
  enabled: true
  calibration_perplexity: true
```

Set `calibration.input_path` to a selection saved during the quantization run
and keep the source settings that produced it.

## PR 12 · [quantization] Add LLaMA GPTQv2 + PTQ presets and replay controls

**Based on** Samsung/TICO#782\
**Issue** Samsung/TICO#1152 (T6, T9 and preset integration)

### What

Adds LLaMA override selectors for layer norms, softmax and KV roles, plus
GPTQv2 + PTQ presets for affine INT16 and mixed MXINT8 activations.
Adds integration controls for quantization, export and sequential replay.

### Why

The port needs a recipe that exercises the GPTQv2 factory, native-input replay
and PTQ grid handoff together. Separate selectors let a recipe tune attention
compute grids and persistent KV storage grids independently.

### Key Design Decisions

- Keep model-specific selector aliases in the LLaMA adapter. Use explicit overrides for targets outside decoder layers.
- Select the GPTQv2 factory explicitly and enable native replay. PTQ consumes the GPTQ weight grids using the existing handoff contract.
- Use the floating-point model and classic W4A16 as controls. Check Circle reference parity for affine variants and structural verification for MX. T9 records decoder call counters for the current sequential pipeline.

### Changes

- `tico/quantization/recipes/adapters/llama.py` defines the aliases. The override policy guide documents compute, storage and residual boundaries.
- `llama_universal_gptqv2_quantize.yaml` and `llama_universal_gptqv2_mx_override_policies.yaml` provide the two recipes under `tico/quantization/examples/configs/`.
- Integration tests exercise GPTQ grid reuse, prefill/decode, Circle export and the capture/replay/PTQ call counters.

### Tests

Synthetic CPU controls cover floating-point execution, classic W4A16,
GPTQv2 with affine INT16, and GPTQv2 with MX. The replay audit checks zero
decoder forwards during input capture, grid handoff and one runtime pass
for MinMax PTQ.

```bash
python -m unittest \
  test.quantization.recipes.test_override_policies \
  test.quantization.recipes.integration.test_gptq_ptq_sequential_control \
  test.quantization.recipes.integration.test_gptqv2_ptq_mx_control
```

### Example Scripts

```bash
python -m tico.quantization.examples.quantize \
  --config tico/quantization/examples/configs/llama_universal_gptqv2_quantize.yaml \
  --set runtime.device=cpu
```

For the MX recipe, select `llama_universal_gptqv2_mx_override_policies.yaml`.
The recipe CLI uses the configured model and dataset. The synthetic test
commands above use local fixtures.
