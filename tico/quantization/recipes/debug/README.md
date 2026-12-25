# Debug and Inspect Developer Guide

Debug utilities live in `tico.quantization.recipes.debug` and are exposed through
`tico/quantization/examples/inspector.py`.

The purpose of this package is to avoid accumulating one-off debug scripts under
`examples/`.

See the [CLI examples](../../examples/README.md#inspect--debug) for command entry
points and the [recipe developer guide](../README.md) for package responsibilities.

## Tiny Gemma 4 replay smoke test

Run this optional CPU integration test from the TICO root on macOS or Linux
in a configured test environment with Accelerate and Transformers vision
support (Pillow and a Torch-compatible torchvision).

```bash
./ccex test --include-internal -k TestGemma4ReplaySmoke
```

The first run fetches the pinned [tiny-random/gemma-4-e](https://huggingface.co/tiny-random/gemma-4-e)
snapshot (about 42 MB) into the Hugging Face cache. The default suite skips
the test before any download. For offline runs, use the populated cache or
point `GEMMA4_REPLAY_PATH` at a local copy of that snapshot.

```bash
HF_HUB_OFFLINE=1 ./ccex test --include-internal -k TestGemma4ReplaySmoke
GEMMA4_REPLAY_PATH=./models/gemma-4-e HF_HUB_OFFLINE=1 \
  ./ccex test --include-internal -k TestGemma4ReplaySmoke
```

The [test](../../../../test/quantization/recipes/integration/test_gemma4_replay_smoke.py)
uses the real tokenizer and image processor with synthetic text and a generated
image. It saves mixed W4/W8 GPTQ weights, reloads W0, captures prefill and
decode inputs, then restores the disk cache without another baseline pass.
It checks observer replay with PPL and cached NLL, exact layer replay against
full PTQ for MinMax, MSE OCTAV and MXINT8, FP KL, gradient scoring and agreement
between validation and cascade finalists.

W0, the activation cache and reports live in a temporary directory. The model
has random weights. Dataset names in the log identify the adapters exercised
by synthetic rows. No benchmark datasets are downloaded and the scores have
no model-quality interpretation.

## Weight replay

Run [Weight Replay](../../examples/configs/weight_replay.md) to compare
fixed W4 settings during Gemma 4 GPTQ. Start a separate observer replay
study for each selected W0.

## Observer replay

Prepare the [Gemma4 recipe](../../examples/configs/README.md#gemma4-observer-replay)
and run from the repository root with a fresh output directory.

```bash
python -m tico.quantization.examples.inspector --mode observer-replay \
  --config replay.yaml --output-dir ./out/replay
```

The inspector runs dataset preflight, restores W0 and prepares ordinary PTQ.
It records owned CPU copies of the Linear inputs during the first CALIB pass,
including prefill and every connected decode call. Each candidate calibrates
only local Linear copies with the imported weight grids. Baseline and candidates
each run the configured full-model evaluation. The inspector restores the original
observers after each evaluation and skips recipe export.

- Budget activation bytes as positions including padding and decode times
  input width times element size, summed across the selected layers.
  The limit covers tensor payloads. Allow extra space for model state,
  observers, serialization and evaluation. Overflow fails without truncation.
  Grouping repeats baseline calibration once per group.
- Disk mode writes one part per call and a frozen baseline, then publishes
  the manifest. Keep these data private. Load only trusted caches alongside
  the original W0. The loader checks code, baseline policy, calibration
  inputs and order, decode, target and part digests. Candidate lists can change.
- `verify_full_ptq` defaults to an empty list. Each named candidate adds an
  independent W0 load, full PTQ and evaluation. Exact checks cover frozen state,
  locked grids, request IDs, Linear and MLP outputs, logits and metrics.
  Tracing for verification adds evaluation overhead.
- Read `results.json` only when `status` is `complete`. It records group costs,
  policies, tensor digests, request and dataset information, cumulative process
  memory peaks, replay and evaluation times and separate verification costs.
  `control` indicates an unchanged site. Compare the same task in `results.csv`.
- For a permanent checkpoint replace the entire PTQ pipeline entry in a copy
  of the recipe with the contents of the chosen candidate's YAML. Remove
  `observer_replay`, disable evaluation, enable checkpoint export and run
  `python -m tico.quantization.examples.quantize --config winner.yaml`.
  Evaluate the saved checkpoint on reserved test documents using the
  [Gemma4 workflow](../../examples/README.md#gemma4-e2be4b-flow).

## Layer replay

Create a [layer replay recipe](../../examples/configs/README.md#gemma4-layer-replay)
and choose an output directory that does not exist.

```bash
python -m tico.quantization.examples.inspector --mode layer-replay \
  --config layers.yaml --output-dir ./out/layers
```

Local calibration uses the same CALIB events as observer replay. A separate
baseline QUANT pass records one input and the actual output of each sampled
MLP on selection documents. Each block runs independently with that fixed
input. The `target_off` reference bypasses only `down_proj.act_in` fake
quantization. The `baseline` reference measures drift from the original
quantized model. Gate, activation, up, multiply, weight grids and output
observers stay active. Later layers in a full candidate forward may see
different inputs. Only fixed-input block calls are compared for local parity.

Read `study.json` after `status` becomes `complete`. Each candidate YAML is a
complete PTQ stage as in [observer replay](#observer-replay).

- `validate` scores every policy and baseline on both sets. The local cache
  covers the union of the first two target layers, evenly spaced layers and
  stratified representatives. Strata use attention type, KV owner or consumer
  and actual projection input width. Each sampled layer represents its
  stratum population divided by its sample count.
- Error statistics sum valid FP64 squared differences and reference energy
  before division. MSE divides by coordinate count and NMSE divides by energy
  plus 1e-12, including for a zero reference. Empty masks and non-finite
  valid values fail. Saturation counts pre-rounding Linear input coordinates
  outside the representable range, including dynamic MXINT8 block limits.
- Rank unique execution grids by ascending target-off NMSE, short mean NLL
  or optional KL(FP || candidate) on matching prefixes. The cascade keeps
  the local shortlist, orders it by short NLL and leaves other candidates
  behind it in local order. Correlations use midranks and Kendall tau-b.
  Undefined correlations are null. Ties at a cutoff use candidate name.
  A hit includes any tied optimum. Recall uses the overlap with the best
  three development grids, or all available when fewer than three exist.
  Regret at K is the best development mean NLL among the first K minus the
  global minimum. Relative PPL loss is exp(regret) minus one.
- `cascade` runs stratified local scoring, then short evaluation of the
  shortlist and long evaluation of at most three finalists. Baseline short
  scoring is part of capture. Measure this mode separately for timing.
  Compare the same W0, candidates and document hashes. Report full controls
  separately. Small synthetic results alone cannot establish transfer to
  production windows or hardware.

## Native gradient scoring

Enable [gradient scoring](../../examples/configs/README.md#optional-gradient-scoring)
in a layer replay recipe and run the same inspector command with a fresh
output path. Use `validate` first. The experiment leaves the GPTQ handoff,
CALIB events and candidate grids unchanged.

Before loading W0, the inspector uses the native HF model in evaluation mode
with KV caching disabled. Parameters are temporarily frozen. The first selected
MLP output starts the graph and subsequent outputs remain connected. Hooks
return the live outputs to the decoder. Each batch produces one signed gradient
per invocation from the sum of shifted next-token cross-entropies. A missing
or disconnected boundary fails the run. Chat-prefix positions contribute
context and are excluded from the target loss.

Each candidate runs its real quantized MLP on the saved native input X.
Define δ as its output minus the matching native output Y. This includes
all differences between that FP block and the candidate. Use `native_nmse`
on exactly these pairs to isolate the effect of the scoring method. The QUANT
target-off ranking remains a separate comparison. Native scoring uses all
explicit targets, even when the QUANT comparison samples representatives.

Read `gradient_capture` for the CPU tensor bytes, forward and backward counts
and elapsed time. Each row's `gradient` stores the raw sums, scored token
count, error energy, normalized scores and elapsed time. Smaller scores
rank first. Divide the following sums by scored tokens across all sequences.

- `signed` sums G times δ, preserving the first-order direction.
- `abs_grad` sums |G| times δ².
- `seq_grad2` sums G² times δ². G differentiates the sequence loss, so its
  square includes cross-token terms. This statistic does not estimate an
  exact Hessian or Fisher matrix.
- `vjp_N` approximates the local quadratic term of KL(FP || candidate). For
  each probe, independently sample one label per scored position from detached
  FP probabilities and differentiate their summed negative log likelihood.
  Sum the products of this gradient and δ across calls and coordinates within
  each sequence, square each sequence projection and divide by two. Sum over
  sequences and average the first N probes.

Compare measured cascade time and development regret with gradient scoring
disabled. The native path uses ordinary autograd throughout. It requires
neither a custom Circle backward nor gradient-based observer calibration.

## Debug workflows

| Task | Guide |
|---|---|
| Trace FP vs PTQ module outputs | [Existing trace mode](#existing-trace-mode) |
| Compare prepared models across calibration batches | [Multi-batch side-by-side comparison](#multi-batch-side-by-side-comparison) |
| Check individual wrappers with synthetic inputs | [Wrapper smoke reference](wrapper_smoke/README.md) |
| Compare static export across two checkouts | [Static export regression verification](static_export_regression.md) |
| Validate recipes without downloading models or datasets | [Download-free CPU recipe validation](#download-free-cpu-recipe-validation) |

## Current pattern

`inspector.py` should stay thin. It should parse arguments, load a config, create a
`RecipeContext`, and dispatch to a reusable debug function. The
[trace mode](#existing-trace-mode) below is the standard config-driven example.

## Existing trace mode

It performs this flow:

1. Load the recipe config.
2. Load the model through the registered adapter.
3. Build calibration inputs through the adapter.
4. Deep-copy the FP model.
5. Build the PTQ config from the recipe's `ptq` stage through the adapter.
6. Apply the stage's `specs` / `override_policies` / `raw_overrides` with the same
   `apply_ptq_override_policies()` helper that `PTQStage` uses, resolving model
   structure from the copied model through the selected adapter's
   `build_quant_target_context()` (see
   [PTQ selector override structure](../adapters/README.md#ptq-selector-override-structure)).
   Invalid overrides raise here, before `prepare()`.
7. Prepare and calibrate the copied model.
8. Call `convert()` only when `--enable-quantization` is set.
9. Run the first calibration sample through the FP model and collect module
   outputs with forward hooks.
10. Run the same sample through the PTQ/converted model.
11. Print per-module `mean|diff|` and `max|diff|`.

Trace mode reflects the selected PTQ stage's selector/raw overrides, so its
prepared copy uses the same effective PTQ policy as a regular `ptq` stage run.
It does not re-run the full recipe pipeline: GPTQ, SpinQuant, SmoothQuant, and
GPTQ-to-PTQ qparam reuse are not executed. `--enable-quantization` only decides
whether `convert()` runs after calibration.

Typical command:

```bash
python -m tico.quantization.examples.inspector \
  --config tico/quantization/examples/configs/qwen3_vl_quantize.yaml \
  --mode trace \
  --interesting-modules model.language_model model.visual \
  --set calibration.datasets=vqav2:train:1
```

Use trace mode without `--enable-quantization` when debugging wrapper parity.
Use it with `--enable-quantization` when debugging fake-quantization error.

The output separates the two traces from their per-module differences:

```text
=== FP trace ===
[module.name] Tensor(shape=..., dtype=..., mean=..., min=..., max=..., std=...)

=== PTQ trace ===
[module.name] Tensor(shape=..., dtype=..., mean=..., min=..., max=..., std=...)

=== Side-by-side diff ===
module.name: mean|diff|=..., max|diff|=...
```

`--interesting-modules` accepts exact module names and parent module prefixes.
For example, `--interesting-modules model.visual` traces `model.visual` and its
descendant modules. Prefixes match dot-separated path components, so
`model.layers.1` does not select `model.layers.10`. When the option is omitted
or an empty prefix is supplied, all named modules are traced.

Trace mode intentionally reads model, calibration, and PTQ behavior from the
recipe config instead of hard-coding model-specific setup in the debug utility.
For a single Qwen3-VL calibration sample, use one dataset entry. Its explicit
count takes precedence over the global `calibration.n_samples` setting.

```yaml
calibration:
  datasets:
    - dataset: vqav2
      split: train
      n_samples: 1
  seq_len: 2048

pipeline:
  - name: ptq
    activation: int16
    linear_weight: uint8
```

## Multi-batch side-by-side comparison

`tico.quantization.recipes.debug.trace` also owns `trace_parity()` and
`merge_diff_stats()` for comparing two models that are already prepared:

```python
from tico.quantization.recipes.debug.trace import merge_diff_stats, trace_parity

trace_parity(fp_model=fp_model, q_model=q_model, ctx=fp_ctx)
```

How it differs from the inspector's trace mode:

- `trace_ptq_parity()` copies the FP model, prepares and calibrates the copy with
  the recipe's PTQ policy, and compares the first calibration sample only.
- `trace_parity()` does not load, quantize, or export anything. It takes two
  prepared models and iterates over every input in `ctx.calibration_inputs`,
  running the FP model and then the quantized model on each batch.

The printed `mean|diff|`, `max|diff|`, and `peir` values are aggregates of the
per-batch summaries: `min`/`max` are the extremes across batches, and `mean`,
`peir`, and squared `stddev` are running averages that give every batch equal
weight regardless of its element count. They are not pooled statistics over all
elements.

The existing CLI is unchanged. `examples/compare_side_by_side.py` still owns
config loading, extension loading, adapter selection, model preparation, and
calibration-input preparation, then calls the debug-owned `trace_parity()`:

```bash
python -m tico.quantization.examples.compare_side_by_side \
  --config tico/quantization/examples/configs/llama_universal_gptq_quantize.yaml
```

### Comparing nested outputs

`tico.quantization.wrapq.utils.introspection.compare_outputs()` returns tensor
difference statistics by default. With `full_tensor_diff=True`, it returns signed
float32 tensor differences at every depth, including tensors nested in lists,
tuples, dictionaries, and object fields. `compare_side_by_side()` requests these
full differences for `interesting_modules`; other modules retain compact
statistics. Use this API when a summary identifies a mismatch and the individual
output elements need inspection.

## Static runtime token helpers

`token_mask.py` owns the shared padded-text mask, padding-layout, position-ID,
and last-token-index calculations used by the LLaMA and Qwen3-VL debug runtimes.
The runtime modules retain their existing private helper names as import aliases.

## When to add a debug mode

Add a debug mode when the workflow is for developers rather than normal users:

- FP vs PTQ or FP vs converted output comparison
- module-level tensor tracing
- wrapper parity checks
- export input inspection
- static runtime path verification
- shape or mask debugging
- synthetic input smoke checks

Add `recipes/debug/<mode>.py` and expose it through
`examples/inspector.py --mode <mode>`. The
[recipe responsibility map](../README.md#responsibility-boundaries) explains when
to choose a debug mode, preset, adapter, or public entrypoint.

## Step-by-step: adding a new inspect mode

Assume the new mode is `layer_parity`.

### 1. Add a debug module

```text
tico/quantization/recipes/debug/layer_parity.py
```

Skeleton:

```python
from __future__ import annotations

from tico.quantization.recipes.context import RecipeContext


def run_layer_parity(ctx: RecipeContext, *, module_name: str) -> None:
    # Build or locate the target module.
    # Run FP and quantized paths.
    # Print compact numeric summaries.
    pass
```

### 2. Add an inspect mode

In `examples/inspector.py`, add `"layer_parity"` to the existing `--mode`
choices, then add the argument and dispatch branch below.

```python
from tico.quantization.recipes.debug.layer_parity import run_layer_parity

parser.add_argument("--module-name", default=None)

...

if args.mode == "layer_parity":
    run_layer_parity(ctx, module_name=args.module_name)
```

### 3. Add config if needed

If the debug mode needs unusual model args or calibration shapes, add a config
preset under `examples/configs/`:

```text
qwen3_vl_layer_parity_debug.yaml
```

### 4. Add a smoke test

Debug modes should have a small test that verifies imports, argument parsing, and
basic execution with tiny inputs or mocks.

## Output conventions

Debug modes should print compact summaries instead of dumping large tensors.

Recommended tensor summary:

```text
Tensor(shape=(1, 128, 4096), dtype=torch.float32, mean=..., min=..., max=..., std=...)
```

Recommended parity summary:

```text
module.name: mean|diff|=0.00012345, max|diff|=0.01234567
```

If a mode writes artifacts, put them under `export.output_dir` or an explicit
`--output-dir` flag. Do not write into the repository tree by default.

## Breakpoints and interactive debugging

Do not leave unconditional breakpoints in committed debug utilities.

Acceptable:

```python
if enable_breakpoint:
    breakpoint()
```

Not acceptable:

```python
breakpoint()
```

## Debug checklist

Before merging a new debug utility:

- It lives under `recipes/debug/`.
- It is exposed through `examples/inspector.py` if it is useful to other
  developers.
- It does not require editing source code to choose modules or breakpoints.
- It prints compact summaries, not full large tensors.
- It respects config-provided device, dtype, and calibration settings.
- It does not import from another example script.
- It has at least a small smoke test or documented manual command.

## Download-free CPU recipe validation

The CPU runner creates deterministic random HF models, uses the real adapters and
PTQ stage, and executes saved Circle files with the reference runtime. No model
weights or datasets are downloaded. Run it from the installed development tree:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -m tico.quantization.recipes.debug.cpu_validation \
  --output ./out/cpu-validation-NEW
```

The default runs static/comparator regressions, real generation, cache coverage,
small in-memory evaluation, and actual Circle conversion/execution sequentially.
Use `--stage regression`, `generate`, `coverage`, `evaluation`, or `circle` to rerun
one stage in a new directory. Unit-stage reports include the actual test count;
zero tests or any skip cannot establish a pass. `--baseline-repo /path/to/baseline`
compares the same frozen checkpoint with that checkout's exporter. Select and
record a revision that supports the fixture's checkpoint and static profile; the
runner does not recalibrate it. `--fixtures /path/to/prior/fixtures` reuses trusted
local checkpoints only when their checkpoint and effective-config hashes match
their recorded calibration provenance.

The bounded Llama and Qwen fixtures use two decoder layers, GQA with two query
heads and one KV head, native context 128, calibration samples of eight tokens,
export capacities 16/32 and eager prefill 48 plus four connected decode steps.
W4A16 means actual frozen four-bit linear weights and sixteen-bit activations;
embedding/LM-head weights use the standard explicitly recorded unsigned eight-bit policy.
Qwen includes a local RGB image, a real vision block, mRoPE and fixed external
mask/RoPE/KV stage inputs. Extra focused tests exercise head dimension 128 and a
non-square image grid. Gemma's small evaluation smoke explicitly disables PLE
and shared KV and does not establish those features' coverage.

The Circle stage includes Llama bundle/full-model export, Qwen static capacities
16 and 32, export/eager isolation, and an image-conditioned Qwen chain. That chain
writes actual Circle prefill delta-K/V into separate per-layer host buffers and
passes them into four one-token decodes. The final decode uses S-1 valid past
positions, masks padded slots and uses positions from the actual HF mRoPE host
calculation. Every saved stage's local Torch/Circle outputs, including delta-K/V,
are compared with `atol=1e-5`, `rtol=1e-4`. Strict numerical failures retain their
nonzero exit code; the runner never treats a matching old/new failure as strict
parity success. Detailed classification requires the recorded baseline evidence.

Each invocation preserves command lines, working directory, dependency versions,
resource limits, source digest, seed, effective configs, checkpoint hashes,
stdout/stderr and original child exit codes. Checkpoints, Circle files and tensor
archives remain under the caller's output directory and must not be committed.
An existing directory is refused. Missing dependencies, failed stages and skipped
checks remain visible in `summary.json`.

These checks cover software contracts and small numerical boundaries. Random-model
PPL and generated IDs are execution evidence, not pretrained quality. Large
pretrained accuracy, full 2048-token model capacity and NPU integer behavior or
performance remain outside this runner's scope.

Missing-cache-coverage rejection and frozen-state preservation are covered by the
focused CPU regression suite, including models that intentionally omit the
required calibration path:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -m tico.quantization.recipes.debug.cpu_validation \
  --stage coverage --output ./out/cpu-coverage-NEW
```

### Replay saved connected Qwen calls

A connected-chain result can be reproduced from the bounded Qwen fixture's saved
host calls without recalibration or re-export. Select a source checkout that can
load the same trusted frozen checkpoint and supports the recorded stage
boundaries. Supply its matching saved Circle stages and the original connected
run's evidence directory. The `baseline/before/artifacts` path below requires a
run with `--baseline-repo`. For the default run, use `candidate/before/artifacts`
with the matching checkout. Run the tool by absolute path from that checkout so
normal imports select the intended TICO source:

```bash
cd /path/to/reference-checkout
PYTHONPATH=/path/to/reference-checkout OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 \
python /path/to/tool-checkout/tico/quantization/recipes/debug/cpu_validation.py \
  --stage replay --repo /path/to/reference-checkout \
  --checkpoint /path/to/cpu-validation-NEW/fixtures/qwen3_vl.pt \
  --evidence /path/to/cpu-validation-NEW/qwen3_vl-16-connected \
  --artifacts /path/to/cpu-validation-NEW/qwen3_vl-16/baseline/before/artifacts \
  --output /path/to/connected-replay-NEW
```

Replay verifies the imported checkout and checkpoint hash, executes the real
adapters and runtime, and saves every output. It requires complete indexed input
and output array sets with matching counts, shapes and dtypes, and rejects
nonfinite values. A successful reproduction means all saved host inputs and both
Torch/Circle output arrays match the original run exactly. The separate
`strict_torch_circle_status` retains the numerical parity verdict; reproducing a
strict failure does not turn it into parity success. Repeat with capacity 32's
evidence and matching artifacts when needed. This mode replays the CPU fixture's
supported stage layout, not arbitrary model graphs.
