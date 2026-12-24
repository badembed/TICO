# Gemma 4 replay experiments

For the experiment plan, a worked example and rules for choosing a policy,
see [How to choose a Gemma 4 activation policy](gemma4_replay_search.md).

Use this experiment to answer two questions.

1. Which activation policy gives the lowest loss with the same GPTQ weights?
2. Can a cheap check on one MLP find the best policies before full-model scoring?

A GPTQ checkpoint (W0) saves the optimized weights and their quantization grids.
Loading W0 skips GPTQ. Ordinary post-training quantization (PTQ) still runs the
model on calibration data for each policy. Replay also saves the inputs to the
selected Linear layer and the frozen baseline. It can then calibrate each
candidate on the same inputs without repeating that model pass.

## Choose a model

Run the commands in one shell from the TICO root. Use a CUDA environment with
TICO, Transformers with Gemma 4 support, Accelerate, torchvision, Pillow,
datasets and PyYAML. You need access to the model, VQAv2 and WikiText-2.
For a local model, set the same `model.name_or_path` in all four presets.
Loading W0 still requires the original model and processor.

For a quick CPU check with synthetic data, use the
[Tiny Gemma 4 smoke test](../../recipes/debug/README.md#tiny-gemma-4-replay-smoke-test).
To compare policies on a trained text model on CPU, use the
[Laghu-Base replay guide](laghu_replay.md).

| Step | E2B | E4B |
| --- | --- | --- |
| Save W0 | [w0](gemma4_e2b_replay_w0.yaml) | [w0](gemma4_e4b_replay_w0.yaml) |
| Capture and compare | [observer](gemma4_e2b_replay_observer.yaml) | [observer](gemma4_e4b_replay_observer.yaml) |
| Check the ranking | [layer](gemma4_e2b_replay_layer.yaml) | [layer](gemma4_e4b_replay_layer.yaml) |
| Run full PTQ | [final](gemma4_e2b_replay_final.yaml) | [final](gemma4_e4b_replay_final.yaml) |

Set `model=e4b` for E4B. The presets use separate output paths for each model.

```bash
export CUDA_VISIBLE_DEVICES=0
model=e2b
preset=tico/quantization/examples/configs/gemma4_${model}_replay
run=out/replay-$model
```

The replay presets target the input to `mlp.down_proj` in the first text layer that
shares KV state (zero-based layer 15 for E2B or 24 for E4B). One layer keeps
the cache small and makes it easier to trace a change in loss. E2B uses the
[8-bit PLE policy](gemma4_quantize_ple8.yaml). E4B follows the
[E4B weight policy](gemma4_e4b_quantize.yaml). Compare policies within one model.

This is a small trial. It uses two VQAv2 and six WikiText-2 training samples,
a 2048-token calibration limit and eight PTQ decode steps. For a larger study,
choose the GPTQ sample counts before step 1. Keep the PTQ calibration settings
in the observer, layer and final presets in sync.

## 1. Save W0 once

```bash
python -m tico.quantization.examples.quantize --config "${preset}_w0.yaml"
```

This writes `$run/w0.pt`. If you already have a
[compatible W0](README.md#gemma4-gptq-checkpoint), set its path in the other
three presets and skip this step. Keep the original W0 for the entire study.

## 2. Capture inputs and compare policies

Start with an unused cache path and a fresh report directory.

```bash
python -m tico.quantization.examples.inspector --mode observer-replay \
  --config "${preset}_observer.yaml" --output-dir "$run/observers"
```

The inspector loads W0, locks the weight grids and runs baseline calibration.
It saves the selected prefill and decode inputs and the frozen baseline in
`$run/calib/`. It then evaluates the baseline and each candidate on the full
model using a small part of WikiText-2 validation.

| Candidate | What changes at the selected input |
| --- | --- |
| `minmax` | Use the observed range. This can match the baseline. |
| `mse` | Find clipping bounds per batch and combine the ranges. |
| `dataset_mse` | Minimize total squared error across calibration samples. |
| `octav` | Use the dataset histogram to choose clipping bounds with OCTAV. |
| `mx8` | Use dynamic MXINT8 blocks along the last axis. |

The first four use affine INT16. The MXINT8 comparison also changes the format.
Check for `"status": "complete"` in `$run/observers/results.json`. In
`results.csv`, compare rows for the same task. Perplexity (PPL) and cached
negative log-likelihood (NLL) use different windows. Lower values are better.

## 3. Check whether local scores predict model quality

```bash
python -m tico.quantization.examples.inspector --mode layer-replay \
  --config "${preset}_layer.yaml" --output-dir "$run/validate"
```

Layer replay loads the disk cache from step 2. It also records MLP inputs on
short validation windows. Each candidate sees the same MLP inputs. The default
score measures normalized mean squared error against the MLP output with only
the selected input quantizer disabled. This isolates the local change. A full
forward pass also captures how that change affects later layers.

If you only need layer scores, you can skip step 2. Add
`--set 'observer_replay.cache.mode=save'` to the first layer run with an unused
cache path. Later runs use the default `load` setting.

The default `validate` mode scores every candidate and the baseline on both
sets of WikiText-2 validation documents. Four short windows of 128 tokens
serve for selection. Two windows of 512 tokens from other articles serve for
the development check. These scores use replayed policies. Independent full
PTQ checks are optional.

```bash
python - "$run/validate/study.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as f:
    study = json.load(f)
if study["status"] != "complete":
    raise SystemExit("The study did not finish")
print("Local shortlist", study["shortlist"])
print("Finalists by short NLL", study["finalists"])
rows = study["results"]
for name in sorted(rows, key=lambda k: rows[k]["development"]["mean_nll"]):
    row = rows[name]
    print(name, row["development"]["mean_nll"], "duplicate of", row["duplicate_of"])
PY
```

The first row has the lowest development mean NLL. Check whether it or an
equivalent grid appears in `finalists`. The shortlist keeps up to three
distinct grids and short NLL orders them. A `duplicate_of` entry means two
policies produced the same grid. If the best grid is missing, try a wider
shortlist or more selection windows. Repeat on more documents before drawing
conclusions from small differences.

## 4. Run full PTQ for the selected policy

Choose the policy on validation data before using the test split. Replace
`octav` below with the selected name. Each candidate YAML contains the whole
PTQ stage, including the original weight policy. Replacing `pipeline.1` keeps
the W0 load in `pipeline.0`.

```bash
winner=octav
stage=$(cat "$run/validate/$winner.yaml") &&
python -m tico.quantization.examples.quantize \
  --config "${preset}_final.yaml" --output-dir "$run/final-$winner" \
  --set "pipeline.1=$stage"
```

If the baseline wins, run the final preset without an override.

```bash
python -m tico.quantization.examples.quantize --config "${preset}_final.yaml"
```

The final run calibrates the whole model from W0 and prints WikiText-2 test
PPL. It saves `quantized_model.pt` and `effective_quantize_config.yaml` in
`$run/final-<name>/`. This measures eager text quality. Image tasks and device
execution need separate checks.

## Repeat or extend the experiment

Use a fresh output directory for each command. The YAML files set the W0 and
cache paths. Changing only `--output-dir` moves the report, leaving both inputs
in place.

### Verify replay against full PTQ

Run this after step 2. It reuses the cache and checks MXINT8 against a separate
full PTQ run. Look for `verification` equal to `exact` on the `mx8` row in
`results.json`. Each name in the list adds one full PTQ run and evaluation.

```bash
python -m tico.quantization.examples.inspector --mode observer-replay \
  --config "${preset}_observer.yaml" --output-dir "$run/check-mx8" \
  --set 'observer_replay.cache.mode=load' \
  --set 'observer_replay.verify_full_ptq=[mx8]'
```

### Measure the cost of screening

Use `cascade` after checking the ranking in `validate`. Only the local shortlist
advances to short scoring, and at most three finalists reach the long windows.
Compare timings with the same W0, candidates and document hashes. Keep full
PTQ controls in a separate run.

```bash
python -m tico.quantization.examples.inspector --mode layer-replay \
  --config "${preset}_layer.yaml" --output-dir "$run/cascade" \
  --set 'layer_replay.mode=cascade'
```

### Try gradient scoring

This changes how the shortlist is ranked. It adds backward passes on the
original floating-point model and needs extra memory. The candidate policies
stay the same. See
[native gradient scoring](../../recipes/debug/README.md#native-gradient-scoring)
for the metrics and memory limits.

```bash
python -m tico.quantization.examples.inspector --mode layer-replay \
  --config "${preset}_layer.yaml" --output-dir "$run/grad" \
  --set 'layer_replay.gradient_scoring={max_bytes: 1073741824, probes: 0, metric: seq_grad2}'
```

For a separate comparison against floating-point logits, add
`--set 'layer_replay.fp_max_bytes=1073741824'` to step 3 in a fresh output
directory. This enables KL divergence on the short windows with a 1 GiB
logit cache limit. Both options require W0 to include the original weight
fingerprint.

### Decide what to reuse

| Change | Where to restart |
| --- | --- |
| Candidate list | Reuse W0 and the cache. Update both replay presets. Use `observer_replay.cache.mode=load` for step 2 or start at step 3. |
| Selection windows, shortlist or scoring | Repeat step 3 with the same cache. |
| Target layers, PTQ calibration inputs or order, decode steps, baseline PTQ policy or replay code | Capture a fresh cache in step 2 using a compatible W0. Update both cache paths. |
| Model, GPTQ settings or GPTQ calibration data | Start at step 1 with new W0 and cache paths. |

Keep checkpoints and caches private and load only trusted files. When adding
layers, raise `layer_replay.representatives` to cover all layer groups. Use
the number of target layers to score every layer locally.

Estimate cache bytes by multiplying the number of positions (including
padding and decode) by the sum of selected input widths and four bytes for
FP32. The 2 GiB disk cache limit covers activation tensors. Allow extra space
for the baseline, model, temporary tensors and reports. See the
[replay reference](../../recipes/debug/README.md#observer-replay) for cache
checks and [layer replay](README.md#gemma4-layer-replay) for the other limits.
