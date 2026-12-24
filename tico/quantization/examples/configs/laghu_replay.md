# Run Gemma 4 text replay on a Mac

Use [Laghu-Base](https://huggingface.co/udgamlabs/Laghu-Base) to compare
activation policies on a trained causal language model. The presets use CPU
and FP32. Each preset loads the experimental
[Gemma4TextAdapter](../../recipes/adapters/gemma4_text.py) through
`extensions` and selects `model.adapter: gemma4_text`. The family stays
`gemma4`. The standard E2B and E4B recipes keep their original adapter.

The adapter uses a tokenizer and a dense `Gemma4ForCausalLM`. Laghu has no
vision tower or per-layer embeddings (PLE). Use raw text, keep PLE scale
fusion off and use `calibration.datasets` for text sources. Supported
evaluation tasks are `ppl` and `cached_nll`. Export saves a PyTorch PTQ
checkpoint. This experiment measures fake-quantized quality on CPU.
It does not test Circle execution or device latency.

## Setup

Run the commands in one shell from the TICO root. Use a TICO environment with
Transformers that supports Gemma 4, Accelerate, datasets and PyYAML. The first
run needs access to the pinned model revision and WikiText-2. Keep the same
model, tokenizer, code and runtime settings across runs. Use a fresh output
directory for each study. The thread limits below are optional.

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
preset=tico/quantization/examples/configs/laghu_replay
run=out/replay-laghu
```

## 1. Save the GPTQ weights

The [W0 preset](laghu_replay_w0.yaml) runs 4-bit GPTQ on the text decoder.
It uses eight 128-token samples from WikiText-2 train. It saves the weights
and their quantization grids in `$run/w0.pt`. Keep W0 fixed while comparing
activation policies. The later steps still load the original model.

```bash
python -m tico.quantization.examples.quantize --config "${preset}_w0.yaml"
```

## 2. Compare activation policies

The [observer preset](laghu_replay_observer.yaml) saves the baseline and
calibration inputs in `$run/calib`. It changes only the input to
`mlp.down_proj` across all text layers. Each candidate uses one policy across
those sites. MinMax, MSE, dataset MSE and OCTAV run in INT16 and INT8.
The ninth candidate uses dynamic MXINT8.

```bash
python -m tico.quantization.examples.inspector --mode observer-replay \
  --config "${preset}_observer.yaml" --output-dir "$run/observers"
cat "$run/observers/results.csv"
```

The quick check uses two overlapping PPL windows and two cached target
tokens from validation. Use it to spot large errors. Small differences on
this sample can change order on longer text.

## 3. Check the ranking and replay accuracy

The [layer preset](laghu_replay_layer.yaml) loads the disk cache. It compares
local MLP errors with model loss on four short validation windows and two
longer windows from different articles. The optional overrides below add
gradient scoring and repeat full PTQ for MXINT8 to check replay. Omit both
`--set` lines for a faster run.

```bash
python -m tico.quantization.examples.inspector --mode layer-replay \
  --config "${preset}_layer.yaml" --output-dir "$run/validate" \
  --set 'layer_replay.gradient_scoring={max_bytes: 268435456, probes: 0, metric: seq_grad2}' \
  --set 'observer_replay.verify_full_ptq=[mx8]'
```

```bash
python - "$run/validate/study.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as f:
    study = json.load(f)
if study["status"] != "complete":
    raise SystemExit("Incomplete study")
print("Finalists", study["finalists"])
rows = study["results"]
for name in sorted(rows, key=lambda k: rows[k]["development"]["mean_nll"]):
    row = rows[name]
    print(name, row["development"]["mean_nll"], row.get("duplicate_of"))
print("MXINT8 check", rows["mx8"].get("full_ptq", {}).get("verification"))
PY
```

Lower mean NLL is better. Count identical grids once. With verification
enabled, look for `exact`. Repeat on more validation documents before
choosing a winner. To try new candidates with the same sites and baseline,
edit the layer preset and use a new output directory. If the model, W0,
calibration, sites or code change, capture a fresh cache in a new path.
Keep the PTQ calibration settings aligned across steps 2 through 4.

## 4. Run full PTQ and evaluate once on test data

Use the [final preset](laghu_replay_final.yaml) after selecting a policy.
It scans the WikiText-2 test split with a 2048-token window and can take
much longer than the pilot. The first command measures the baseline.
For the second run, replace `mx8` with your chosen candidate. The generated
YAML replaces the complete PTQ stage and keeps the W0 load in place.

```bash
python -m tico.quantization.examples.quantize --config "${preset}_final.yaml"

winner=mx8
stage=$(cat "$run/validate/$winner.yaml") &&
python -m tico.quantization.examples.quantize \
  --config "${preset}_final.yaml" --output-dir "$run/final-$winner" \
  --set "pipeline.1=$stage"
```

Compare test PPL under the same protocol. Each run writes
`quantized_model.pt` and the effective configuration to its own directory.
For a quick export check only, add `--set evaluation.enabled=false`.

Use the [search guide](gemma4_replay_search.md) to plan larger studies.
Carry promising candidates to [E2B or E4B](gemma4_replay.md) and repeat the
comparison there. The activation distributions, target layers and data
differ. Each model needs its own W0, cache and validation results.
