# Choose GPTQ settings at fixed W4

Weight Replay searches during the Gemma 4 GPTQ stage. It starts from the
original model. A post-GPTQ checkpoint (W0) already contains one choice of
weights. Use W0 for PTQ and [activation experiments](laghu_replay.md).

## Run the search

Follow the [CPU setup](laghu_replay.md#setup) and run from the TICO root.
Use a fresh output path for each run. The two presets pin the model revision
and use the text-only adapter.

```bash
configs=tico/quantization/examples/configs
python -m tico.quantization.examples.inspector --mode weight-replay \
  --config "$configs/laghu_weight_replay.yaml" --output-dir out/weight-laghu
python -m tico.quantization.examples.inspector --mode weight-replay \
  --config "$configs/udgam_weight_replay.yaml" --output-dir out/weight-udgam
```

The inspector requires one active GPTQ stage, no checkpoint key, and disabled
evaluation and export. It writes three study files alongside the effective
recipe. Keep the output local. The recipe may contain private settings.

| File | Use |
| --- | --- |
| `study.json` | Check the W0 ID, sample counts, errors and selected zero-based index per module. |
| `selected.json` | Reapply the full policy map with the same split. |
| `w0.pt` | Load the selected weights and grids directly into PTQ. |

## Configure the search

Both [Laghu](laghu_weight_replay.yaml) and [Udgam](udgam_weight_replay.yaml)
use 32 training batches. The first 24 fit GPTQ. The last eight score the
candidate weights. The stage settings define candidate zero. List only changes
to that baseline under `weight_replay.candidates`.

```yaml
weight_bits: 4
perchannel: true
groupsize: -1
static_groups: false
percdamp: 0.1
actorder: true
mse: mse
weight_replay:
  holdout_batches: 8
  min_improvement: 0.01
  candidates:
    - {percdamp: 0.03}
    - {actorder: false}
    - {mse: null}
```

- Each candidate may change damping (`0 < percdamp <= 1`), column ordering
  (`actorder`) or grid fitting (`mse` can be `null`, `mse` or the slower
  `mse_for_gptq`). Duplicate policies and other keys fail validation.
- Only W4 decoder Linear modules participate. Explicit W8 overrides, the
  vision path and the language model head follow ordinary GPTQ settings and
  use all batches if enabled. The grid layout and bit widths stay fixed.
- `holdout_batches` defaults to zero, which scores on the fit inputs. Always
  keep at least one fit batch. Use training data for both groups.
- The quantizer collects input Gram matrices once per block. It reruns GPTQ
  on copies of each original weight and fit matrix. The local score is
  `||X (Q - W)^T||² / ||X W^T||²`, computed from the scoring Gram matrix.
  With zero reference energy the score uses scaled squared error. The bias
  is excluded. Each additional policy costs another local GPTQ solve.
  A separate scoring split needs another input Gram matrix per target.
- Keep the first lowest score that improves on the baseline by more than
  `min_improvement` (default zero, range `[0, 1)`). Otherwise keep the
  baseline. Projections in one block share the original block execution.
  The next block receives outputs from the selected block.

## Reuse the result

Run full PTQ and evaluate Laghu using the selected W0. The final preset
keeps GPTQ grids locked. For Udgam use its own W0, model ID and revision.

```bash
python -m tico.quantization.examples.quantize \
  --config "$configs/laghu_replay_final.yaml" \
  --set pipeline.0.checkpoint.path=out/weight-laghu/w0.pt \
  --set export.output_dir=out/weight-laghu/final

python -m tico.quantization.examples.quantize \
  --config "$configs/laghu_replay_final.yaml" \
  --set model.name_or_path=udgamlabs/Udgam-384M-Base \
  --set model.revision=8dd0567d9af442f1a8ae04f55b91c9b5ab1f2e0d \
  --set pipeline.0.checkpoint.path=out/weight-udgam/w0.pt \
  --set export.output_dir=out/weight-udgam/final
```

To rebuild W0 from the original model, replace the entire search mapping.
The selected map must cover exactly the W4 decoder module names. Keep the
model revision, seed, calibration order, runtime and grid settings unchanged.

```bash
python -m tico.quantization.examples.quantize \
  --config "$configs/laghu_weight_replay.yaml" \
  --set "pipeline.0.weight_replay=$(cat out/weight-laghu/selected.json)" \
  --set 'pipeline.0.checkpoint={mode: save, path: out/weight-laghu/rebuilt.pt}'
```

Compare end-to-end perplexity with uniform GPTQ on the same fit inputs and
the same PTQ recipe. Local error can improve while language quality declines.
Use fresh activation caches for every W0. CPU fake quantization measures
quality only. It does not validate packed Circle storage or device execution.
