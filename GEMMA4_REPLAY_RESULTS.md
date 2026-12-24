# Gemma 4 text quantization experiments

## Main findings

On Laghu-Base, changing GPTQ settings lowered test perplexity (PPL) from
22.4845 to 17.5584 at the same weight precision. The tuned model had lower
loss on all 24 test articles. This is a **21.9% drop in PPL**. The largest
single gain in the search came from increasing GPTQ damping. The selected
recipe uses `percdamp=0.1`, `mse=mse` and 24 samples of 256 tokens for GPTQ.

Keep INT16 for the best measured quality on Laghu. If the input to the MLP
down projection must use eight bits, MXINT8 is the strongest option tested.
It raised PPL by 0.076% on the tuned checkpoint. It needs dynamic block
scales. A static INT8 observer has different runtime requirements.
For static INT8 on Laghu, asymmetric MSE had the lowest validation loss.
Asymmetric OCTAV was close and took about 2 s to calibrate versus 69 s
for asymmetric MSE across all 28 target sites in this run.

The Udgam study uses one tuned GPTQ checkpoint (W0). It tests whether the
activation results carry over to a larger model. A comparison against
default GPTQ on Udgam would require another W0.

On Udgam, use INT16 for the lowest measured loss, MXINT8 if dynamic
block scaling is available and eight bits are required, or OCTAV for
static INT8. The PPL costs relative to INT16 were 0.035% for MXINT8
and 1.65% for OCTAV. These choices apply only to the tested MLP inputs.

For the next model, start with per-tensor observers. Check both symmetric
and asymmetric OCTAV, MSE and dataset MSE. Include MXINT8 if the target
supports dynamic scales. In the [extended search](#extended-search-on-the-two-tuned-checkpoints)
the per-channel variants lost quality on both models with this calibration
budget. The [ranking comparison](#can-we-shortlist-static-int8-policies-cheaply)
shows which low-cost metrics found the strongest static candidates.

## Held-out results

Each model sees the same 24 WikiText-2 test articles and token IDs. Each
article contributes 511 next-token predictions from its first 512 tokens.
This gives 12,264 scored tokens per run. This is a subset of the test split.
Lower PPL is better. We use the exponential of the mean negative log
likelihood (NLL). Test runs use full PTQ for each quantized recipe.

| Model | Decoder weights | Input to `mlp.down_proj` | Mean NLL | PPL |
| --- | --- | --- | ---: | ---: |
| Laghu-Base | FP32 reference | FP32 | 2.683174 | 14.6315 |
| Laghu-Base | Original W4 | INT16 | 3.112826 | 22.4845 |
| Laghu-Base | Tuned W4 | INT16 | 2.865530 | 17.5584 |
| Laghu-Base | Tuned W4 | MXINT8 | 2.866293 | 17.5718 |
| Udgam-384M-Base | FP32 reference | FP32 | 2.836925 | 17.0632 |
| Udgam-384M-Base | Tuned W4 | INT16 | 2.857149 | 17.4118 |
| Udgam-384M-Base | Tuned W4 | MXINT8 | 2.857503 | 17.4180 |
| Udgam-384M-Base | Tuned W4 | Static INT8, OCTAV (follow-up) | 2.873536 | 17.6995 |
| Udgam-384M-Base | Tuned W4 | Static INT8, asymmetric dataset MSE | 2.890592 | 18.0040 |

For Laghu the 95% paired bootstrap interval for the PPL reduction is
20.24% to 23.42%. For MXINT8 compared with INT16 on the same tuned W4,
the interval for the PPL increase is 0.036% to 0.117%. We resample whole
articles in pairs 10,000 times with seed 711. The intervals describe
variation across these articles. We used a single calibration seed.

On Udgam, switching the down projection input from INT16 to MXINT8
changed PPL by +0.035%. The 95% paired interval spans −0.006% to +0.076%.
MXINT8 had lower NLL on nine of 24 articles. This sample shows a small
difference and gives no evidence that MXINT8 improves prediction quality.
The asymmetric dataset MSE control increased PPL by 3.40% relative to INT16
(95% interval from +2.80% to +4.09%). It had higher loss on all 24
articles. We chose this static control from the Laghu validation results
before evaluating the Udgam test subset.

## Weight search on Laghu

Each row uses a separate W0 and the same PTQ recipe. Calibration uses
WikiText-2 train. The search uses eight validation articles with 384 tokens
each, giving 3,064 scored targets. MSE here selects the **weight** grid.

| GPTQ samples × length | `percdamp` | `mse` | Validation PPL |
| --- | ---: | --- | ---: |
| 8 × 128 | 0.01 | null | 22.7763 |
| 8 × 128 | 0.10 | null | 19.4813 |
| 8 × 128 | 0.10 | mse | 19.0432 |
| 24 × 256 | 0.10 | null | 18.2763 |
| 24 × 256 | 0.10 | mse | 17.7312 |

The native FP32 reference scored 15.3687 on these eight articles.
On 12 additional validation articles with 512 tokens each, FP32 scored
16.7794, original W4 scored 25.2641, tuned W4 scored 20.1013 and tuned
W4 with MXINT8 scored
20.1183. This confirmed the weight recipe before the test comparison.
The sample count and length changed together. Their individual effects
remain unknown.

## Initial activation search

Each column reuses one W0. Replay changes the input observer of
`mlp.down_proj` in every decoder layer. All other activation settings stay
fixed. We score every policy on the same eight validation articles as the
weight search. The extra four 128-token selection windows use different
articles. All table values are PPL.

| Policy | Laghu original W4 | Laghu tuned W4 | Udgam tuned W4 |
| --- | ---: | ---: | ---: |
| INT16 baseline | 22.7763 | 17.7312 | 18.1738 |
| INT8 MinMax | 26.0719 | 19.1793 | 19.6491 |
| INT8 MSE | — | 18.5345 | 18.6426 |
| INT8 dataset MSE | 26.1493 | 18.6558 | 18.4065 |
| INT8 OCTAV | — | 18.6951 | 18.2610 |
| INT8 dataset MSE, asymmetric | 24.9817 | 18.4512 | 18.7483 |
| INT8 MinMax, per channel | 44.1857 | — | — |
| INT8 MinMax, per channel, asymmetric | 48.1491 | — | — |
| MXINT8 | 22.7820 | 17.7424 | 18.1781 |

A dash means the policy was outside that run. Static observers use one
symmetric grid per tensor unless stated otherwise. The per-channel runs
use axis 2. MXINT8 uses axis -1 and nearest rounding.

For tuned Laghu, the gradient shortlist missed the best static INT8
candidate, asymmetric dataset MSE. Use `validate` mode when comparing
static observers. Check the ranking on longer documents before relying on
`cascade` mode. The first 191-token pilot favored MXINT8 slightly. Its
advantage disappeared on the larger sample.

The best static INT8 observer in the initial set changed across models.
Asymmetric dataset MSE ranked first among static policies on Laghu and
fourth on Udgam.
OCTAV ranked first among static policies on Udgam. MXINT8 was the closest
eight-bit policy to INT16 on both models. Transfer a set of candidates
and repeat the ranking on each target model.

## Extended search on the two tuned checkpoints

**74 of 74 model and policy pairs complete.** Laghu has 37 of 37
and Udgam has 37 of 37. The table shows validation PPL on the same
eight articles. Each policy applies to every decoder layer.

The search covers the five affine observers accepted by
[TICO observer replay](tico/quantization/recipes/debug/layer_replay/runner.py)
for the signed INT8 and INT16 formats in this experiment. It uses symmetric
and asymmetric grids and the default observer search settings. MinMax, MSE,
dataset MSE and OCTAV support both per-tensor and per-channel grids. MatMul
MSE requires a single grid per tensor. MXINT8 has one supported dynamic
block policy. This gives 36 static policies plus MXINT8 per model.

The two W0 files stay fixed. We restore the calibration cache once per
process and apply one candidate at a time. When all sites have the same
grid fingerprint as a previously scored policy, we reuse its measured loss.
We check that the locked weights and baseline state remain unchanged.
Every supported cell has a measured result.

| Grid | Observer | Laghu INT8 | Laghu INT16 | Udgam INT8 | Udgam INT16 |
| --- | --- | ---: | ---: | ---: | ---: |
| Tensor symmetric | MinMax | 19.1793 | 17.7312 | 19.6491 | 18.1738 |
| Tensor symmetric | MSE | 18.5345 | 17.7312 | 18.6426 | 18.1738 |
| Tensor symmetric | Dataset MSE | 18.6558 | 17.7312 | 18.4065 | 18.1738 |
| Tensor symmetric | MatMul MSE | 19.2082 | 17.7312 | 18.3878 | 18.1738 |
| Tensor symmetric | OCTAV | 18.6951 | 17.7319 | 18.2610 | 18.1747 |
| Tensor asymmetric | MinMax | 18.7203 | 17.7337 | 19.3421 | 18.1702 |
| Tensor asymmetric | MSE | 18.4313 | 17.7370 | 18.5524 | 18.1715 |
| Tensor asymmetric | Dataset MSE | 18.4512 | 17.7337 | 18.7483 | 18.1712 |
| Tensor asymmetric | MatMul MSE | 18.5027 | 17.7335 | 18.6694 | 18.1714 |
| Tensor asymmetric | OCTAV | 18.4653 | 17.7364 | 18.3491 | 18.1697 |
| Channel symmetric | MinMax | 32.1890 | 32.1679 | 22.7772 | 22.7970 |
| Channel symmetric | MSE | 32.2762 | 32.1679 | 22.7586 | 22.7970 |
| Channel symmetric | Dataset MSE | 32.4033 | 32.1679 | 22.9337 | 22.7970 |
| Channel symmetric | OCTAV | 32.4201 | 32.1788 | 22.9069 | 22.8102 |
| Channel asymmetric | MinMax | 35.4255 | 35.4179 | 25.6338 | 25.5586 |
| Channel asymmetric | MSE | 35.4390 | 35.4242 | 25.5692 | 25.5631 |
| Channel asymmetric | Dataset MSE | 35.4503 | 35.4276 | 25.6187 | 25.5571 |
| Channel asymmetric | OCTAV | 35.4703 | 35.4253 | 25.6096 | 25.5651 |
| Dynamic block | MXINT8 | 17.7424 | — | 18.1781 | — |

Gradient scoring uses four native FP forward passes and 20 backward
passes per model. The metrics are signed error, absolute gradient,
squared sequence gradient, native NMSE and one to four vector-Jacobian
product probes. They rank policies. They do not change the observer.
The experimental Grad-OCTAV observer needs a separate loss callback and
is outside the current replay interface. Batched MatMul MSE targets
attention. EMA and percentile are also outside this replay interface.

This matrix keeps the bit widths, W0 files, layer set and calibration
data fixed. It does not cover arbitrary observer hyperparameters,
mixed layer assignments, other weight recipes or other integer widths.

Each model produced 33 distinct sets of grids across all layers.

- **Laghu** reached 17.7312 with symmetric per-tensor INT16. MinMax,
  MSE, dataset MSE and MatMul MSE tied. Asymmetric per-tensor MSE
  gave the lowest static INT8 PPL at 18.4313.
- **Udgam** reached 18.1697 with asymmetric per-tensor INT16 OCTAV.
  Symmetric per-tensor OCTAV gave the lowest static INT8 PPL at 18.2610.
  The additional validation run below found only a small difference
  between INT16 OCTAV and INT16 MinMax.

The local results archive includes `all-policies.csv` for this table and
`policy-ranking.csv` for the ranking study. See `analysis-replay/CHECKS.md`
in the archive for the commands to verify the data and repeat the extended
search with `analysis-replay/extend.sh`.

## Can we shortlist static INT8 policies cheaply?

We compared the ten per-tensor INT8 policies on each model. We ranked
them on the four 128-token windows with each local metric. The reference
ranking uses mean NLL on the eight longer validation articles. Spearman
correlation measures rank agreement. A hit means the top three local
choices include the lowest-loss policy. Each additional vector-Jacobian
product (VJP) probe costs one backward pass per selection window.

| Metric | Laghu correlation | Hit | Udgam correlation | Hit |
| --- | ---: | --- | ---: | --- |
| Signed error | −0.648 | No | 0.467 | Yes |
| Absolute gradient | −0.212 | No | −0.455 | No |
| Squared sequence gradient | 0.164 | No | 0.964 | Yes |
| Native NMSE | −0.576 | No | −0.333 | No |
| VJP, 1 probe | 0.539 | Yes | 0.224 | Yes |
| VJP, 2 probes | 0.709 | Yes | 0.139 | Yes |
| VJP, 3 probes | 0.733 | Yes | 0.321 | Yes |
| VJP, 4 probes | 0.806 | Yes | 0.673 | Yes |

Four probes ranked the best static INT8 policy first on both models.
One probe was enough to keep both winners in the top three in this run.
These numbers come from a single selection seed. Repeat the study on
new documents before using any metric to discard candidates by default.

## Local run log

- **Laghu static INT8 confirmation** — we used full PTQ for the three
  strongest per-tensor static INT8 policies from the extended search on
  12 other validation articles. Asymmetric MSE scored 20.9679,
  asymmetric OCTAV scored 20.9747 and asymmetric dataset MSE scored
  20.9916. The differences are small. For OCTAV relative to MSE the 95%
  paired interval was −0.91% to +0.95%. The three recipes are close
  enough to consider calibration cost when selecting one. Replay across
  28 layers took 69.31 s for MSE, 2.25 s for OCTAV and 16.21 s for
  dataset MSE. Times exclude evaluation. For a fast static INT8 trial,
  start with asymmetric OCTAV on Laghu.
- **Udgam confirmation** — on the same 12 validation articles, INT16
  MinMax scored 19.8964, asymmetric INT16 OCTAV 19.8932, MXINT8 19.8955,
  symmetric INT8 OCTAV 20.0654 and asymmetric INT8 OCTAV 20.1106.
  The relative PPL change for INT16 OCTAV versus INT16 MinMax was
  −0.016% (95% interval from −0.056% to +0.020%). There is no clear
  reason to replace the simpler INT16 baseline.

- **Channel check on Laghu** — symmetric per-channel MinMax INT16 scored
  32.1679 PPL versus 17.7312 for per-tensor MinMax INT16. Independent
  full PTQ matched the per-channel replay exactly. The stratified MLP
  sample had 0.170% of values outside the per-channel range before rounding
  and none outside the per-tensor range.
- **PTQ data check on Laghu** — changing PTQ from 8 × 128 to 24 × 256
  training tokens while reusing the tuned W0 reduced per-channel INT16
  saturation from 0.170% to 0.030%. Per-channel PPL fell to 24.0965.
  Per-tensor INT16 still performed better at 17.4300. MXINT8 scored
  17.4239. This separate run changed calibration for the full PTQ model.
  It does not isolate the effect of any one layer.

- **Laghu** — 28 layers, 196 locked weight grids. The tuned replay run
  captured 224 events. Independent full PTQ for MXINT8 matched the replay
  grids, fixed-input scores and logits exactly.
- **Udgam** — 20 layers, 140 locked grids. One GPTQ run took 5 min 42 s.
  The first observer run took 36 s including capture, baseline and MXINT8
  evaluation. It stored 160 events in 320 MiB of activation tensors.
  The layer comparison took 4 min 52 s. Cache restore took 1.88 s with
  zero calibration forwards. MXINT8 replay took 1.10 s, OCTAV took 4.03 s
  and dataset MSE took 21.98 s. These times exclude model scoring.
  The independent MXINT8 full PTQ check took 38 s within the layer run
  and matched exactly. Total wall time for the three commands was about
  11 min 10 s, excluding download and the separate test runs.
- **Udgam test update** — the first three quantized runs reused the same 140
  grids and the same 12,264 target tokens. Including loading, calibration
  and scoring, each full PTQ run took 78 to 96 seconds.
- **Static INT8 follow-up** — the Udgam validation ranking prompted a
  separate full PTQ check of OCTAV on the same test subset. It took
  65 s and used the same W0. OCTAV increased PPL by 1.65% relative to
  INT16 (95% interval from +1.09% to +2.27%). This is an exploratory
  follow-up after the initial comparison.

## Scope and setup

- Apple M1, 16 GiB, CPU FP32, two compute threads per process. Some jobs
  ran concurrently. The times describe these local runs.
- TICO base `f35703f1` with the local [Gemma 4 text adapter](tico/quantization/recipes/adapters/gemma4_text.py)
  and text-only GPTQ changes. PyTorch 2.13.0 and Transformers 5.18.0.
- [Laghu-Base](https://huggingface.co/udgamlabs/Laghu-Base/tree/92792c77c9e4dd6f58ea6deaf321cd116b893eeb)
  and [Udgam-384M-Base](https://huggingface.co/udgamlabs/Udgam-384M-Base/tree/8dd0567d9af442f1a8ae04f55b91c9b5ab1f2e0d)
  are trained text models using the Gemma 4 architecture.
- W4 covers decoder linear weights. Embeddings and the output head use
  eight bits. The baseline uses INT16 activations. Unless specified, PTQ
  uses eight 128-token training samples without cached decode, seed 42.
- These are fake-quantized PyTorch results. They do not measure Circle
  execution, speed on a device or memory savings. E2B and E4B need their
  own calibration and validation.

See the [Mac replay guide](tico/quantization/examples/configs/laghu_replay.md)
for the four stages. Keep GPTQ and PTQ calibration settings separate when
reproducing this study.

## Reproduce the validation comparison

Run from the TICO root in a configured environment. The following script
writes two small sets of YAML files in a new directory. It selects the
tuned W4 recipe for both models. The observer step saves the calibration
cache. The layer step loads it and scores all six policies plus INT16.

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
python - <<'PY'
from pathlib import Path
import yaml

src = Path("tico/quantization/examples/configs")
out = Path("out/text-study")
out.mkdir(parents=True, exist_ok=False)
for name in ("laghu", "udgam"):
    for step in ("w0", "observer", "layer", "final"):
        text = (src / f"laghu_replay_{step}.yaml").read_text()
        cfg = yaml.safe_load(text.replace("./out/replay-laghu", str(out / name)))
        if name == "udgam":
            cfg["model"].update(
                name_or_path="udgamlabs/Udgam-384M-Base",
                revision="8dd0567d9af442f1a8ae04f55b91c9b5ab1f2e0d",
            )
        if step == "w0":
            cfg["calibration"]["datasets"][0]["n_samples"] = 24
            cfg["calibration"]["seq_len"] = 256
            cfg["pipeline"][0].update(percdamp=0.1, mse="mse")
        if step in ("observer", "layer"):
            replay = cfg["observer_replay"]
            replay["target"]["layers"] = list(range(20 if name == "udgam" else 28))
            keep = {"mx8"}
            if step == "layer":
                keep.update(["minmax8", "mse8", "dataset_mse8", "octav8"])
            candidates = [c for c in replay["candidates"] if c["name"] in keep]
            replay["candidates"] = candidates
        if step == "layer":
            candidates.append(dict(
                name="asym8",
                spec=dict(kind="affine", dtype="int8", observer="dataset_mse",
                          qscheme="per_tensor_asymm"),
            ))
            replay["verify_full_ptq"] = ["mx8"]
            cfg["layer_replay"].update(
                seed=101,
                development=dict(count=8, length=384),
                gradient_scoring=dict(max_bytes=268435456, probes=0, metric="seq_grad2"),
            )
        (out / f"{name}_{step}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
PY
```

Choose `model=laghu` or `model=udgam`. Run the first two commands once per
model. For a new activation study with compatible inputs, edit the layer
candidate list and run only the third command with a new output directory.
Keep the verification list in sync with the candidates.

```bash
model=udgam
run=out/text-study
python -m tico.quantization.examples.quantize --config "$run/${model}_w0.yaml"
python -m tico.quantization.examples.inspector --mode observer-replay \
  --config "$run/${model}_observer.yaml" --output-dir "$run/$model/capture"
python -m tico.quantization.examples.inspector --mode layer-replay \
  --config "$run/${model}_layer.yaml" --output-dir "$run/$model/validate"
```

Check `validate/study.json` for `status: complete`, zero calibration forwards
in the loaded cache group and `results.mx8.full_ptq.verification: exact`.
Compare `development.mean_nll` for each row. For a shorter run omit the
independent PTQ check with `--set 'observer_replay.verify_full_ptq=[]'`.

The final preset evaluates the full test split. For the subset reported
here, we used the [document parser and window scorer](tico/quantization/recipes/debug/layer_replay/windows.py)
on the test split. Deduplicate articles in input order, shuffle with
`random.Random(7701)` and take the first 24 articles with at least 512
tokens. Exclude any previously scored validation articles. Score each
article separately with a fresh state, raw tokenizer output, no chat
prefix, and no KV cache.
