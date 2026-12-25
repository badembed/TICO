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
Among uniform static INT8 policies on Laghu, asymmetric MSE had the
lowest validation loss.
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

The [per-layer follow-up](#per-layer-follow-up) reduced test PPL by
**0.76% on Laghu** and **0.26% on Udgam** compared with the best uniform
static INT8 settings from validation. The Udgam interval includes zero.
Allowing MXINT8 at one quarter of the sites gave larger reductions of
**2.67% and 1.13%**, respectively, against the same static controls.
The [paired comparisons](#per-layer-test-results) separate the two effects.
The budget counts layers. It does not measure the cost of dynamic scaling.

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

## Per-layer follow-up

The earlier search used one observer for every layer. This study lets
each layer choose its own observer for `mlp.down_proj.act_in`. We keep
the same tuned W4 checkpoints, calibration inputs and other PTQ settings.

We compare three deployment options on both models.

- Static INT8 at every site, with the best uniform static policy as control.
- A limited number of dynamic MXINT8 sites, with static INT8 elsewhere.
- Unrestricted eight-bit selection, with uniform MXINT8 as control.

The search includes 18 static INT8 policies and MXINT8 at each of the
28 Laghu and 20 Udgam sites. Local scores propose combinations. We use
whole-model validation loss to compare combinations before scoring the
selected recipes on the same 24 test articles as the earlier study.
We score all 912 individual layer and policy pairs. The full model
search evaluates a subset of possible assignments.

### Protocol and controls

Both caches restored with zero calibration forwards. The frozen W4
checkpoints contain 196 locked grids for Laghu and 140 for Udgam.
We calibrate the 19 options from cached training inputs and check
their grid fingerprints against the earlier uniform-policy runs.

| Uniform policy | Laghu test PPL | Udgam test PPL |
| --- | ---: | ---: |
| Best static INT8 from validation | 18.2968 | 17.6995 |
| Dynamic MXINT8 | 17.5718 | 17.4180 |
| Original INT16 activation setting on tuned W4 | 17.5584 | 17.4118 |

The static control uses asymmetric MSE on Laghu and symmetric OCTAV on
Udgam. We ran full PTQ for the missing Laghu control and verified the
eight development losses against replay. The other controls use the full
PTQ results from the earlier study.

We use eight additional validation articles of 256 tokens each for
local scores. We use the original eight development articles to rank
assignments and 12 more validation articles to compare the two best
distinct grids in each group. Test results do not enter selection.
The MXINT8 budget is seven layers on Laghu and five on Udgam. The
placement control uses zero-based layers 2, 6, 10 and so on, with
the same static policy on the other sites.

### How we choose a policy per layer

For each layer we change only the input quantizer of the down projection
and replay its MLP on fixed inputs. We compare several local selection
rules to account for different sources of error.

- **NMSE** compares the MLP output with the tuned W4 model on W4 inputs.
  The reference either uses INT16 or disables fake quantization at that site.
- **Absolute gradient** weights squared output errors by the absolute
  gradient of the language loss.
- **VJP** projects the error of each layer onto four sampled loss
  gradients and averages the squared projections. The diagonal variant
  squares individual terms before summing, so opposite signs cannot cancel.

The gradient rules use native FP inputs and gradients. We compare the
candidate with either native FP output or W4 output with INT16 activations
on the same input. Using W4 as the reference isolates the activation
change from the weight error. We also try retaining the uniform policy
where a local gain is below 15%. We score each distinct proposed grid on the full model.
For limited MXINT8 we start from the selected static assignment and rank
sites by how much their local error drops with MXINT8.

In an early Laghu check with the ten per-tensor static policies, NMSE
ranked layers 12, 7 and 2 first for MXINT8. The diagonal gradient score
ranked 23, 24 and 1 first. This is a local prediction. The final placement
uses validation PPL measured with all selected layers active together.

### Laghu validation

Changing the static observer at every site where local NMSE improved
gave 18.4479 PPL, slightly above the uniform 18.4313. With a 15% local
improvement threshold the search changed only seven layers. Development
PPL fell to **18.2582**. The second validation set confirmed the direction
with **20.7346** versus 20.9679. The other static finalist, selected by
absolute gradients against native FP outputs, scored 20.7947.

| Laghu layers | Selected static INT8 observer |
| --- | --- |
| 2 | Symmetric MSE |
| 19, 20, 22, 24 | Asymmetric OCTAV |
| 21 | Symmetric OCTAV |
| 27 | Symmetric MatMul MSE |
| Remaining 21 layers | Asymmetric MSE |

All selected static grids are per tensor. With seven MXINT8 sites the
VJP rule scored 17.9935 on the development set, the diagonal rule
18.0107, absolute gradients 18.0164 and NMSE 18.1623. We use the
separate 12-article check to choose between the two leading placements.

The second validation set picked the diagonal rule. It placed MXINT8
at **1, 21, 22, 23, 24, 25 and 26**. It scored 20.3407 versus 20.3713
for VJP and 20.6077 for the evenly spaced control. The mixed proposal
without a budget used MXINT8 at 24 sites. Its development PPL was
17.7891 compared with 17.7424 for all 28 sites using MXINT8.

### Udgam validation

The selected static assignment used absolute gradient weights
and the W4 reference. It scored **18.2465** on development versus 18.2610
for uniform symmetric OCTAV. The direction reversed on the next 12 articles.
The mixed policy scored **20.1232** and uniform OCTAV scored 20.0654.
The per-tensor-only finalist scored 20.1920. We kept the mixed finalist
for the test comparison even though the uniform control won this check.

| Udgam layers | Selected static INT8 observer |
| --- | --- |
| 0 | Symmetric per-channel MinMax |
| 1 | Asymmetric MSE |
| 2, 5, 6, 9 | Symmetric dataset MSE |
| 3, 4, 7, 10, 11, 12, 14 | Symmetric OCTAV |
| 8, 13, 15, 16, 17, 18 | Asymmetric OCTAV |
| 19 | Symmetric MatMul MSE |

All grids except layer 0 are per tensor. The diagonal and VJP rules
both placed MXINT8 on **layers 15 through 19**. This scored 18.1994 on
development and 19.9862 on confirmation. NMSE scored 18.2260 and 20.0096.
The evenly spaced control scored 18.2665 and 20.0539.

### Placement control

We added a control after seeing the Laghu results and the Udgam static
validation scores. We kept the selected MXINT8 sites and used the original
uniform static observer everywhere else. This measures how much the
per-layer static choices contribute when MXINT8 is already available
on one quarter of the sites. This comparison is exploratory.

### Per-layer test results

All runs below use full PTQ and the same 12,264 test predictions.
Lower PPL is better. The mixed row is the best validation finalist
that uses both static and dynamic sites without a budget.

| Assignment | Laghu PPL | Udgam PPL |
| --- | ---: | ---: |
| Uniform static INT8 | 18.2968 | 17.6995 |
| Per-layer static INT8 | 18.1582 | 17.6536 |
| 25% MXINT8, selected | 17.8079 | 17.4991 |
| 25% MXINT8, selected with uniform static elsewhere | 17.8955 | 17.5148 |
| 25% MXINT8, evenly spaced | 17.9963 | 17.6042 |
| Mixed, no MXINT8 limit | 17.6245 | 17.4230 |
| All MXINT8 | 17.5718 | 17.4180 |
| All INT16 at target sites | 17.5584 | 17.4118 |

Each change below compares the first assignment with the second.
A negative change favors the first. A win means lower article NLL.
We resampled 24 article pairs 10,000 times with seed 711. The intervals
do not cover variation in model checkpoints, calibration or selection.

| Comparison | Model | PPL change | 95% interval | Wins |
| --- | --- | ---: | ---: | ---: |
| Per-layer vs uniform static | Laghu | -0.758% | -1.145% to -0.355% | 16/24 |
| Per-layer vs uniform static | Udgam | -0.259% | -0.635% to +0.092% | 14/24 |
| Selected 25% vs uniform static | Laghu | -2.672% | -3.120% to -2.186% | 23/24 |
| Selected 25% vs uniform static | Udgam | -1.132% | -1.575% to -0.693% | 20/24 |
| Selected 25% vs per-layer static | Laghu | -1.929% | -2.278% to -1.601% | 24/24 |
| Selected 25% vs per-layer static | Udgam | -0.875% | -1.171% to -0.576% | 20/24 |
| Selected vs evenly spaced 25% | Laghu | -1.047% | -1.420% to -0.678% | 21/24 |
| Selected vs evenly spaced 25% | Udgam | -0.597% | -0.888% to -0.305% | 18/24 |
| Per-layer vs uniform static at fixed MXINT8 sites | Laghu | -0.489% | -0.730% to -0.269% | 19/24 |
| Per-layer vs uniform static at fixed MXINT8 sites | Udgam | -0.090% | -0.234% to +0.047% | 16/24 |
| MXINT8 placement alone vs uniform static | Laghu | -2.193% | -2.621% to -1.744% | 23/24 |
| MXINT8 placement alone vs uniform static | Udgam | -1.043% | -1.451% to -0.651% | 20/24 |
| Selected 25% vs all MXINT8 | Laghu | +1.344% | +0.945% to +1.723% | 2/24 |
| Selected 25% vs all MXINT8 | Udgam | +0.466% | +0.157% to +0.824% | 9/24 |
| Unrestricted mix vs all MXINT8 | Laghu | +0.300% | +0.155% to +0.449% | 4/24 |
| Unrestricted mix vs all MXINT8 | Udgam | +0.029% | +0.012% to +0.046% | 5/24 |

### What to use

- For static INT8 on Laghu, keep asymmetric MSE by default and use
  the seven changes listed above. On Udgam, uniform symmetric OCTAV
  remains a reasonable default. The static gain varied across samples
  and the test interval includes zero.
- When only one quarter of the sites can use MXINT8, use the selected
  locations. The diagonal score picked the better placement on both
  models. Most of the measured gain came from changing these sites.
  On Udgam, using symmetric OCTAV at the other 15 sites gave nearly
  the same test PPL as tuning those sites separately.
- For the lowest observed eight-bit PPL, use MXINT8 at all target sites.
  The unrestricted mixed assignment used 24 dynamic sites on Laghu and
  19 on Udgam. Neither beat uniform MXINT8. INT16 still has the lowest
  measured PPL among the test settings on both models.

The local study scripts use TICO commit `cb14d4b1` and its existing replay
helpers. Including controls, the search checked 19 distinct full-model
grids on Laghu and 23 on Udgam. Five assignments per model went through
independent full PTQ. In all ten checks, the locked weight fingerprint,
activation grids, development logit hashes and per-article losses matched
replay exactly. This verifies these PyTorch runs only. We have no target
device speed or memory measurements.

The local per-layer archive contains `per-layer/README.md` with the run
commands, `layers.csv` with the assignments, `metrics.csv` with the local
scores and `comparison.html` with the results. Each model directory has
the tested YAML recipes. They require the corresponding W4 checkpoint.
The final YAML presets score the full test split. The Python scripts
reproduce the 24-article subset used here.
