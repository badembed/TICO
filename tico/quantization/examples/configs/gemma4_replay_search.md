# How to choose a Gemma 4 activation policy

Start with Gemma 4 E2B. Keep the GPTQ weights fixed, change one activation
policy and measure the effect on the whole model. Keep the baseline if the
gain disappears on a second set of documents.

This guide explains how to design the experiments and read the results.
The [run guide](gemma4_replay.md) has the commands and YAML files for E2B
and E4B. The numbers in the worked example below are fictional.

1. [Establish a baseline](#1-establish-a-baseline)
2. [Compare observers and formats](#2-compare-observers-then-formats)
3. [Test local and gradient scores](#3-test-whether-local-error-predicts-model-quality)
4. [Read the ranking and choose a policy](#4-read-the-ranking-and-choose-a-policy)
5. [Find sensitive layers and try mixed precision](#5-find-sensitive-layers-and-try-mixed-precision)
6. [Confirm the result](#6-confirm-the-result)

## Decide what to improve

An **activation policy** specifies how TICO represents an activation and,
for a static range, how it chooses the clipping bounds. A **scoring method**
estimates which policies are worth testing. Evaluate these two choices
separately. A better score can save evaluation time even when it selects
the same policy.

| Goal | Keep fixed | Decision |
| --- | --- | --- |
| Improve text quality | Weight grids, activation format and evaluation inputs | Choose the lowest repeatable development loss. |
| Reduce activation storage | Weight grids and a quality limit agreed in advance | Compare formats that meet the limit. Measure actual memory use on the target device. |
| Reduce search time | Candidate list, calibration inputs and validation documents | Choose the fastest screening method that reliably keeps a good candidate. |

For text, use mean negative log-likelihood (NLL) on the same tokens. Lower
is better. Perplexity (PPL) is the exponential of mean NLL. For image questions,
measure task accuracy separately. A lower text loss alone cannot establish a
gain on image tasks.

## What replay saves

```text
Original model
    |
    +-- GPTQ once --> W0 (weights and weight grids)
                       |
                       +-- Baseline PTQ --> frozen model and calibration inputs
                                              |
                                  Fit each candidate locally
                                              |
                                  Score MLPs on fixed inputs
                                              |
                                    Short model evaluation
                                              |
                                     Long model evaluation
                                              |
                              Full PTQ from W0 for the chosen policy
```

Loading W0 skips weight optimization. An ordinary post-training quantization
(PTQ) run still sends calibration samples through the model. The replay cache
also stores the inputs seen by the selected Linear layers during prefill and
decode. TICO can fit new observers on these tensors while keeping the imported
weight grids locked.

The cache answers **how to fit a candidate**. Separate validation inputs
answer **how well it works**. A full-model pass is still needed to measure
the effect on later layers and output tokens.

| Tool | What it measures | When to use it |
| --- | --- | --- |
| `observer-replay` | Full-model PPL or cached NLL for each replayed policy | Compare a small set and check replay against full PTQ. |
| `layer-replay` with `validate` | Local scores plus short and long model scores for every policy, including the baseline | Learn whether a cheap score predicts model quality. |
| `layer-replay` with `cascade` | Local scores, short scores for the shortlist and long scores for up to three finalists | Save time after validating the screening method. |
| `quantize` with the final preset | Full PTQ from W0, test PPL and a saved checkpoint | Confirm the selected policy on held-out data. |

For a fast first comparison, use observer replay. For a large search, start
with layer replay in `validate` mode and save the cache there. Running both
inspectors for every search would repeat full-model evaluation.

## 1. Establish a baseline

Use the [E2B presets](gemma4_replay.md#choose-a-model) to check the workflow.
They target `mlp.down_proj.act_in` in text layer 15. The E4B presets use
layer 24. Both are the first layers that share key and value state. The
presets use different weight policies, so compare each model with its own
baseline.

1. Record the model revision, TICO commit, calibration settings, seed and W0
   identity. Save the unmodified PTQ policy as the baseline.
2. Use training samples for calibration. The small presets use eight samples.
   Choose a larger, representative calibration set before generating W0 for
   a production study. Follow the [dataset rules](../../recipes/data/README.md).
3. Use short windows from WikiText-2 validation articles for selection and other
   articles for the longer development check. Reserve the test split for the final pair
   of runs. Compare the same prompt format, token limits and document IDs.
4. Run an [independent full PTQ check](gemma4_replay.md#verify-replay-against-full-ptq)
   for at least one static policy and one dynamic policy, for example
   `--set 'observer_replay.verify_full_ptq=[octav,mx8]'`. Check that each
   requested row reports `verification` as `exact`. Investigate any mismatch
   before trusting the ranking.

Exact agreement shows that replay reproduced the control for the checked
inputs. A comparison with the baseline tells you whether quality improved.

## 2. Compare observers, then formats

First keep the selected input at affine INT16. With a fixed number of levels,
a wide range preserves outliers but gives common values less precision.
A narrow range gives finer steps but clips more values.

| Candidate | How it chooses a range |
| --- | --- |
| `minmax` | Cover the observed minimum and maximum. |
| `mse` | Minimize squared error per batch and combine the selected ranges. |
| `dataset_mse` | Minimize total squared error across the calibration set. |
| `octav` | Estimate clipping bounds from a histogram of the full calibration set. |

Read `results.csv` after `results.json` reports `complete`. Compare PPL with
PPL and cached NLL with cached NLL. The two tasks use different token windows.
If MinMax produces the baseline grid, count that grid once.

Next compare affine INT8 with dynamic MXINT8. To separate the effect of bit
width from the choice of observer, first repeat the same affine observer at
both widths. For example, append these entries to
`observer_replay.candidates` in both replay presets for the chosen model.

```yaml
- name: minmax8
  spec: {kind: affine, dtype: int8, observer: minmax}
- name: octav8
  spec: {kind: affine, dtype: int8, observer: mse_octav}
```

Compare `octav` with `octav8` to study bit width. Compare `minmax8` with
`octav8` to study clipping at INT8. Compare both with the existing `mx8`
candidate to test dynamic block scaling. Changing only the candidate list
allows [cache reuse](gemma4_replay.md#decide-what-to-reuse).

An INT8 result for one projection describes that input only. The remaining
activation sites keep their original settings.

## 3. Test whether local error predicts model quality

Layer replay saves inputs to the feed-forward block (MLP) during a baseline
pass on short validation windows. It runs each candidate block on the same
input. The default reference disables only the selected input quantizer.
The other quantizers, weights and MLP operations stay active.

```text
local NMSE = sum((candidate output - reference output)^2)
             / (sum(reference output^2) + 1e-12)
```

Lower normalized mean squared error (NMSE) means the block output changed
less. A small change can still affect a token that matters to the loss.
Check the prediction with `validate` before using it to discard candidates.

### Compare gradient scores

A gradient measures how sensitive the loss is to a small change in the MLP
output. [Gradient scoring](gemma4_replay.md#try-gradient-scoring) uses the
original floating-point (FP) model before loading W0. Let `d` be the difference
between a candidate MLP output and the FP output on the same FP input. Let
`g` be the gradient of the sequence loss with respect to that FP output.

| Score | What it measures |
| --- | --- |
| `native_nmse` | Relative output error on the FP inputs. Use this as the control for gradient scores. |
| `signed` | Sum of `g * d`. Positive and negative effects can cancel. |
| `abs_grad` | Sum of `abs(g) * d^2`. Sensitive coordinates receive more weight. |
| `seq_grad2` | Sum of `g^2 * d^2`. Large sequence gradients receive more weight. |
| `vjp_1` to `vjp_4` | Estimate how output probabilities change using one to four random gradient probes. |

Start with `probes: 0`. Increase to four to compare all probe counts in one
validation run. Each probe adds one backward pass per short window. The
[score definitions](../../recipes/debug/README.md#native-gradient-scoring)
describe normalization and probe sampling.

Compare `seq_grad2` with `native_nmse` on identical FP inputs. Comparing it
only with the default local NMSE also changes the reference model. These
gradients rank existing policies. They do not train weights or change how
OCTAV fits its clipping bounds.

For a separate model-level comparison, enable `layer_replay.fp_max_bytes`.
This measures KL divergence from FP token probabilities to candidate
probabilities on the short windows. Lower KL means closer distributions.
Check whether that also predicts lower development NLL.

## 4. Read the ranking and choose a policy

Open `study.json` from a completed `validate` run. Check `duplicate_of` first.
The ranking counts each distinct grid once. Read the local `shortlist`, then
the `finalists` ordered by short NLL. Compare them with the lowest
`results.<name>.development.mean_nll` across **all** policies and the baseline.

### Worked example

These invented values illustrate a failed shortlist. Assume MinMax matches
the baseline. The remaining five grids are distinct. Lower is better in
all three columns.

| Policy | Local NMSE | Short NLL | Development NLL |
| --- | ---: | ---: | ---: |
| Baseline | 0.0005 | 2.510 | 2.500 |
| MSE | **0.0001** | 2.509 | 2.503 |
| Dataset MSE | 0.0002 | 2.506 | 2.501 |
| MXINT8 | 0.0003 | 2.508 | 2.502 |
| OCTAV | 0.0004 | **2.504** | **2.495** |

With a shortlist of three, local NMSE keeps MSE, Dataset MSE and MXINT8.
Short NLL puts Dataset MSE first among those three. All three have higher
development loss than the baseline. OCTAV would have won, but the first
step removed it.

The best shortlisted loss is 2.501. The best available loss is 2.495.
The gap is 0.006 NLL, or about **0.60% higher PPL**. The report shows
`hit_at_3` as false and `recall_at_3` as 0.33 because only Dataset MSE
appears in both top-three lists. In this example, try a
shortlist of four or a different local score. Repeat on new documents before
adopting OCTAV. If only three distinct grids exist, a top-three check cannot
tell you whether screening works.

### Choose a screening method

The `ranks` section compares each method with the development ranking.
For example, compare `stratified`, `seq_grad2`, their `_cascade` entries and
`short`. A cascade first filters on a local score and then sorts the survivors
by short NLL. The default shortlist of three leaves no room for short NLL to
change **which** three reach the long windows. Increase it to study that step.

| Report field | How to use it |
| --- | --- |
| `hit_at_3` | Did the top three contain a policy tied for the best development loss? |
| `recall_at_3` | What fraction of the best three development grids did the method retain? |
| `regret_at_1`, `regret_at_3` | How much extra NLL did the best of the first one or three policies incur? Lower is better. |
| `relative_ppl_at_3` | Multiply by 100 to report the PPL penalty in percent. TICO computes `exp(regret_at_3) - 1`. |
| `spearman`, `kendall_tau_b` | How well do the full rankings agree? Values near 1 mean strong agreement. A null value means the correlation is undefined. |

Prioritize low regret across repeated runs. Use correlation to understand
the ranking, then time the actual [cascade](gemma4_replay.md#measure-the-cost-of-screening).
Include capture, backward passes, replay and scoring. Report independent full
PTQ checks separately. A slower scoring method is useful only if it improves
the decision or saves more model evaluations than it costs.

### Repeat on different documents

After the small trial, increase the number and length of validation windows
within the memory budget. The following example reuses the E2B calibration
cache from the [run guide](gemma4_replay.md). Run it from the repository root
with fresh report directories.

```bash
config=tico/quantization/examples/configs/gemma4_e2b_replay_layer.yaml
for fold in 0 1; do
  python -m tico.quantization.examples.inspector --mode layer-replay \
    --config "$config" --output-dir "out/replay-e2b/validate-fold-$fold" \
    --set 'layer_replay.folds=2' --set "layer_replay.fold=$fold" \
    --set "layer_replay.seed=$((17 + fold))" \
    --set 'layer_replay.selection={count: 16, length: 512}' \
    --set 'layer_replay.development={count: 8, length: 2048}' || break
done
```

Use the same fold and seed when comparing two scoring methods. Check the
document hashes in `windows` and compare the per-document losses in
`development.documents`. If one article accounts for most of the gain or the
winner changes between folds, collect more evidence before changing the default.

## 5. Find sensitive layers and try mixed precision

Start with one candidate and one layer per run. Keep the other layers at
baseline. For each layer, record the change in development NLL relative to
the same baseline on the same documents. A positive change means quality
fell. A large, repeatable increase identifies a sensitive layer for that policy.

1. Change `observer_replay.target.layers` in both replay presets. Give each
   target set its own cache path. Keep the same W0 when compatible.
2. Repeat across early and late layers, different attention types and layers
   that own or share KV state. Compare local error with the measured loss.
3. For a single policy across many layers, list every intended target.
   `representatives` controls local sampling. The full model applies the
   candidate to every listed layer. A multi-layer score alone cannot tell
   you which single layer caused a change.
4. Keep the safer format at sensitive inputs. Try cheaper formats where the
   loss remains acceptable. Run full PTQ on the combined policy. An upstream
   change can alter the inputs seen by every later layer.

For example, if separate trials support these choices, append the following
entries to the PTQ stage's existing `override_policies` in a copy of the E2B
final preset. Preserve its PLE weight overrides. The layer numbers below
illustrate syntax only.

```yaml
- name: keep_int16
  target: {component: text, layers: [15], modules: [mlp.down_proj], observers: [act_in]}
  spec: {kind: affine, dtype: int16, observer: mse_octav}
- name: try_mx8
  target: {component: text, layers: [16, 17], modules: [mlp.down_proj], observers: [act_in]}
  spec: {kind: mx, elem_format: int8, axis: -1, round: nearest}
```

For development runs, change `evaluation.ppl.split` to `validation` in both
the baseline and mixed recipes. Use matching evaluation settings and separate
output directories. The final preset defaults to `test`. Keep that split
reserved until the policy is fixed. See [PTQ override policies](ptq_override_policies.md)
for selector and precedence rules.

## 6. Confirm the result

Run [full PTQ](gemma4_replay.md#4-run-full-ptq-for-the-selected-policy) for
the baseline and the selected policy. Use the same W0 and evaluation protocol
for both. Compute the change against the baseline on the same split.

```text
PPL change (%) = 100 * (candidate PPL / baseline PPL - 1)
```

This answers a different question from screening regret. A negative PPL
change means the candidate beat the baseline. A zero regret means the
screening method kept the best available policy, which may be the baseline.

For a memory study, an example budget is at most **0.5% higher PPL** than
the baseline. Set the budget before comparing policies. Among policies that
meet it on validation data, check device support and measure actual memory
and latency. If the selected policy misses the budget on test data, report
that outcome. Keep test data out of the next search.

Repeat the study on E4B with its own W0 and cache. For multimodal use, compare
the saved models on the same [MMMU-Pro evaluation](../../recipes/evaluation/mmmu_pro.md).
Report eager quality, Circle output agreement and target device measurements
separately. A fake-quantized run cannot establish integer accuracy or NPU speed.

### Record each decision

| Record | Include |
| --- | --- |
| Run identity | Model revision, TICO commit, W0 ID, effective YAML, dataset sources, fold and seed |
| Comparison | Target layers, format, observer, baseline, unique grids and verified controls |
| Selection | Scoring method, shortlist size, finalists, development loss per fold and regret |
| Cost | Capture time, search time, full PTQ time, cache size and peak memory |
| Final result | Baseline and candidate test PPL, relative change, task accuracy and device results when available |

## What could be automated next

Today the inspector compares candidate policies on explicit text
`mlp.down_proj.act_in` targets. TICO can apply a manually assembled mixed
policy through PTQ overrides. A future search tool could collect layer
sensitivity results, propose combinations under memory and quality limits,
run full PTQ on finalists and write a selected recipe with its evidence.

Automatic mixed-policy search, device cost optimization and general replay
for attention or the KV cache remain future work. The best policy found in
one study is only the best among the candidates, inputs and constraints tested.
