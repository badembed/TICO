# Fixed W4 Weight Replay on Laghu and Udgam

## Question

Can a different GPTQ policy for each decoder Linear improve language quality at
the same weight precision and grid layout? All search candidates use 4-bit
weights, one asymmetric grid per output channel and no grouping. Embeddings,
other non-target weights and activation settings stay unchanged.

## Protocol

- Use the pinned Laghu-Base and Udgam checkpoints in the
  [Weight Replay presets](tico/quantization/examples/configs/weight_replay.md).
  Run locally on Mac CPU in float32 with seed 42.
- Fit GPTQ on 24 WikiText-2 training batches of 256 tokens. Reserve the last
  eight of 32 training batches for local scoring. Do not use test text for search.
- Start from damping 0.1, MSE grid fitting and activation ordering. Also try
  damping 0.03 or 0.2, disabling ordering, disabling MSE, and damping 0.2
  without ordering. Each candidate starts from the same original weight and
  fit statistics. Accept a change only if it reduces local output error by
  more than 1% relative to the default.
- Score the squared output error divided by the squared reference output norm.
  The next decoder block sees the selected weights. A local gain does not
  guarantee lower end-to-end perplexity.
- Compare with uniform GPTQ at damping 0.1 with ordering enabled, using both
  mse and mse_for_gptq. Keep the same A16 PTQ recipe for all comparisons.

## Run log

The first run stopped before laptop shutdown. It produced no W0. Both
searches and both uniform `mse_for_gptq` controls restarted from the pinned
original models. All four runs use the local model and data cache.

The [previous experiment](GEMMA4_REPLAY_RESULTS.md) provides the reference
and the uniform `mse` control. Its 24 WikiText-2 test articles use the same
token IDs on both models. Each contributes 511 next-token predictions from
the first 512 tokens, for 12,264 targets. Lower perplexity (PPL) is better.

| Model | FP32 | Uniform mse | Weight Replay | Uniform mse_for_gptq |
| --- | ---: | ---: | ---: | ---: |
| Laghu-Base | 14.63147 | 17.55836 | 17.54708 | 17.62653 |
| Udgam-384M-Base | 17.06322 | 17.41181 | Pending | Pending |

The download-free two-block integration test rebuilt the selected weights,
scales and zero points exactly for both presets. It also preserved an explicit
W8 override. This verifies the pipeline on a fixture only.

## Paired comparison

On Laghu, replay changed PPL by −0.064% versus uniform `mse`. It lowered
loss on 10 of 24 articles. A paired 95% bootstrap interval from 10,000
resamples of whole articles (seed 711) spans −1.032% to +0.886%.
This run does not establish a quality gain. The interval covers article
variation only. It does not cover other calibration seeds.

## Follow-up on the training budget

We added this comparison after seeing the first Laghu result. On Laghu,
uniform `mse` using all 32 training batches scored **17.30514**. This beat
uniform fitting on 24 batches by 1.44% (95% interval from 0.65% to 2.21%
lower PPL). The 24+8 replay result was 1.40% worse than fitting uniform
GPTQ on all 32 batches. To separate the policy choice from the cost of a
holdout, we also refit the same selected policies on all 32 batches. Only
`holdout_batches` changes to zero. This uses no test inputs for fitting.
These follow-ups are exploratory.

## Local search

Laghu completed 1,176 local solves in 13 min 59 s including model setup.
It changed 113 of 196 policies across all 28 blocks. The arithmetic mean
of the relative output error reductions was 2.89%. The median was 1.47%.
All 196 W4 grids stayed locked and matched the checkpoint after PTQ.
The largest local change was in block 1 (zero-based), where turning off
MSE fitting reduced the down projection error by 72.27%.

Udgam completed 840 solves in 34 min 17 s including model setup.
It changed 41 of 140 policies across all 20 blocks. The mean local error
reduction was 1.59%. The median was zero. The largest reduction was 28.85%
in the down projection of block 1.

| Choice | Laghu | Udgam |
| --- | ---: | ---: |
| Keep damping 0.1, MSE, ordering on | 83 | 99 |
| Damping 0.03 | 86 | 18 |
| Damping 0.2 | 18 | 22 |
| Disable ordering | 0 | 0 |
| Disable MSE | 9 | 1 |
| Damping 0.2 and disable ordering | 0 | 0 |

Damping 0.03 won on 27 of 28 Laghu attention output projections and
15 of 20 on Udgam. Damping 0.2 won on 18 MLP down projections on each.
The query and key projections behaved differently. Laghu changed 34
of 56. Udgam kept the default on all 40. No selected policy disabled
activation ordering.

## Rebuild check

Using `selected.json` on the original Laghu model reproduced all 395 state
tensors and 196 quantization grids bit for bit. Rebuilding W0 took 3 min 50 s.
The two W0 identifiers differ because they include the GPTQ configuration.
The search configuration lists candidates. The rebuild lists the winners.

## Reproduction

Use commit `bcfbe058` and the linked guide with fresh output directories.
Restart the four runs from their original models. For the uniform control,
remove `weight_replay`, set `mse: mse_for_gptq`, use 24 calibration batches
and save a separate W0. Run A16 PTQ on each W0 with the same eight 128-token
training batches. Compare on the original 24 test documents with paired
document resampling. The full-corpus PPL command in the guide uses a
different evaluation protocol.
