# Rounding differences in TICO quantization

## Summary

TICO currently uses two rounding rules for affine quantization:

- PyTorch `fake_quantize_per_tensor_affine`, `fake_quantize_per_channel_affine`,
  `torch.round`, and NumPy `np.round` round exact half steps to the nearest even
  integer in the cases discussed here.
- Circle `QUANTIZE`, as implemented by TICO's Circle reference runtime, rounds
  exact half steps away from zero. Circle `ROUND` is a different operator and
  rounds half steps to even. See the [Circle runtime guide](tico/circle/README.md)
  and [reference quantization code](tico/circle/runtime/quantization.py).

The rules can produce different integer codes with the same input, scale, and
zero point. This can affect PyTorch estimates of quantization error, algorithms
that choose weights or quantization parameters, and integer artifacts created
before Circle export. It does not mean that every model will show a measurable
accuracy or perplexity difference. Exact or sufficiently close half steps must
occur, and later computation must be sensitive to the changed values.

The Circle reference runtime is a semantic check. Its `FAKE_QUANTIZE` mode is
not a bit-exact model of every integer backend. A target device needs a separate
check; see [runtime modes](tico/circle/README.md#quantized-models).

## Minimal example

Use a UINT8 grid with `scale = 0.5` and `zero_point = 128`. The real value of
integer code `q` is `(q - 128) * 0.5`.

| Input `x` | `x / scale` | PyTorch code | PyTorch fake-quantized value | Circle `QUANTIZE` code | Circle dequantized value |
|---:|---:|---:|---:|---:|---:|
| `-0.25` | `-0.5` | `128` | `0.0` | `127` | `-0.5` |
| `0.25` | `0.5` | `128` | `0.0` | `129` | `0.5` |

The formulas are:

```text
PyTorch: q = clamp(round_half_to_even(x / scale) + zero_point, qmin, qmax)
Circle:  q = clamp(round_half_away(x / scale) + zero_point, qmin, qmax)
```

Round **before** adding the zero point. For example,
`round_half_away(-0.5 + 128)` gives `128`, while
`round_half_away(-0.5) + 128` gives the required code `127`.

The public PyTorch fake-quantization functions have no rounding-mode argument.
Their documented formulas use `std::nearby_int`; see
[per-tensor](https://docs.pytorch.org/docs/stable/generated/torch.fake_quantize_per_tensor_affine.html)
and
[per-channel](https://docs.pytorch.org/docs/stable/generated/torch.fake_quantize_per_channel_affine.html).

## What the current TICO prototype covers

The current working tree contains a UINT8 per-tensor prototype:

- [Circle-style eager fake quantization](tico/quantization/wrapq/observers/circle_fake_quant.py)
  rounds before adding the zero point, clamps to `[0, 255]`, and has a
  straight-through backward rule.
- [AffineObserverBase](tico/quantization/wrapq/observers/affine_base.py) uses it
  for per-tensor UINT8. Other affine types and per-channel observers still call
  PyTorch's native kernels.
- [The tensor-qparam export pass](tico/passes/decompose_fake_quantize_tensor_qparams.py)
  lowers the custom operator to the existing logical quantize/dequantize pair.
  Executing that intermediate pair with PyTorch can still use PyTorch's halfway
  rule. The tested parity is between eager observer execution and Circle
  reference execution after export.
- [Output analysis](tico/quantization/analysis/output_quantization.py) uses the
  Circle rule for both UINT8 fake quantization and its integer-code histogram.
  [Gemma4 PLE host replay](tico/quantization/wrapq/wrappers/gemma4/ple_embedding_host.py)
  uses it for a saved per-tensor UINT8 observer grid.

The [focused regression test](test/quantization/wrapq/observers/test_affine_fake_quant_circle_rounding.py)
checks `-0.25` and `0.25` against the Circle reference runtime. These changes
are local working-tree changes, not a complete fix for all quantization paths.

## Remaining direct PyTorch fake-quantization calls

| Location | Remaining scope |
|---|---|
| [AffineObserverBase](tico/quantization/wrapq/observers/affine_base.py) | Per-tensor types other than UINT8; all per-channel affine grids. |
| [Output analysis](tico/quantization/analysis/output_quantization.py) | INT16 per-tensor policy. |
| [Gemma4 PLE host replay](tico/quantization/wrapq/wrappers/gemma4/ple_embedding_host.py) | Other per-tensor grids and per-channel grids. The module also has a second per-channel call for selected embedding rows. |
| [Gemma4 PLE projection](tico/quantization/wrapq/wrappers/gemma4/utils.py) | Per-channel weights in a sliced projection. |

Replacing these calls requires matching their dtype, signed range, scale shape,
channel axis, enabled/bypass policy, gradient behavior, and export lowering.
The current UINT8 operation cannot simply be called for all of them.

## Manual rounding audit

The following code does not call PyTorch's fake-quantization function, but it
rounds real data into quantized codes or simulates that operation.

| Location | Finding | Action needed for Circle parity |
|---|---|---|
| [Evaluation input helper](tico/quantization/evaluation/utils.py) | Uses `np.round` to prepare quantized inputs for the TRIV24 executor. With the example grid, it produces `[128, 128]` instead of `[127, 129]`. | Align input encoding with the intended backend rule and test exact half steps. |
| [Quantized Clamp bound](tico/quantization/passes/legalize_quantized_clamp.py) | `_quantize_real_bound` uses `torch.round`. With the example grid, it also produces `[128, 128]`. This changes the saved integer bound. | Test lower and upper bounds on half steps, then align the encoding rule with the Circle operation. |
| [Gemma4 assistant weight payload](tico/quantization/recipes/export/gemma4_assistant.py) | Uses `torch.round` on real LM-head weights to save integer codes. A half-step code can disagree with the observer's Circle-style UINT8 result. | Compare the saved codes with the frozen observer and the exported model. |
| [MSE observer search](tico/quantization/wrapq/observers/mse.py) | Candidate grids are scored after `torch.round` quantization. Half steps can change candidate errors and the selected grid. | Use the intended target rounding rule in candidate scoring; test a case where the winner changes. |
| [GPTQ](tico/quantization/algorithm/gptq/quant.py) and [FPI-GPTQ](tico/quantization/algorithm/fpi_gptq/util.py) | Their `quantize` helpers use `torch.round`. With the example grid they return `[0, 0]`, while Circle-style fake quantization returns `[-0.5, 0.5]`. This can affect reconstruction and chosen weights. It does not by itself prove a mismatch in an already exported artifact. | Check optimization results and exported weight codes on half-step inputs before changing the algorithms. |
| [Bias quantization pass](tico/quantization/passes/quantize_bias.py) | Uses `torch.round` to create INT32 or INT64 bias constants. This is a separate conversion from a Circle `QUANTIZE` operator. TFLite's bias quantizer uses `TfLiteRound`, so ties deserve a targeted comparison. | Verify the required Circle/target bias rule and numerical precision, then add a bias-constant regression test. |
| [Gemma4 PLE weight payload](tico/quantization/wrapq/wrappers/gemma4/ple_embedding_host.py) | Uses `torch.round` to recover codes from **already fake-quantized** weights. Their normalized values should be integers, so the halfway mismatch is not established here. | Check round-trip stability and exact payload codes; do not change solely because `torch.round` appears. |

The [TFLite bias quantizer source](https://github.com/tensorflow/tensorflow/blob/master/tensorflow/lite/tools/optimize/quantization_utils.cc)
uses `TfLiteRound` for bias values. This is evidence about TFLite converter
behavior, not proof of bit-exact behavior on a particular device.

### AdaRound

[AdaRound initialization](tico/quantization/algorithm/adaround/rounding.py),
[joint AdaRound](tico/quantization/algorithm/adaround/joint.py), and
[global refinement](tico/quantization/algorithm/adaround/global_refinement.py)
use `torch.round` to define a nearest-code starting point, override, or
comparison statistic. Some of these expressions round `x / scale + zero_point`;
even replacing `torch.round` with a half-away function at the same position
would give the wrong Circle code when the zero point is nonzero.

AdaRound's trained floor/ceil decisions are explicit learned codes. Its hard
fake-quantized weights come from those codes, not from a plain nearest-rounding
call. The nearest-code baseline should be audited separately from the learned
decision rule. See the [AdaRound design guide](tico/quantization/algorithm/adaround/README.md).

### Block reconstruction

[The learnable reconstruction observer](tico/quantization/algorithm/block_reconstruction/observer.py)
uses `torch.round` inside its straight-through fake quantization. It can
therefore optimize against different half-step values than Circle uses after
the learned grid is finalized. Its zero point can be a learnable real value
during training, so the current UINT8 operator is not a direct replacement.
See the [block reconstruction guide](tico/quantization/algorithm/block_reconstruction/README.md).

## Calls that should not be replaced automatically

- Rounding a proposed **zero point** chooses a grid parameter; it is a
  different decision from rounding each tensor value on that grid.
- Circle `ROUND` has its own half-to-even rule. Its implementation should not
  be changed to match `QUANTIZE`.
- MX quantization and explicit AdaRound floor/ceil decisions have separate
  semantics.
- Matching the Circle reference runtime does not establish hardware parity
  for integer arithmetic in operators such as `ADD` or `FULLY_CONNECTED`.

## Suggested validation before a general fix

1. Define one shared affine encoding rule for each supported dtype and
   granularity. Round `x / scale` before adding the integer zero point.
2. Cover exact positive and negative half steps, adjacent floating-point
   values, saturation, nonzero zero points, per-channel axes, and gradients.
3. Check eager execution, the exported Circle tensor codes and qparams, and
   Circle reference results. Test target-device behavior separately.
4. Update algorithm scoring and artifact-packing paths only where they must
   model the same grid. Keep learned code decisions and grid-parameter
   selection explicit.
