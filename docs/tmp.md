To check how much the rounding method in fake quantization affects model accuracy, I decided to use `MXObserver` (MXINT8) instead of `AffineObserver` for the main activation tensors. Actually, `MXObserver` already supports different rounding methods. It has its own rounding implementation and does not use the default PyTorch affine fake quantization functions:
```python
return quantize_mx(
            x,
            elem_format=self.elem_format,
            axis=self.axis,
            shared_exp_method=self.shared_exp_method,
            round=rounding, # define round approach
        )
```

By default, `MXObserver` uses `nearest` rounding (half away from zero - as in **circle runtime**).
To reproduce our rounding mismatch problem, I modified `MXObserver` to allow switching the rounding method during calibration and inference. In particular, we can force it to use `half_to_even` rounding, similar to the default PyTorch affine fake quantization.

**Why did I choose MXObserver instead of AffineObserver ?**
`AffineObserver` is used for standard affine quantization, including UINT8 and INT16.
During my experiments with SmolLM2-135M-Instruct (that was used in [PR #782](https://github.com/Samsung/TICO/pull/782) too), UINT8 activation quantization showed very poor perplexity (PPL) results. With such a large drop in model accuracy, it is difficult to measure the impact of the rounding mismatch separately.
[PR #782](https://github.com/Samsung/TICO/pull/782) uses MXINT8 (block-wise quantization) and shows much better PPL results.

The idea is to reproduce our rounding mismatch problem using MXINT8 and measure its impact on model accuracy.
This experiment can help us understand how significant the same problem could be for `AffineObserver`, where we originally found the rounding mismatch.

## Implementation

I added the following logic to the `fake_quant()` method of [MXObserver](tico/quantization/wrapq/observers/mx.py).
```python
def fake_quant(self, x: torch.Tensor) -> torch.Tensor:
    if self.rounding_counts is not None:
        self._count_rounding(x)

    rounding = self.round
    if self.rounding_override == "half_to_even":
        rounding = "even"
    elif self.rounding_override == "half_away_from_zero":
        rounding = "nearest"
```

- `self._count_rounding()` counts how often scaled activation values fall exactly halfway between two integers and how often the two rounding methods produce different quantized values.
- `rounding_override` allows us to change the rounding method used during fake quantization.

We compare two rounding methods.
+ `half_to_even` - round half values to the nearest even integer (PyTorch affine rounding)
+ `half_away_from_zero` - round half values away from zero (Circle Runtime affine rounding)

**Experiment flow**
During joint GPTQ + PTQ calibration, we use `half_to_even` rounding for activation fake quantization.
After the model is fully quantized, we calculate PPL on the WikiText-2 test dataset twice.
1. **First run** — We use `half_to_even` rounding, the same method used during calibration.
2. **Second run** — We use `half_away_from_zero` rounding to simulate the rounding mismatch between calibration and inference.

```text
       GPTQ + PTQ Calibration
           half_to_even
                 |
                 v
          Quantized model
                 |
        +--------+--------+
        |                 |
        v                 v
    Inference 1       Inference 2
   half_to_even    half_away_from_zero
        |                 |
        v                 v
      PPL 1             PPL 2
```

Both inference runs use the same quantized weights and the same test dataset. Only the activation rounding method changes.
By comparing the two PPL values, we can estimate how much the rounding mismatch between calibration and inference affects model accuracy. 

-------------------------------------------

```
--calibration_rounding half_to_even

Calculating perplexities …
Wikitext-2 activation rounding: half_to_even
PPL half_to_even: 22.83082581
Wikitext-2 activation rounding: half_away_from_zero
PPL half_away_from_zero: 23.18802452
PPL delta (away - even): +0.35719872 (+1.564546%)

------------------------------------------------------------

--calibration_rounding half_away_from_zero

Calculating perplexities …
Wikitext-2 activation rounding: half_to_even
PPL half_to_even: 22.91050720
Wikitext-2 activation rounding: half_away_from_zero
PPL half_away_from_zero: 23.18665886
PPL delta (away - even): +0.27615166 (+1.205349%)
```
