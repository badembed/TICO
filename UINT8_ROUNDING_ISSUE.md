# [Quantization] UINT8 rounding mismatch reverses the ranking of activation scales by output MSE

A two-candidate search using WrapQ fake quantization selects a scale with **4× the output MSE** of the other candidate in the exported Circle reference model. The graph has just two operators, `QUANTIZE` and `SUM`.

## Observed behavior

The FP32 target is `sum([0.25, 0.75]) = 1.0`. Only the intermediate UINT8 activation scale changes. All zero points are 128. Both the input and output scales are fixed at 0.25, so the inputs and all candidate sums are exactly representable.

| Activation scale | WrapQ activations | WrapQ sum | WrapQ output MSE | Circle activations | Circle sum | Circle output MSE |
|---:|---|---:|---:|---|---:|---:|
| 0.50 | [0, 1] | 1.00 | **0** | [0.5, 1] | 1.50 | 0.25 |
| 0.75 | [0, 0.75] | 0.75 | 0.0625 | [0, 0.75] | 0.75 | **0.0625** |

At scale 0.5 the normalized inputs are 0.5 and 1.5. [WrapQ](https://github.com/Samsung/TICO/blob/5be29a73c85465806c9d082dd4b39001bda7ca36/tico/quantization/wrapq/observers/affine_base.py#L636) uses PyTorch fake quantization, which rounds these to 0 and 2. [Circle QUANTIZE](https://github.com/Samsung/TICO/blob/5be29a73c85465806c9d082dd4b39001bda7ca36/tico/circle/runtime/quantization.py#L134-L139) rounds them to 1 and 2. The two activation errors cancel in the eager sum and add up in Circle.

## Expected behavior

When selecting a scale for Circle export, the candidate that minimizes eager output MSE should also minimize Circle reference output MSE for this graph. With the current Circle rounding rule, scale 0.75 is the better of these two candidates.

## Minimal reproduction

Save as `repro_uint8_scale_selection.py` and run `python repro_uint8_scale_selection.py` with TICO installed.

```python
"""Compare two UINT8 activation scales by MSE at the output of a sum."""

import tico
import torch
from tico.circle.runtime import CircleReferenceRuntime, ExecutionMode
from tico.quantization.wrapq.dtypes import UINT8
from tico.quantization.wrapq.observers.minmax import MinMaxObserver


class Model(torch.nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.obs = MinMaxObserver(name="activation", dtype=UINT8)
        self.obs.load_qparams(torch.tensor(scale), torch.tensor(128))

    def forward(self, x):
        # Fixed input and output grids represent all inputs and sums exactly.
        x = torch.fake_quantize_per_tensor_affine(x, 0.25, 128, 0, 255)
        y = self.obs.fake_quant(x).sum(dim=1)
        return torch.fake_quantize_per_tensor_affine(y, 0.25, 128, 0, 255)


x = torch.tensor([[0.25, 0.75]])
target = x.sum(dim=1).item()
eager_mse, circle_mse = {}, {}
for scale in (0.5, 0.75):
    model = Model(scale).eval()
    eager = model(x).item()
    runtime = CircleReferenceRuntime(tico.convert(model, (x,)).circle_binary)
    result = runtime.run((x.numpy(),), mode=ExecutionMode.FAKE_QUANTIZE)
    circle = result.outputs[0].item()
    eager_mse[scale] = (eager - target) ** 2
    circle_mse[scale] = (circle - target) ** 2
    print(f"{scale=}, {eager=}, {circle=}")

best_eager = min(eager_mse, key=eager_mse.__getitem__)
best_circle = min(circle_mse, key=circle_mse.__getitem__)
print("WrapQ MSE:", eager_mse, "best scale:", best_eager)
print("Circle MSE:", circle_mse, "best scale:", best_circle)
assert circle_mse[best_eager] == circle_mse[best_circle], "Suboptimal scale in Circle"
```

```text
scale=0.5, eager=1.0, circle=1.5
scale=0.75, eager=0.75, circle=0.75
WrapQ MSE: {0.5: 0.0, 0.75: 0.0625} best scale: 0.5
Circle MSE: {0.5: 0.25, 0.75: 0.0625} best scale: 0.75
AssertionError: Suboptimal scale in Circle
```

## Scope and environment

The script explicitly searches two frozen grids using MSE **after SUM**. At an exact half step the two neighboring levels have equal squared error for the individual activation. This example therefore makes no claim that the local elementwise objective in `MSEObserver` changes. It demonstrates an effect on downstream reconstruction error.

- Samsung/TICO `5be29a73c85465806c9d082dd4b39001bda7ca36`
- Python 3.12.10, PyTorch 2.13.0, NumPy 2.5.5, macOS arm64, CPU
- Reproduced with `circle_optimize=True` and `False` in the built-in reference runtime, mode `FAKE_QUANTIZE`. No hardware backend was tested.
