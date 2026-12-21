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
