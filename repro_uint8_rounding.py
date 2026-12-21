"""Reproduce the UINT8 rounding mismatch between a Circle input and a constant."""

import numpy as np
import tico
import torch
from tico.circle.runtime import CircleReferenceRuntime, ExecutionMode


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("values", torch.tensor([-0.25, 0.25, 0.5]))

    def forward(self, x):
        # All three values are exact on the input grid. Keep QUANTIZE in Circle.
        x = torch.fake_quantize_per_tensor_affine(x, 0.25, 128, 0, 255)
        return (
            torch.fake_quantize_per_tensor_affine(x, 0.5, 128, 0, 255),
            torch.fake_quantize_per_tensor_affine(self.values, 0.5, 128, 0, 255),
        )


model = Model().eval()
x = model.values.clone()
eager_input, eager_const = model(x)
torch.testing.assert_close(eager_input, eager_const, rtol=0, atol=0)
print("PyTorch:", eager_input.tolist(), eager_const.tolist())

runtime = CircleReferenceRuntime(tico.convert(model, (x,)).circle_binary)
program = runtime.program
q = program.tensor(program.inputs[0]).quantization
assert (q.scale, q.zero_point) == ((0.25,), (128,))
for index in program.outputs:
    q = program.tensor(index).quantization
    assert (q.scale, q.zero_point) == ((0.5,), (128,))

# Encode x exactly on the input grid: x / 0.25 + 128.
codes = np.array([127, 129, 130], dtype=np.uint8)
dynamic, constant = runtime.run((codes,), mode=ExecutionMode.NATIVE).outputs
print("Circle UINT8:", dynamic.tolist(), constant.tolist())
fq_input, fq_const = runtime.run((x.numpy(),), mode=ExecutionMode.FAKE_QUANTIZE).outputs
print("Circle FAKE_QUANTIZE:", fq_input.tolist(), fq_const.tolist())

np.testing.assert_array_equal(dynamic, constant)
np.testing.assert_array_equal(fq_input, fq_const)
