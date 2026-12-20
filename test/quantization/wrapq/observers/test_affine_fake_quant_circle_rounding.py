# Copyright (c) 2026 Samsung Electronics Co., Ltd. All Rights Reserved
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Check UINT8 affine fake quant against Circle halfway rounding."""

import unittest

import numpy as np
import tico
import torch
from circle_schema import circle
from tico.circle.runtime import CircleReferenceRuntime, ExecutionMode
from tico.quantization.wrapq.dtypes import UINT8
from tico.quantization.wrapq.observers.minmax import MinMaxObserver


class _SingleAffineModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.observer = MinMaxObserver(name="activation", dtype=UINT8)
        self.observer.load_qparams(torch.tensor(0.5), torch.tensor(128))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Keep the Circle input FLOAT32 so execution applies the quantization grid.
        return self.observer.fake_quant(x + 0.0)


class AffineFakeQuantCircleRoundingTest(unittest.TestCase):
    def test_rounding_saturation_and_gradient(self):
        observer = _SingleAffineModule().observer
        below_half = torch.nextafter(torch.tensor(-0.25), torch.tensor(0.0))
        above_half = torch.nextafter(torch.tensor(0.25), torch.tensor(0.0))
        values = torch.stack(
            (
                torch.tensor(-100.0),
                torch.tensor(-0.25),
                below_half,
                torch.tensor(0.25),
                above_half,
                torch.tensor(63.6),
                torch.tensor(100.0),
            )
        ).requires_grad_()

        result = observer.fake_quant(values)
        torch.testing.assert_close(
            result,
            torch.tensor([-64.0, -0.5, 0.0, 0.5, 0.0, 63.5, 63.5]),
            rtol=0,
            atol=0,
        )
        result.sum().backward()
        torch.testing.assert_close(
            values.grad, torch.tensor([0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]),
            rtol=0, atol=0,
        )

    def test_halfway_values_match_after_circle_export(self):
        module = _SingleAffineModule().eval()
        values = torch.tensor([-0.25, 0.25])

        with torch.no_grad():
            pytorch_result = module.observer.fake_quant(values)
        torch.testing.assert_close(
            pytorch_result, torch.tensor([-0.5, 0.5]), rtol=0, atol=0
        )

        converted = tico.convert(module, (values,))
        runtime = CircleReferenceRuntime(converted.circle_binary)
        program = runtime.program
        self.assertEqual(
            program.tensor(program.inputs[0]).tensor_type,
            circle.TensorType.TensorType.FLOAT32,
        )
        self.assertEqual(
            program.tensor(program.outputs[0]).tensor_type,
            circle.TensorType.TensorType.UINT8,
        )
        output = program.tensor(program.outputs[0])
        self.assertEqual(output.quantization.scale, (0.5,))
        self.assertEqual(output.quantization.zero_point, (128,))

        circle_result = runtime.run(
            (values.numpy(),), mode=ExecutionMode.FAKE_QUANTIZE
        ).outputs[0]
        np.testing.assert_array_equal(
            circle_result,
            np.array([-0.5, 0.5], dtype=np.float32),
        )
        np.testing.assert_array_equal(circle_result, pytorch_result.numpy())


if __name__ == "__main__":
    unittest.main()
