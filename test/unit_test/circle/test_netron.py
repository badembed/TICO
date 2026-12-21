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

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from circle_schema import circle
from tico.circle.cli import main
from tico.circle.inspect.netron import make_netron_model

from test.support.circle.builder import CircleModelBuilder


@unittest.skipUnless(
    importlib.util.find_spec("onnx"), "optional ONNX package is absent"
)
class CircleNetronTest(unittest.TestCase):
    def test_export_netron_preserves_operators_values_and_direct_output(self):
        import onnx

        builder = CircleModelBuilder()
        source = builder.input("tokens", [1, 3], dtype=np.uint8)
        result = builder.reshape(source, [3, 1], name="result")
        builder.set_outputs(result, source)
        quant = circle.QuantizationParameters.QuantizationParametersT()
        quant.scale = [0.25]
        quant.zeroPoint = [3]
        for index in (source, result):
            tensor = builder.subgraph.tensors[index]
            tensor.type = circle.TensorType.TensorType.UINT4
            tensor.quantization = quant

        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "input.circle"
            output_path = Path(directory) / "netron.onnx"
            builder.build().save(input_path)
            self.assertEqual(
                main(["export-netron", str(input_path), "-o", str(output_path)]), 0
            )
            model = onnx.load(output_path)

        onnx.checker.check_model(model)
        (node,) = model.graph.node
        self.assertEqual(node.op_type, "RESHAPE")
        self.assertEqual(node.domain, "com.samsung.circle")
        self.assertEqual(list(node.input), ["0: tokens", "1: result_shape"])
        self.assertEqual(list(node.output), ["2: result"])
        self.assertEqual(
            [value.name for value in model.graph.output], ["2: result", "0: tokens"]
        )
        (constant,) = model.graph.initializer
        np.testing.assert_array_equal(onnx.numpy_helper.to_array(constant), [3, 1])
        for value in model.graph.output:
            self.assertEqual(value.type.tensor_type.elem_type, onnx.TensorProto.UINT4)
            payload = json.loads(value.doc_string)
            self.assertEqual(payload["quantization"]["scale"], [0.25])
            self.assertEqual(payload["quantization"]["zeroPoint"], [3])

    def test_export_netron_rejects_unknown_subgraph(self):
        builder = CircleModelBuilder()
        source = builder.input("source", [1])
        builder.set_outputs(source)
        with self.assertRaisesRegex(IndexError, "Subgraph index 1"):
            make_netron_model(builder.build(), subgraph_index=1)
