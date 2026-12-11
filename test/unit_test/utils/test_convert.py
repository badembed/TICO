# Copyright (c) 2025 Samsung Electronics Co., Ltd. All Rights Reserved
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

import ast
import inspect
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import tico
import torch
from tico.serialize.quant_param import QPARAM_KEY
from torch.export import export, save

from test.modules.op.add import SimpleAdd


class ConvertTest(unittest.TestCase):
    def test_args(self):
        m = SimpleAdd()
        args, kwargs = m.get_example_inputs()
        tico.convert(m.eval(), args, kwargs)

    def test_kwargs(self):
        m = SimpleAdd()
        args, _ = m.get_example_inputs()
        kwargs = {"x": args[0], "y": args[1]}
        tico.convert(m.eval(), tuple(), kwargs)

    def test_args_kwargs(self):
        m = SimpleAdd()
        args, _ = m.get_example_inputs()
        x, y = args
        tico.convert(m.eval(), (x,), {"y": y})

    def test_fx_pass_dump(self):
        class FakeQuantReshape(torch.nn.Module):
            def forward(self, x):
                quantized = torch.fake_quantize_per_tensor_affine(x, 0.25, 3, 0, 255)
                return quantized.reshape(2, 1)

        model = FakeQuantReshape().eval()
        args = (torch.tensor([0.26, 1.10]),)
        env_var = "TICO_FX_PASS_DUMP_DIR"
        source_env_var = "TICO_FX_PASS_DUMP_SOURCE"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "fx_dump"
            with patch.dict(os.environ, {env_var: ""}):
                baseline = tico.convert(model, args).circle_binary
            self.assertFalse(root.exists())

            with patch.dict(os.environ, {env_var: str(root)}):
                os.environ.pop(source_env_var, None)
                converted = tico.convert(model, args).circle_binary
                (with_source,) = root.iterdir()
                circle_path = Path(temporary) / "model.circle"
                with patch.dict(os.environ, {source_env_var: "0"}):
                    tico.convert_to_file(model, args, circle_path)

            self.assertEqual(converted, baseline)
            self.assertEqual(circle_path.read_bytes(), baseline)
            (without_source,) = set(root.iterdir()) - {with_source}
            for run in (with_source, without_source):
                with self.subTest(run=run.name):
                    self._assert_fx_pass_dump(run)

            self.assertIn(
                "# File:", (with_source / "000000_input.py").read_text(encoding="utf-8")
            )
            for listing in without_source.glob("*.py"):
                source = listing.read_text(encoding="utf-8")
                self.assertNotIn("# File:", source)
                self.assertNotIn("No stacktrace found for following nodes", source)
                original = (with_source / listing.name).read_text(encoding="utf-8")
                self.assertEqual(
                    ast.dump(ast.parse(original)), ast.dump(ast.parse(source))
                )

    def _assert_fx_pass_dump(self, run: Path):
        snapshots = sorted(run.glob("*.txt"))
        self.assertEqual(snapshots[0].name, "000000_input.txt")
        python_listings = sorted(run.glob("*.py"))
        self.assertEqual(
            python_listings, [snapshot.with_suffix(".py") for snapshot in snapshots]
        )
        for listing in python_listings:
            ast.parse(listing.read_text(encoding="utf-8"), filename=str(listing))
        self.assertEqual(
            [int(snapshot.name.split("_", 1)[0]) for snapshot in snapshots],
            list(range(len(snapshots))),
        )
        restarts = sorted(run.glob("*_fake_quant_DecomposeFakeQuantize.txt"))
        self.assertGreaterEqual(len(restarts), 2)
        self.assertIn("Pass manager round: 1", restarts[0].read_text(encoding="utf-8"))
        self.assertIn("Pass manager round: 2", restarts[1].read_text(encoding="utf-8"))
        self.assertEqual(len(list(run.glob("*_pytorch_decompositions.txt"))), 1)

        (folded_path,) = run.glob("*_quantization_FoldQuantOps.txt")
        (forward_path,) = run.glob("*_quantization_PropagateQParamForward.txt")
        folded = folded_path.read_text(encoding="utf-8")
        propagated = forward_path.read_text(encoding="utf-8")
        self.assertIn("Reported modified: False", folded)
        self.assertIn("Graph signature", folded)
        self.assertIn("USER_INPUT", folded)
        self.assertIn("Tensor(shape=(2, 1), dtype=torch.float32)", folded)
        self.assertEqual(
            [line for line in folded.splitlines() if line.startswith("%")],
            [line for line in propagated.splitlines() if line.startswith("%")],
        )
        self.assertEqual(folded.count("qparam:"), 1)
        self.assertEqual(propagated.count("qparam:"), 2)
        self.assertIn("scale=[0.25], zero_point=[3]", propagated)
        python_source = forward_path.with_suffix(".py").read_text(encoding="utf-8")
        self.assertIn("torch.ops.aten.reshape.default", python_source)
        if (
            "additional_meta"
            in inspect.signature(torch.fx.GraphModule.print_readable).parameters
        ):
            self.assertIn(f"# {QPARAM_KEY}: QuantParam", python_source)


class ConvertFromExportedProgramTest(unittest.TestCase):
    def test_args(self):
        m = SimpleAdd()
        args, kwargs = m.get_example_inputs()
        with torch.no_grad():
            ep = export(m.eval(), args, kwargs)

        tico.convert_from_exported_program(ep)


class ConvertFromPt2Test(unittest.TestCase):
    def test_args(self):
        m = SimpleAdd()
        args, kwargs = m.get_example_inputs()
        with torch.no_grad():
            ep = export(m.eval(), args, kwargs)

        file_name: str = "ConvertFromPt2Test.test_args.pt2"
        with tempfile.TemporaryDirectory() as tmp:
            file_path = Path(tmp) / file_name
            save(ep, file_path)
            tico.convert_from_pt2(file_path)
