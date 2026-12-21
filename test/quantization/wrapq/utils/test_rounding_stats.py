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

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from tico.quantization.wrapq.mode import Mode
from tico.quantization.wrapq.observers.minmax import MinMaxObserver
from tico.quantization.wrapq.qscheme import QScheme
from tico.quantization.wrapq.utils.rounding_stats import collect_rounding_stats
from tico.quantization.wrapq.wrappers.nn.quant_linear import QuantLinear


class TestRoundingStats(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "stats.csv"
        self.layer = QuantLinear(torch.nn.Linear(2, 2, bias=False))
        with torch.no_grad():
            self.layer.module.weight.copy_(torch.eye(2))
        self.layer.obs_weight.load_qparams(torch.ones(2), torch.zeros(2))
        for obs in (self.layer.obs_act_in, self.layer.obs_act_out):
            obs.load_qparams(torch.tensor(0.5), torch.tensor(128))
        self.layer._mode = Mode.QUANT

    def rows(self):
        with self.path.open(encoding="utf-8") as stream:
            return {row["observer"]: row for row in csv.DictReader(stream)}

    def test_unequal_batches_clipping_and_original_forward(self):
        batches = [
            torch.tensor([[0.25, -0.25]]),
            torch.tensor([[0.75, -0.75], [-64.25, 0.0]]),
        ]
        outputs = []
        handle = self.layer.register_forward_hook(
            lambda module, inputs, output: outputs.append(output)
        )
        self.addCleanup(handle.remove)
        collect_rounding_stats(torch.nn.Sequential(self.layer), batches, self.path)
        torch.testing.assert_close(outputs[0], torch.zeros(1, 2))
        self.assertIsNone(self.layer._activation_hook)
        rows = self.rows()
        self.assertEqual(set(rows), {"0.obs_act_in", "0.obs_act_out"})
        row = rows["0.obs_act_in"]
        self.assertEqual(int(row["elements"]), 6)
        self.assertEqual(int(row["ties"]), 5)
        # -64.25 is a tie but both codes saturate to zero.
        self.assertEqual(int(row["code_mismatches"]), 2)
        self.assertAlmostEqual(float(row["tie_pct"]), 500 / 6)
        self.assertAlmostEqual(float(row["code_mismatch_pct"]), 200 / 6)
        self.assertAlmostEqual(float(row["mse"]), 0.5 / 6)
        self.assertAlmostEqual(float(row["wrapq_output_mse"]), 0.5 / 6)
        self.assertEqual(int(rows["0.obs_act_out"]["ties"]), 0)

    @patch("tico.quantization.wrapq.utils.rounding_stats._CHUNK_ELEMENTS", 1)
    def test_per_channel_negative_axis(self):
        obs = MinMaxObserver(
            name="act_in", qscheme=QScheme.PER_CHANNEL_ASYMM, channel_axis=-1
        )
        obs.load_qparams(torch.tensor([0.5, 1.0]), torch.tensor([128, 127]))
        self.layer.obs_act_in = obs
        collect_rounding_stats(self.layer, [torch.tensor([[0.25, -0.5]])], self.path)
        row = self.rows()["obs_act_in"]
        self.assertEqual(int(row["code_mismatches"]), 2)
        self.assertEqual(float(row["mse"]), 0.625)

    def test_cleanup_after_failed_forward(self):
        with self.assertRaises(RuntimeError):
            collect_rounding_stats(self.layer, [torch.ones(1, 3)], self.path)
        self.assertIsNone(self.layer._activation_hook)
        self.assertFalse(self.path.exists())

    def test_no_quantized_activations(self):
        self.layer._mode = Mode.NO_QUANT
        with self.assertRaisesRegex(ValueError, "No affine activations"):
            collect_rounding_stats(self.layer, [torch.ones(1, 2)], self.path)
        self.assertFalse(self.path.exists())
