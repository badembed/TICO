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

import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch

from tico.quantization import prepare
from tico.quantization.algorithm.gptq.block import GPTQBlockQuantizer, GPTQTarget
from tico.quantization.algorithm.gptq.gptq import GPTQ
from tico.quantization.config import affine, PTQConfig
from tico.quantization.recipes.adapters.llama import LlamaAdapter
from tico.quantization.recipes.blockwise import BlockwisePlan, CalibrationRegion
from tico.quantization.recipes.config import load_recipe_config
from tico.quantization.recipes.context import RecipeContext
from tico.quantization.recipes.debug.cpu_fixtures import llama_model
from tico.quantization.recipes.runner import QuantizationRunner
from tico.quantization.recipes.stages import get_stage
from tico.quantization.wrapq.dtypes import DType
from tico.quantization.wrapq.lifecycle import validate_frozen_model
from tico.quantization.wrapq.mode import Mode
from tico.quantization.wrapq.wrappers.llama.quant_decoder_layer import (
    QuantLlamaDecoderLayer,
)
from tico.quantization.wrapq.wrappers.nn.quant_linear import QuantLinear


class _ScalarAdapter:
    family = "scalar"

    def build_ptq_config(self, ctx, cfg):
        return PTQConfig(activation=affine(DType.uint(4)), weight=affine(DType.uint(4)))

    def build_blockwise_plan(self, ctx, model):
        def run(module, sample):
            return module(sample)

        blocks = []
        for layer in model:
            op = layer.wrapped
            target = GPTQTarget(op.fp_name, "", op, op.module)
            blocks.append(CalibrationRegion(layer, run, targets=(target,)))
        return BlockwisePlan(
            CalibrationRegion(torch.nn.Identity(), run),
            tuple(blocks),
            CalibrationRegion(torch.nn.Identity(), run),
        )


class TestJointGPTQPTQ(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        self.stage: dict[str, Any] = {
            "name": "gptq_ptq",
            "gptq": {"weight_bits": 4, "show_progress": False},
            "ptq": {
                "profile": "npu_export",
                "activation": "int16",
                "linear_weight": "uint4",
            },
        }
        self.ctx = RecipeContext(
            cfg={"pipeline": [self.stage]},
            adapter=LlamaAdapter(),
            model=llama_model(head_dim=8, layers=2),
            calibration_inputs=[torch.arange(i, i + 5)[None, :] for i in (2, 9)],
        )

    def test_joint_replay_and_weight_grids(self):
        events = []
        grids = {}
        forward = QuantLlamaDecoderLayer.forward
        quantize = GPTQBlockQuantizer.quantize

        def record(layer, x, **kwargs):
            out = forward(layer, x, **kwargs)
            events.append((layer.fp_name, layer._mode, x.clone(), out[0].clone()))
            return out

        def solve(driver, *args, **kwargs):
            result = quantize(driver, *args, **kwargs)
            for name, grid in result.items():
                grids[name] = (grid.scale.flatten().clone(), grid.zero.flatten().int())
            return result

        with (
            patch.object(QuantLlamaDecoderLayer, "forward", record),
            patch.object(GPTQBlockQuantizer, "quantize", solve),
        ):
            get_stage("gptq_ptq").run(self.ctx, self.stage)

        model = self.ctx.require_model()
        self.assertFalse(hasattr(model, "tico_quantizer"))
        self.assertEqual(
            [(name, mode) for name, mode, _, _ in events],
            [
                (f"model.layers.{i}", mode)
                for i in range(2)
                for mode in (Mode.NO_QUANT, Mode.CALIB, Mode.QUANT)
                for _ in self.ctx.calibration_inputs
            ],
        )
        for batch in range(2):
            calibrated = events[2 + batch][3]
            quantized = events[4 + batch][3]
            self.assertFalse(torch.equal(calibrated, quantized))
            self.assertTrue(torch.equal(events[6 + batch][2], quantized))

        validate_frozen_model(model)
        self.assertEqual(len(grids), 14)
        for module in model.modules():
            if isinstance(module, QuantLinear) and module.fp_name in grids:
                self.assertTrue(module.obs_weight._qparams_locked)
                self.assertFalse(module.obs_weight.enabled)
                self.assertFalse(module._forward_hooks)
                # Includes k_proj, whose weights were already folded at prepare().
                torch.testing.assert_close(
                    module.obs_weight.compute_qparams(),
                    grids.pop(module.fp_name),
                    rtol=0,
                    atol=0,
                )
        self.assertEqual(grids, {})

        config = self.ctx.adapter.build_ptq_config(
            RecipeContext(
                cfg=self.ctx.cfg,
                adapter=self.ctx.adapter,
                model=llama_model(head_dim=8, layers=2),
            ),
            self.stage["ptq"],
        )
        restored = prepare(llama_model(head_dim=8, layers=2), config).eval()
        restored.load_state_dict(model.state_dict())
        for x in self.ctx.calibration_inputs:
            logits = model(x, use_cache=True).logits
            self.assertTrue(torch.isfinite(logits).all())
            self.assertTrue(torch.equal(logits, restored(x, use_cache=True).logits))

    def test_runner_schedules_two_pass_observers(self):
        for observer, options in (
            ("dataset_mse", {"num_grid": 4}),
            ("mse_octav", {"num_bins": 64}),
        ):
            with self.subTest(observer=observer):
                self.ctx.model = llama_model(head_dim=8, layers=2)
                self.stage["ptq"].update(
                    profile="reference_eval",
                    activation={"dtype": "int8", "observer": observer, **options},
                )
                get_stage("gptq_ptq").run(self.ctx, self.stage)
                reports = self.ctx.artifacts["gptq_ptq_reports"]
                self.assertEqual([r.runtime_passes for r in reports], [2, 2, 2, 2])
                for report in reports:
                    self.assertEqual([p.items for p in report.passes], [2, 2])
                output = self.ctx.model(self.ctx.calibration_inputs[0], use_cache=True)
                self.assertTrue(torch.isfinite(output.logits).all())

    def test_incompatible_last_projection_rejected_before_solving(self):
        self.stage["gptq"]["weight_bits_overrides"] = {
            "model.layers.1.mlp.down_proj": 8
        }
        model = self.ctx.model
        initial = {name: p.detach().clone() for name, p in model.named_parameters()}
        with self.assertRaisesRegex(ValueError, "model.layers.1.mlp.down_proj"):
            get_stage("gptq_ptq").run(self.ctx, self.stage)
        for name, p in model.named_parameters():
            self.assertTrue(torch.equal(p, initial[name]))

    def test_failure_restores_hooks_and_modes(self):
        called = []

        def fail(layer, x, **kwargs):
            called.append(layer)
            raise RuntimeError("replay failed")

        with patch.object(QuantLlamaDecoderLayer, "forward", fail):
            with self.assertRaisesRegex(RuntimeError, "replay failed"):
                get_stage("gptq_ptq").run(self.ctx, self.stage)
        self.assertEqual(len(called), 1)
        for module in called[0].modules():
            if isinstance(module, QuantLinear):
                self.assertIs(module._mode, Mode.CALIB)
                self.assertFalse(module._forward_hooks)
        self.assertNotIn("gptq_ptq_reports", self.ctx.artifacts)

    def test_second_hessian_uses_quantized_first_output(self):
        # Identity weights, UINT4 range [0, 7.5]. Step 0.5 maps 0.7 to 0.5.
        model = torch.nn.Sequential(
            torch.nn.Linear(1, 1, bias=False), torch.nn.Linear(1, 1, bias=False)
        )
        for layer in model:
            assert isinstance(layer, torch.nn.Linear)
            torch.nn.init.ones_(layer.weight)
        self.ctx.model = model
        self.ctx.adapter = _ScalarAdapter()
        self.ctx.calibration_inputs = [torch.tensor([[v]]) for v in (0.7, 7.5)]
        hessians: list[torch.Tensor] = []
        solve = GPTQ.fasterquant

        def record(solver, **options):
            hessians.append(solver.H.clone())
            return solve(solver, **options)

        with patch.object(GPTQ, "fasterquant", record):
            get_stage("gptq_ptq").run(self.ctx, self.stage)
        self.assertEqual(len(hessians), 2)
        for h, first in zip(hessians, (0.7, 0.5)):
            expected = torch.tensor([[first]]).square() + 7.5**2
            self.assertTrue(torch.equal(h, expected))
        self.assertEqual(self.ctx.model(self.ctx.calibration_inputs[0]).item(), 0.5)

    def test_joint_yaml_uses_adapter_and_blocks_conflicting_stages(self):
        path = (
            Path(__file__).resolve().parents[4]
            / "tico/quantization/examples/configs/llama_joint.yaml"
        )
        cfg = load_recipe_config(path, ["runtime.show_progress=false"])
        cfg["export"] = {"enabled": False}
        cfg["pipeline"].append({"name": "ptq"})

        def load(adapter, ctx):
            ctx.model = self.ctx.model
            return ctx

        with (
            patch.object(
                LlamaAdapter, "load_model", autospec=True, side_effect=load
            ) as loader,
            patch.object(
                LlamaAdapter,
                "build_calibration_inputs",
                return_value=self.ctx.calibration_inputs,
            ),
        ):
            with self.assertRaisesRegex(ValueError, "replaces both"):
                QuantizationRunner().run(cfg)
            loader.assert_not_called()
            cfg["pipeline"][-1]["enabled"] = False
            result = QuantizationRunner().run(cfg)
        validate_frozen_model(result.model)
        self.assertEqual(len(result.artifacts["gptq_ptq_reports"]), 4)

    def test_unsupported_options_fail_before_loading_model(self):
        for section, key, value, message in (
            ("gptq", "groupsize", 2, "groupsize=-1"),
            ("gptq", "variant", "universal", "classic GPTQ"),
            ("ptq", "reuse_gptq_qparams", False, "reuse_gptq_qparams"),
            ("ptq", "decode_calibration_steps", 1, "prefill only"),
        ):
            with self.subTest(key=key), patch.dict(self.stage[section], {key: value}):
                cfg = {
                    "model": {"family": "llama", "name_or_path": "unused"},
                    "runtime": {"print_config": False},
                    "pipeline": [self.stage],
                }
                with patch.object(LlamaAdapter, "load_model") as load:
                    with self.assertRaisesRegex(ValueError, message):
                        QuantizationRunner().run(cfg)
                    load.assert_not_called()
