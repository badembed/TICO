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

import copy
import unittest

import torch

from tico.quantization import convert, prepare
from tico.quantization.algorithm.gptq.block import GPTQBlockQuantizer, GPTQTarget
from tico.quantization.algorithm.gptq.gptq import GPTQ
from tico.quantization.config.gptq import GPTQConfig
from torch import nn


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False)

    def forward(self, x, *, residual):
        return (self.proj(x) + residual,)


class _Stack(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_Block(), _Block()])


class _Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _Stack()

    def forward(self, x, *, residual):
        for block in self.model.layers:
            x = block(x, residual=residual)[0]
        return x


class TestGPTQBlock(unittest.TestCase):
    def test_missing_target_rejected_before_weight_mutation(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(8)
            active = nn.Linear(4, 4, bias=False)
            idle = nn.Linear(4, 4, bias=False)
        before = active.weight.detach().clone()
        driver = GPTQBlockQuantizer(GPTQConfig(show_progress=False), 1)
        targets = [
            GPTQTarget("active", "active", active, active),
            GPTQTarget("idle", "idle", idle, idle),
        ]
        with self.assertRaisesRegex(ValueError, "No GPTQ observations.*idle"):
            driver.quantize(
                targets,
                lambda _: active(torch.eye(4)),
                block_index=0,
                require_observed=True,
            )
        self.assertTrue(torch.equal(active.weight, before))
        self.assertFalse(active._forward_hooks)
        self.assertFalse(idle._forward_hooks)

    @torch.no_grad()
    def test_two_block_replay_matches_direct_solvers(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            original = _Decoder().eval()
            batches = [(torch.randn(1, 5, 4), torch.randn(1, 5, 4)) for _ in range(2)]
        weights = [0.5, 3.0]

        for use_original in (False, True):
            with self.subTest(use_original=use_original):
                config = GPTQConfig(
                    weight_bits=4,
                    weight_bits_overrides={"model.layers.1.proj": 3},
                    use_orig_model_inference=use_original,
                    sample_weights=weights,
                    show_progress=False,
                )
                model = prepare(copy.deepcopy(original), config)
                for x, residual in batches:
                    model(x, residual=residual)

                seen = []
                handle = model.model.layers[1].proj.register_forward_pre_hook(
                    lambda _, args: seen.append(args[0].clone())
                )
                try:
                    converted = convert(model)
                finally:
                    handle.remove()

                # Drive the numerical core directly, without hooks or a replay cache.
                inputs = [x for x, _ in batches]
                for i, bits in enumerate((4, 3)):
                    fp = original.model.layers[i]
                    assert isinstance(fp, _Block)
                    reference = copy.deepcopy(fp)
                    solver = GPTQ(reference.proj)
                    solver.quantizer.configure(bits=bits, perchannel=True, sym=False)
                    for x, weight in zip(inputs, weights):
                        solver.add_batch(x, reference.proj(x), weight=weight)
                    solver.fasterquant(actorder=True)
                    solver.free()

                    actual = converted.model.layers[i].proj
                    self.assertFalse(torch.equal(reference.proj.weight, fp.proj.weight))
                    self.assertTrue(torch.equal(actual.weight, reference.proj.weight))
                    grid = converted.quantizers[f"model.layers.{i}.proj"]
                    for field in ("scale", "zero", "maxq"):
                        torch.testing.assert_close(
                            getattr(grid, field),
                            getattr(solver.quantizer, field),
                            atol=0,
                            rtol=0,
                        )
                    if i == 0:
                        source = fp if use_original else reference
                        inputs = [source(x, residual=r)[0] for x, r in batches]
                        # The original-model re-forward uses a separate copy.
                        expected = inputs if use_original else inputs * 2
                        self.assertEqual(len(seen), len(expected))
                        for observed, wanted in zip(seen, expected):
                            self.assertTrue(torch.equal(observed, wanted))
