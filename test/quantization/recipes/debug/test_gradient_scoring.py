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

"""Analytical sensitivities and opt-in native Gemma4 replay."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from tico.quantization.recipes.debug.layer_replay.gradients import (
    capture_batch,
    score,
    validate_gradient_options,
)
from tico.quantization.recipes.debug.layer_replay.study import run_layer_replay
from torch import nn
from torch.nn import functional as F

from test.quantization.recipes.debug.test_layer_replay import (
    _LayerReplayFixture,
    _Processor,
    _tokenize,
)


class _Toy(nn.Module):
    def __init__(self, kind="plain"):
        super().__init__()
        self.kind = kind
        self.block = nn.Linear(3, 3, bias=False, dtype=torch.float64)
        with torch.no_grad():
            self.block.weight.copy_(torch.eye(3))
        self.eval()

    def forward(self, input_ids, attention_mask, use_cache):
        assert not use_cache and not self.block.weight.requires_grad
        y = self.block(F.one_hot(input_ids, 3).double())
        if self.kind == "branch":
            y = y + self.block(y * 2)
        elif self.kind == "broken":
            y = self.block(y.detach())
        elif self.kind == "unused":
            self.block(y)
        elif self.kind == "bad":
            y = y.sqrt()
        elif self.kind == "prefix":
            y = y.cumsum(1)
        return SimpleNamespace(logits=y)


class TestGradientScoring(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.ids = torch.tensor([[0, 1, 2], [1, 2, 0]])
        self.mask = torch.ones_like(self.ids, dtype=torch.bool)

    def capture(self, m, *, targets=None, limit=100000, n=4):
        return capture_batch(
            m,
            {0: m.block},
            self.ids,
            self.mask,
            self.mask if targets is None else targets,
            limit=limit,
            probes=n,
            generator=torch.Generator().manual_seed(13),
        )

    def test_softmax_signed_finite_difference_and_sampled_kl(self):
        m = _Toy()
        batch = self.capture(m)
        (event,) = batch.boundaries
        expected = event.y[:, :-1].softmax(-1) - F.one_hot(self.ids[:, 1:], 3)
        torch.testing.assert_close(event.g[:, :-1], expected)
        self.assertFalse(event.g[:, -1].any())
        self.assertFalse(event.g.requires_grad)
        self.assertTrue(m.block.weight.requires_grad)
        self.assertIsNone(m.block.weight.grad)
        with torch.no_grad():
            m.block.weight.add_(
                torch.diag(torch.tensor([0.2, 0.4, -0.3], dtype=torch.double))
            )
        delta = m.block(event.x).detach() - event.y
        result = score([batch], {0: m.block})

        def ce(step):
            return F.cross_entropy(
                (event.y + step * delta)[:, :-1].reshape(-1, 3),
                self.ids[:, 1:].reshape(-1),
                reduction="sum",
            ).item()

        self.assertAlmostEqual(
            result["sums"]["signed"], (ce(1e-5) - ce(-1e-5)) / 2e-5, places=8
        )
        self.assertAlmostEqual(
            result["sums"]["seq_grad2"], (delta * event.g).square().sum().item()
        )
        self.assertAlmostEqual(
            result["sums"]["abs_grad"], (delta.square() * event.g.abs()).sum().item()
        )
        for i, v in enumerate(event.probes):
            self.assertAlmostEqual(
                result["probe_sums"][i],
                sum(float((a * b).sum()) ** 2 / 2 for a, b in zip(v, delta)),
            )
        self.assertAlmostEqual(
            result["scores"]["vjp_4"], sum(result["probe_sums"]) / 16
        )
        self.assertEqual(batch.targets, 4)

    def test_expected_vjp_matches_local_softmax_kl(self):
        # Enumerate a one-target distribution exactly, avoiding Monte Carlo noise.
        self.ids = self.ids[:1, :2]
        self.mask = self.mask[:1, :2]
        model = _Toy()
        logits = torch.tensor([1.0, 0.0, 0.0], dtype=torch.double, requires_grad=True)
        p = logits.detach().softmax(0)
        direct = (p * (p.log() - logits.log_softmax(0))).sum()
        torch.testing.assert_close(
            torch.autograd.grad(direct, logits)[0], torch.zeros_like(p)
        )
        delta = torch.tensor([0.3, -0.4, 0.2], dtype=torch.double)
        exact = 0.5 * ((p * delta.square()).sum() - (p * delta).sum().square())
        total = 0.0
        for i in range(3):
            with patch(
                "tico.quantization.recipes.debug.layer_replay.gradients._sample",
                return_value=torch.tensor([i]),
            ):
                event = self.capture(model, n=1).boundaries[0]
            total += p[i] * (event.probes[0][0, 0] @ delta).square() / 2
        torch.testing.assert_close(total, exact, rtol=1e-12, atol=1e-12)

    def test_residual_and_repeated_call(self):
        m = _Toy("branch")
        batch = self.capture(m)
        first, second = batch.boundaries
        torch.testing.assert_close(first.g, 3 * second.g)
        with torch.no_grad():
            m.block.weight.mul_(0.5)
        value = score([batch], {0: m.block})
        dot = sum((-0.5 * e.y * e.probes[0]).sum((1, 2)) for e in batch.boundaries)
        self.assertAlmostEqual(value["probe_sums"][0], float(dot.square().sum() / 2))
        self.assertEqual(value["targets"], 4)

    def test_distinct_masks_and_batch_sizes(self):
        m = _Toy("prefix")
        self.mask[1, -1] = False
        target = self.mask.clone()
        target[0, :2] = False
        batch = self.capture(m, targets=target)
        self.assertEqual(batch.targets, 2)
        self.assertTrue(batch.boundaries[0].g[0, 0].abs().sum() > 0)
        self.assertFalse(batch.boundaries[0].g[1, 1:].any())
        self.ids = self.ids[:1]
        self.mask = self.mask[:1]
        small = self.capture(m, targets=target[:1])
        torch.testing.assert_close(small.boundaries[0].g, batch.boundaries[0].g[:1])
        with self.assertRaisesRegex(ValueError, "scored target"):
            self.capture(m, targets=self.mask & False)

    def test_failures_restore_flags_and_remove_hooks(self):
        for kind, error in (
            ("broken", RuntimeError),
            ("unused", RuntimeError),
            ("bad", ValueError),
            ("limit", ValueError),
        ):
            m = _Toy(kind)
            with self.assertRaises(error):
                self.capture(m, limit=1 if kind == "limit" else 10000)
            self.assertFalse(m.block._forward_hooks)
            self.assertTrue(m.block.weight.requires_grad)
            self.assertIsNone(m.block.weight.grad)
        for options in (
            dict(max_bytes=0),
            dict(max_bytes=10, probes=5),
            dict(max_bytes=10, metric="vjp_1"),
        ):
            with self.assertRaises(ValueError):
                validate_gradient_options(options)


class TestLayerReplayGradientScoring(_LayerReplayFixture):
    def test_native_reference_does_not_change_grids_or_outputs(self):
        self.options["candidates"] = [self.options["candidates"][-1]]
        self.study["hash_logits"] = True
        base = run_layer_replay(self.cfg, self.root / "base")
        options = dict(max_bytes=20000, probes=4)
        self.study["gradient_scoring"] = options
        result = run_layer_replay(self.cfg, self.root / "native")
        self.assertEqual(result["gradient_capture"]["backwards"], 10)
        options["probes"] = 1
        one = run_layer_replay(self.cfg, self.root / "one")
        for name, row in result["results"].items():
            original = base["results"][name]
            for key in ("grid", "sites", "local"):
                self.assertEqual(original[key], row[key])
            for key in ("selection", "development"):
                self.assertEqual(original[key]["logits"], row[key]["logits"])
            self.assertEqual(row["gradient"]["targets"], 14)
            self.assertEqual(
                row["gradient"]["scores"]["vjp_1"],
                one["results"][name]["gradient"]["scores"]["vjp_1"],
            )
        self.assertIn("native_nmse", result["ranks"])
        self.assertIn("vjp_4_cascade", result["ranks"])

    def test_chat_prefix_and_gradient_cascade(self):
        def tokenize(processor, text, **kw):
            return (
                {"input_ids": torch.tensor([[2, 3]])}
                if text == "prefix"
                else _tokenize(processor, text, **kw)
            )

        self.cfg["evaluation"]["ppl"]["mode"] = "chat-prefix"
        self.study.update(
            mode="cascade",
            gradient_scoring=dict(max_bytes=20000, probes=1, metric="vjp_1"),
        )
        with patch.object(_Processor, "tokenizer", tokenize):
            result = run_layer_replay(self.cfg, self.root / "chat")
        self.assertEqual(result["gradient_capture"]["targets"], 12)
        self.assertEqual(result["fp"]["scored_tokens"], 12)
        self.assertEqual(result["quant_bytes"], 0)
        self.assertEqual(len(result["finalists"]), 3)
        for name in result["finalists"]:
            self.assertEqual(
                result["results"][name]["development"]["scored_tokens"], 28
            )
