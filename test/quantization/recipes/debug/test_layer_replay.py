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

"""Fixed-input replay, held-out scoring and deletion of redundant grids."""

import json
import sys
import unittest
from unittest.mock import patch

import torch
import yaml
from tico.quantization.recipes.debug.layer_replay.mlp import Errors, saturation
from tico.quantization.recipes.debug.layer_replay.ranking import plans, rank_report
from tico.quantization.recipes.debug.layer_replay.study import run_layer_replay
from tico.quantization.recipes.debug.layer_replay.windows import documents, token_loss
from tico.quantization.wrapq.observers.mx import MXObserver

from test.quantization.recipes.debug.test_observer_replay import (
    _Processor,
    _ReplayFixture,
    fixture,
)


class TestLayerReplayMetrics(unittest.TestCase):
    def test_rank_ties_inversion_and_missing(self):
        truth = dict(a=0, b=1, c=2, d=3)
        reverse = rank_report(dict(a=3, b=2, c=1, d=0), truth)
        self.assertEqual(reverse["spearman"], -1)
        self.assertEqual(reverse["kendall_tau_b"], -1)
        self.assertEqual(reverse["regret_at_1"], 3)
        self.assertEqual(reverse["regret_at_3"], 1)
        self.assertFalse(reverse["hit_at_3"])
        self.assertAlmostEqual(reverse["recall_at_3"], 2 / 3)
        tied = rank_report(dict(truth, b=0), truth)
        self.assertAlmostEqual(tied["spearman"], (4.5 / 5) ** 0.5)
        self.assertAlmostEqual(tied["kendall_tau_b"], (5 / 6) ** 0.5)
        self.assertIsNone(rank_report({}, {})["regret_at_1"])
        self.assertIsNone(rank_report(dict.fromkeys(truth, 1), truth)["spearman"])
        with self.assertRaises(ValueError):
            rank_report({}, truth)
        with self.assertRaises(ValueError):
            rank_report(dict(truth, a=float("nan")), truth)

    def test_mask_energy_and_aggregation(self):
        x = torch.tensor([[[2.0, 3.0], [float("nan"), 0.0]]])
        y = torch.zeros_like(x)
        mask = torch.tensor([[True, False]])
        stats = Errors()
        stats.update(x, y, mask)
        self.assertEqual(stats.report()["nmse"], 13e12)
        other = Errors()
        other.update(y, x, mask)
        stats.add(other, 2)
        self.assertAlmostEqual(stats.report()["nmse"], 1.5)
        self.assertAlmostEqual(stats.report()["mse"], 6.5)
        self.assertEqual(stats.max_abs, 3)
        for invalid in (mask & False, mask | True, mask.float()):
            with self.assertRaises(ValueError):
                stats.update(x, y, invalid)

    def test_block_saturation_masks_and_padding(self):
        obs = MXObserver(name="act_in", axis=-1)
        x = torch.zeros(1, 3, 33)
        x[0, 0, 0] = 1.99
        x[0, 0, 32] = 1.99
        x[0, 1, 0] = 64
        x[0, 2, :] = 1.99
        self.assertEqual(
            saturation(obs, x, torch.tensor([[True, True, False]])), (2, 66)
        )

    def test_roles_and_weights(self):
        roles = {i: ("sliding", "owner", 32) for i in range(6)}
        roles[6] = ("full", "consumer", 64)
        p = plans(roles, 3)
        self.assertEqual(list(p["first"]), [0, 1])
        self.assertEqual(list(p["uniform"]), [0, 3, 6])
        self.assertEqual(p["stratified"], {0: 3, 5: 3, 6: 1})
        with self.assertRaises(ValueError):
            plans(roles, 1)

    def test_documents_and_chunked_kl(self):
        rows = [
            dict(text=t)
            for t in ["", " = Title = ", " = = Section = = ", "body", " = Next = "]
        ]
        self.assertEqual(
            list(documents(rows)), ["= Title =\n= = Section = =\nbody", "= Next ="]
        )
        x = torch.arange(204, dtype=torch.float32).reshape(1, 68, 3)
        ids = torch.zeros(1, 68, dtype=torch.long)
        loss, kl = token_loss(x, ids, x)
        self.assertEqual(kl, 0.0)
        self.assertAlmostEqual(loss, -67 * x[0, 0].double().log_softmax(-1)[0].item())
        self.assertGreater(token_loss(x, ids, -x)[1], 0)


def _tokenize(self, text, **kwargs):
    seed = int(text.split()[1]) + 80
    return {
        "input_ids": torch.randint(
            4, 60, (1, 16), generator=torch.Generator().manual_seed(seed)
        )
    }


@unittest.skipUnless(fixture._has_gemma4(), "Gemma4 requires compatible transformers")
class _LayerReplayFixture(_ReplayFixture):
    def setUp(self):
        super().setUp()
        self.cfg["runtime"]["seed"] = 12
        self.cfg["evaluation"] = dict(
            enabled=True,
            selected_tasks=["ppl"],
            max_seq_len=16,
            ppl=dict(dataset="wikitext2", split="validation", mode="raw"),
        )
        self.options.pop("max_windows")
        self.study = self.cfg["layer_replay"] = dict(
            mode="validate",
            seed=17,
            max_bytes=200000,
            fp_max_bytes=100000,
            representatives=2,
            shortlist=3,
            selection=dict(count=2, length=8),
            development=dict(count=2, length=16),
        )
        self.stack.enter_context(patch.object(_Processor, "tokenizer", _tokenize))
        self.stack.enter_context(
            patch(
                "tico.quantization.recipes.debug.layer_replay.windows.get_dataset",
                return_value=([dict(text=f"= {i} =") for i in range(24)], None),
            )
        )


class TestLayerReplayIntegration(_LayerReplayFixture):
    def test_real_mlp_replay_and_shortlist(self):
        from tico.quantization.examples import inspector

        # Distinguish the two consecutive grids. Equal mul and act_in
        # grids can legitimately give zero incremental rounding error.
        self.cfg["pipeline"][1]["raw_overrides"] = {
            "model.language_model.layers.0.mlp.mul": {"kind": "affine", "dtype": "int8"}
        }
        self.study["hash_logits"] = True
        self.options["verify_full_ptq"] = ["mx8"]
        path = self.root / "study.yaml"
        path.write_text(yaml.safe_dump(self.cfg))
        out = self.root / "all"
        with patch.object(
            sys,
            "argv",
            [
                "inspector",
                "--mode",
                "layer-replay",
                "--config",
                str(path),
                "--output-dir",
                str(out),
            ],
        ):
            inspector.main()
        result = json.loads((out / "study.json").read_text())
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["roles"]["1"], ["full_attention", "consumer", 64])
        self.assertEqual(result["quant_events"], 4)
        self.assertEqual(result["quant_bytes"], 4 * 8 * 16 * 4 * 3)
        rows = result["results"]
        self.assertEqual(rows["mx8"]["full_ptq"]["verification"], "exact")
        self.assertEqual(rows["minmax"]["duplicate_of"], "baseline")
        self.assertNotIn("minmax", result["ranks"]["short"]["order"])
        base = rows["baseline"]["local"]["aggregate"]["first"]
        self.assertEqual(base["baseline"]["sse"], 0)
        self.assertGreater(base["target_off"]["sse"], 0)
        self.assertEqual(rows["mx8"]["development"]["scored_tokens"], 30)
        self.assertGreater(rows["mx8"]["selection"]["kl"], 0)
        self.study["mode"] = "cascade"
        self.options["verify_full_ptq"] = []
        cascade = run_layer_replay(self.cfg, self.root / "short")
        self.assertEqual(cascade["finalists"], result["finalists"])
        self.assertEqual(len(cascade["finalists"]), 3)
        for name, row in cascade["results"].items():
            self.assertEqual("development" in row, name in result["finalists"])
            if "development" in row:
                self.assertEqual(
                    row["development"]["logits"], rows[name]["development"]["logits"]
                )

    def test_changed_native_weights_rejected_before_capture(self):
        load = self.load.side_effect

        def replace_weights(context):
            ctx = load(context)
            with torch.no_grad():
                ctx.model.model.language_model.layers[0].mlp.down_proj.weight.neg_()
            return ctx

        self.load.side_effect = replace_weights
        with patch(
            "tico.quantization.recipes.debug.layer_replay.study.windows"
        ) as windows:
            with self.assertRaisesRegex(ValueError, "Native FP weights mismatch"):
                run_layer_replay(self.cfg, self.root / "changed-kl")
            self.study.pop("fp_max_bytes")
            self.study["gradient_scoring"] = dict(max_bytes=20000)
            with self.assertRaisesRegex(ValueError, "Native FP weights mismatch"):
                run_layer_replay(self.cfg, self.root / "changed-gradients")
            windows.assert_not_called()

    def test_hash_logits_only_for_requested_controls(self):
        self.options["candidates"] = [self.options["candidates"][-1]]
        self.options["verify_full_ptq"] = ["mx8"]
        result = run_layer_replay(self.cfg, self.root / "controls")
        rows = result["results"]
        self.assertNotIn("logits", result["fp"])
        for phase in ("selection", "development"):
            self.assertNotIn("logits", rows["baseline"][phase])
            self.assertEqual(
                rows["mx8"][phase]["logits"], rows["mx8"]["full_ptq"][phase]["logits"]
            )
        self.options["verify_full_ptq"] = []
        self.study["mode"] = "cascade"
        with patch(
            "tico.quantization.recipes.debug.layer_replay.windows.tensor_record",
            side_effect=AssertionError("unexpected logit transfer"),
        ):
            fast = run_layer_replay(self.cfg, self.root / "fast")
        self.assertEqual(fast["finalists"], result["finalists"])
        for name in fast["finalists"]:
            self.assertEqual(
                fast["results"][name]["development"]["documents"],
                rows[name]["development"]["documents"],
            )

    def test_preflight_and_limits(self):
        self.study["hash_logits"] = "false"
        with self.assertRaisesRegex(ValueError, "hash_logits"):
            run_layer_replay(self.cfg, self.root / "bad-option")
        self.study.pop("hash_logits")
        self.cfg["evaluation"]["ppl"]["split"] = "test"
        with self.assertRaisesRegex(ValueError, "validation"):
            run_layer_replay(self.cfg, self.root / "test")
        self.load.assert_not_called()
        self.cfg["evaluation"]["ppl"]["split"] = "validation"
        self.study["max_bytes"] = 4
        with self.assertRaisesRegex(ValueError, "QUANT cache"):
            run_layer_replay(self.cfg, self.root / "limit")
        self.assertEqual(
            json.loads((self.root / "limit/study.json").read_text())["status"],
            "incomplete",
        )
