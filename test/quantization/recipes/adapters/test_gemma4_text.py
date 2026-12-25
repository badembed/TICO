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


"""Run the Laghu presets with a tiny local Gemma 4 causal LM."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test.quantization.recipes.optional_dependency_stubs import (
    install_optional_dependency_stubs,
)

install_optional_dependency_stubs()

import torch

from tico.quantization.recipes import adapters
from tico.quantization.recipes.adapters.gemma4_text import Gemma4TextAdapter
from tico.quantization.recipes.config import load_recipe_config
from tico.quantization.recipes.context import RecipeContext
from tico.quantization.recipes.debug.cpu_fixtures import gemma_model
from tico.quantization.recipes.debug.layer_replay.evaluation import isolated_rng
from tico.quantization.recipes.debug.layer_replay.runner import run_observer_replay
from tico.quantization.recipes.debug.layer_replay.study import run_layer_replay
from tico.quantization.recipes.extensions import load_recipe_extensions
from tico.quantization.recipes.runner import QuantizationRunner
from tico.quantization.wrapq.utils.version import has_transformers_for
from transformers import BatchEncoding

from test.quantization.recipes.debug.test_observer_replay import _TextRows

_CONFIGS = Path(__file__).resolve().parents[4] / "tico/quantization/examples/configs"


class _Tokenizer:
    def __call__(self, text, **kwargs):
        ids = torch.arange(64).add(sum(map(ord, text))).remainder(120) + 4
        return BatchEncoding({"input_ids": ids.unsqueeze(0)})


class TestGemma4TextAdapter(unittest.TestCase):
    def setUp(self):
        registry = patch.dict(adapters._ADAPTERS)
        registry.start()
        self.addCleanup(registry.stop)
        adapters._ADAPTERS.pop("gemma4_text", None)

    def test_explicit_selection(self):
        cfg = load_recipe_config(_CONFIGS / "laghu_replay_w0.yaml")
        default = adapters.get_adapter("gemma4")
        with self.assertRaisesRegex(KeyError, "gemma4_text"):
            adapters.resolve_adapter(cfg)
        load_recipe_extensions(cfg)
        load_recipe_extensions(cfg)
        self.assertIsInstance(adapters.resolve_adapter(cfg), Gemma4TextAdapter)
        self.assertIs(adapters.get_adapter("gemma4"), default)
        cfg["model"]["family"] = "llama"
        with self.assertRaisesRegex(ValueError, "serves family"):
            adapters.resolve_adapter(cfg)

    def test_rejects_multimodal_inputs_and_export(self):
        adapter = Gemma4TextAdapter()
        cfg = load_recipe_config(_CONFIGS / "laghu_replay_final.yaml")
        ctx = RecipeContext(cfg=cfg, adapter=adapter)
        cfg["calibration"]["datasets"][0]["dataset"] = "vqav2"
        with self.assertRaisesRegex(ValueError, "text calibration dataset"):
            adapter.build_calibration_inputs(ctx)
        cfg["evaluation"]["selected_tasks"] = ["vqa"]
        with self.assertRaisesRegex(ValueError, "Unsupported evaluation target"):
            adapter.validate_evaluation_config(cfg)
        cfg["export"]["artifacts"] = ["circle_per_layer"]
        with self.assertRaisesRegex(ValueError, "checkpoint export only"):
            adapter.export(ctx)

    @unittest.skipUnless(has_transformers_for("gemma4"), "Requires Gemma 4")
    def test_weight_replay_search_and_rebuild(self):
        import json

        from tico.quantization.recipes.debug.weight_replay import run_weight_replay

        rows = _TextRows({"text": f"= Article {i} ="} for i in range(12))
        with (
            tempfile.TemporaryDirectory() as tmp,
            isolated_rng(),
            patch(
                "tico.quantization.evaluation.vlm_eval_utils.load_dataset",
                return_value=rows,
            ),
            patch(
                "transformers.AutoTokenizer.from_pretrained", return_value=_Tokenizer()
            ),
            patch(
                "transformers.AutoModelForCausalLM.from_pretrained",
                side_effect=lambda *a, **kw: gemma_model(),
            ),
        ):
            root = Path(tmp)
            for name in ("laghu", "udgam"):
                recipe = _CONFIGS / f"{name}_weight_replay.yaml"
                output = root / name

                def config(*overrides):
                    cfg = load_recipe_config(recipe, overrides)
                    cfg["runtime"].update(show_progress=False, print_config=False)
                    cfg["calibration"]["seq_len"] = 16
                    cfg["calibration"]["datasets"][0]["n_samples"] = 10
                    cfg["pipeline"][0]["weight_bits_overrides"] = {
                        "model.layers.0.self_attn.q_proj": 8
                    }
                    return cfg

                cfg = config()
                run_weight_replay(cfg, output)
                self.assertNotIn("checkpoint", cfg["pipeline"][0])
                with self.assertRaises(FileExistsError):
                    run_weight_replay(cfg, output)
                study = json.loads((output / "study.json").read_text())
                base = torch.load(output / "w0.pt", weights_only=True)
                self.assertEqual(study["w0"], base["id"])
                self.assertEqual(
                    set(study["modules"]),
                    set(base["quantizers"]) - {"model.layers.0.self_attn.q_proj"},
                )
                self.assertEqual(
                    base["quantizers"]["model.layers.0.self_attn.q_proj"][
                        "maxq"
                    ].item(),
                    255,
                )
                for path, row in study["modules"].items():
                    self.assertEqual(base["quantizers"][path]["maxq"].item(), 15)
                    self.assertEqual((row["fit_samples"], row["score_samples"]), (2, 8))
                    self.assertEqual(len(row["candidates"]), 6)
                selected = (output / "selected.json").read_text()
                cfg = config(f"pipeline.0.weight_replay={selected}")
                ctx = QuantizationRunner().run(cfg)
                rebuilt = ctx.require_model()
                for key, value in rebuilt.state_dict().items():
                    self.assertTrue(torch.equal(value, base["state_dict"][key]), key)
                for key, q in rebuilt.quantizers.items():
                    for field in ("maxq", "scale", "zero"):
                        self.assertTrue(
                            torch.equal(
                                getattr(q, field), base["quantizers"][key][field]
                            ),
                            key,
                        )
                selected_map = cfg["pipeline"][0]["weight_replay"]["selected"]
                selected_map.pop(next(iter(selected_map)))
                with self.assertRaisesRegex(ValueError, "match all"):
                    QuantizationRunner().run(cfg)
                cfg = config()
                cfg["calibration"]["datasets"][0]["n_samples"] = 8
                with self.assertRaisesRegex(ValueError, "fit batch"):
                    QuantizationRunner().run(cfg)

    @unittest.skipUnless(has_transformers_for("gemma4"), "Requires Gemma 4")
    def test_laghu_replay_presets(self):
        rows = _TextRows({"text": f"= Article {i} ="} for i in range(12))
        with (
            tempfile.TemporaryDirectory() as tmp,
            isolated_rng(),
            patch(
                "tico.quantization.evaluation.vlm_eval_utils.load_dataset",
                return_value=rows,
            ),
            patch(
                "transformers.AutoTokenizer.from_pretrained", return_value=_Tokenizer()
            ) as tokenizer,
            patch(
                "transformers.AutoModelForCausalLM.from_pretrained",
                side_effect=lambda *a, **kw: gemma_model(),
            ) as model,
        ):
            root = Path(tmp)

            def recipe(step, *overrides):
                cfg = load_recipe_config(
                    _CONFIGS / f"laghu_replay_{step}.yaml", overrides
                )
                cfg["runtime"].update(show_progress=False, print_config=False)
                cfg["pipeline"][0]["checkpoint"]["path"] = str(root / "w0.pt")
                cfg["calibration"]["seq_len"] = 16
                cfg["calibration"]["datasets"][0]["n_samples"] = 2
                if "observer_replay" in cfg:
                    replay = cfg["observer_replay"]
                    replay["target"]["layers"] = [0, 1]
                    replay["cache"]["path"] = str(root / "calib")
                    cfg["evaluation"]["max_seq_len"] = 16
                return cfg

            w0 = recipe("w0")
            QuantizationRunner().run(w0)
            for loader in (model, tokenizer):
                self.assertEqual(
                    loader.call_args.kwargs["revision"], w0["model"]["revision"]
                )
            observer = recipe("observer")
            observer["evaluation"]["ppl"].update(stride=4, max_seq_len=12)
            observer["evaluation"]["cached_nll"].update(prefix_tokens=4)
            capture = run_observer_replay(observer, root / "observers")
            self.assertGreater(capture["groups"][0]["forwards"], 0)
            self.assertEqual(len(capture["identity"]["sites"]), 2)

            layer = recipe("layer")
            layer["layer_replay"].update(
                selection=dict(count=1, length=8),
                development=dict(count=1, length=16),
                representatives=2,
                gradient_scoring=dict(max_bytes=1 << 20, probes=0),
            )
            layer["observer_replay"]["verify_full_ptq"] = ["mx8"]
            study = run_layer_replay(layer, root / "validate")
            self.assertEqual(study["identity"]["w0"], capture["identity"]["w0"])
            self.assertEqual(study["gradient_capture"]["backwards"], 1)
            self.assertEqual(study["groups"][0]["forwards"], 0)
            self.assertEqual(
                study["results"]["mx8"]["full_ptq"]["verification"], "exact"
            )
            self.assertEqual(
                study["results"]["mx8"]["development"]["scored_tokens"], 15
            )

            stage = (root / "validate" / "mx8.yaml").read_text()
            final = recipe("final", f"pipeline.1={stage}")
            final["export"]["output_dir"] = tmp
            final["evaluation"]["max_seq_len"] = 16
            final["evaluation"]["ppl"].update(stride=4, max_seq_len=12)
            ctx = QuantizationRunner().run(final)
            self.assertGreater(ctx.artifacts["ppl"], 0)
            self.assertTrue((root / "quantized_model.pt").is_file())
