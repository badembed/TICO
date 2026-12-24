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

"""Opt-in CPU integration of Gemma4 replay with a pinned tiny HF checkpoint."""

import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


def _model_path() -> str:
    local = os.environ.get("GEMMA4_REPLAY_PATH")
    if local:
        directory = Path(local).expanduser().resolve(strict=True)
        if not directory.is_dir():
            raise NotADirectoryError(directory)
        return str(directory)

    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id="tiny-random/gemma-4-e",
        revision="9a7c1e443a09488bf1a8d5fb031b213791875368",
        allow_patterns=[
            "config.json",
            "generation_config.json",
            "model.safetensors",
            "processor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
        ],
    )


def _synthetic_datasets():
    """Replace only remote data access. Keep real adapters and HF preprocessing."""
    from datasets import Dataset
    from PIL import Image

    return {
        ("lmms-lab/VQAv2-FewShot", "train"): Dataset.from_dict(
            {
                "image": [Image.linear_gradient("L").convert("RGB")],
                "question": ["What is shown?"],
            }
        ),
        ("Salesforce/wikitext", "train"): Dataset.from_dict(
            {"text": ["A small wooden boat sailed across the lake before sunrise."]}
        ),
        ("Salesforce/wikitext", "validation"): Dataset.from_dict(
            {
                "text": [
                    "= Garden =",
                    "Two robins perched on the fence while the gardener planted a row of beans.",
                    "= Railway =",
                    "The last train to the coast leaves the station at eight every weekday evening.",
                ]
            }
        ),
    }


def _observer_options(root: Path):
    cache = dict(
        storage="disk", mode="save", path=str(root / "calib"), max_bytes=1 << 20
    )
    candidates = [
        dict(
            name="minmax",
            spec=dict(kind="affine", dtype="int16", observer="minmax"),
        ),
        dict(
            name="octav",
            spec=dict(kind="affine", dtype="int16", observer="mse_octav"),
        ),
        dict(
            name="mx8",
            spec=dict(kind="mx", elem_format="int8", axis=-1, round="nearest"),
        ),
    ]
    return dict(
        target=dict(
            component="text",
            layers=[0, 1, 2, 3],
            modules=["mlp.down_proj"],
            observers=["act_in"],
        ),
        candidates=candidates,
        cache=cache,
        max_windows=1,
        verify_full_ptq=["mx8"],
    )


@unittest.skipUnless(
    os.environ.get("RUN_INTERNAL_TESTS") == "1",
    "Requires tiny-random/gemma-4-e or GEMMA4_REPLAY_PATH. Use --include-internal.",
)
class TestGemma4ReplaySmoke(unittest.TestCase):
    def test_checkpoint_observer_and_layer_replay(self):
        import torch
        from tico.quantization.recipes.debug.layer_replay.evaluation import isolated_rng
        from tico.quantization.recipes.debug.layer_replay.runner import (
            run_observer_replay,
        )
        from tico.quantization.recipes.debug.layer_replay.study import run_layer_replay

        model_path = _model_path()
        print("Gemma4 replay smoke test on CPU. All dataset rows are synthetic.")
        datasets = _synthetic_datasets()
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        with (
            tempfile.TemporaryDirectory() as directory,
            isolated_rng(),
            patch(
                "tico.quantization.evaluation.vlm_eval_utils.load_dataset",
                side_effect=lambda path, split, **kw: datasets[path, split],
            ),
        ):
            root = Path(directory)
            cfg, w0 = self._save_checkpoint(model_path, root)
            replay = cfg["observer_replay"] = _observer_options(root)
            ppl = dict(dataset="wikitext2", split="validation", mode="raw")
            cfg["evaluation"] = dict(
                enabled=True,
                selected_tasks=["ppl", "cached_nll"],
                max_seq_len=16,
                ppl=dict(ppl, stride=8),
                cached_nll=dict(ppl, prefix_tokens=4, target_tokens=3, n_chunks=1),
            )
            observer = run_observer_replay(cfg, root / "observers")
            self.assertEqual(observer["status"], "complete")
            self.assertEqual(observer["identity"]["w0"], w0)
            # Two samples, each with one prefill and one decode per layer.
            self.assertEqual(list(observer["events_by_site"].values()), [4] * 4)
            rows = {row["name"]: row for row in observer["results"]}
            self.assertEqual(rows["mx8"]["verification"], "exact")
            self.assertGreater(rows["mx8"]["metrics"]["ppl"]["scored_tokens"], 0)
            self.assertEqual(rows["mx8"]["metrics"]["cached_nll"]["scored_tokens"], 3)

            # Restore the disk cache for independent full-PTQ comparisons.
            replay["cache"]["mode"] = "load"
            replay.pop("max_windows")
            replay["verify_full_ptq"] = [c["name"] for c in replay["candidates"]]
            cfg["evaluation"] = dict(
                enabled=True, selected_tasks=["ppl"], max_seq_len=16, ppl=ppl
            )
            study = cfg["layer_replay"] = dict(
                mode="validate",
                seed=17,
                representatives=4,
                shortlist=3,
                selection=dict(count=1, length=8),
                development=dict(count=1, length=16),
                max_bytes=1 << 20,
                fp_max_bytes=16 << 20,
                gradient_scoring=dict(max_bytes=1 << 20, probes=1),
            )
            validation = run_layer_replay(cfg, root / "validation")
            self.assertEqual(validation["status"], "complete")
            self.assertEqual(validation["groups"][0]["forwards"], 0)
            self.assertEqual(validation["gradient_capture"]["backwards"], 2)
            self.assertEqual(validation["quant_events"], 4)
            for name in replay["verify_full_ptq"]:
                with self.subTest(candidate=name):
                    row = validation["results"][name]
                    self.assertEqual(row["full_ptq"]["verification"], "exact")
                    self.assertEqual(row["sites"], rows[name]["sites"])
                    self.assertTrue(
                        math.isfinite(row["gradient"]["scores"]["seq_grad2"])
                    )
                    self.assertTrue(math.isfinite(row["selection"]["kl"]))
                    print(f"{name}: exact replay and full PTQ parity")

            study["mode"] = "cascade"
            replay["verify_full_ptq"] = []
            cascade = run_layer_replay(cfg, root / "cascade")
            self.assertEqual(cascade["status"], "complete")
            self.assertTrue(cascade["finalists"])
            self.assertEqual(cascade["finalists"], validation["finalists"])
            for name in cascade["finalists"]:
                self.assertEqual(
                    cascade["results"][name]["development"]["documents"],
                    validation["results"][name]["development"]["documents"],
                )

    def _save_checkpoint(self, model_path: str, root: Path):
        """Run the mixed W4/W8 recipe once and switch the pipeline to W0 load."""
        from tico.quantization.recipes.config import load_recipe_config
        from tico.quantization.recipes.runner import QuantizationRunner

        preset = (
            Path(__file__).resolve().parents[4]
            / "tico/quantization/examples/configs/gemma4_quantize_ple8.yaml"
        )
        cfg = load_recipe_config(preset)
        cfg["model"].update(name_or_path=model_path, trust_remote_code=False)
        cfg["runtime"].update(
            device="cpu", dtype="float32", show_progress=False, print_config=False
        )
        cfg["calibration"] = dict(
            datasets=[
                dict(dataset=d, split="train", n_samples=1)
                for d in ("wikitext2", "vqav2")
            ],
            image_width=96,
            image_height=96,
            seq_len=64,
            decode_steps=1,
        )
        cfg["model_args"] = dict(
            vision=dict(num_visual_tokens=4), text=dict(max_seq=64)
        )
        cfg["export"] = dict(enabled=False)
        cfg["evaluation"] = dict(enabled=False)
        gptq, ptq = cfg["pipeline"]
        checkpoint = str(root / "w0.pt")
        gptq.update(
            mse=None,
            verbose=False,
            show_progress=False,
            checkpoint=dict(mode="save", path=checkpoint),
        )
        ptq.update(print_overrides=False, print_model=False)
        cfg["pipeline"] = [gptq]
        ctx = QuantizationRunner().run(cfg)
        w0 = ctx.artifacts["gptq_checkpoint"]["id"]
        self.assertEqual(
            {q.maxq.item() for q in ctx.model.quantizers.values()}, {15, 255}
        )
        self.assertEqual(len(ctx.calibration_inputs), 2)
        self.assertIn("pixel_values", ctx.calibration_inputs[1])

        cfg["pipeline"] = [
            dict(name="gptq", checkpoint=dict(mode="load", path=checkpoint)),
            ptq,
        ]
        return cfg, w0
