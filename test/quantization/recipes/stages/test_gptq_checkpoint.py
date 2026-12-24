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

"""Download-free real Gemma4 GPTQ -> PTQ, including a fresh interpreter."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from test.quantization.recipes.optional_dependency_stubs import (
    install_optional_dependency_stubs,
)
from test.quantization.wrapq.wrappers.gemma4.test_quant_for_conditional_generation import (
    _make_vision_config,
)
from test.quantization.wrapq.wrappers.gemma4.test_quant_text_model import (
    _has_gemma4,
    _make_text_config,
)

install_optional_dependency_stubs()

from tico.quantization.recipes.adapters.gemma4 import (
    fuse_gemma4_ple_embedding_scale,
    Gemma4Adapter,
)
from tico.quantization.recipes.context import RecipeContext
from tico.quantization.recipes.stages.gptq import GPTQStage
from tico.quantization.recipes.stages.ptq import PTQStage
from tico.quantization.wrapq.wrappers.nn.quant_linear import QuantLinear


def _context():
    from transformers.models.gemma4.configuration_gemma4 import Gemma4Config
    from transformers.models.gemma4.modeling_gemma4 import (
        Gemma4ForConditionalGeneration,
    )

    preset = (
        Path(__file__).resolve().parents[4]
        / "tico/quantization/examples/configs/gemma4_quantize_ple8.yaml"
    )
    cfg = yaml.safe_load(preset.read_text())
    cfg["model"]["name_or_path"] = "tiny"
    cfg["runtime"] = {"show_progress": False}
    cfg["calibration"] = {
        "dataset": "wikitext2",
        "n_samples": 1,
        "seq_len": 16,
        "decode_steps": 2,
    }
    cfg["model_args"] = {"text": {"max_seq": 16}, "vision": {"num_visual_tokens": 4}}
    gptq, ptq = cfg["pipeline"]
    gptq.update(mse=None, show_progress=False, verbose=False)
    ptq.update(print_model=False, print_overrides=False)
    ptq["raw_overrides"] = {
        "model.language_model.layers.0.mlp.down_proj.act_in": {
            "kind": "affine",
            "dtype": "int16",
            "observer": "dataset_mse",
            "num_grid": 4,
        }
    }
    text = _make_text_config(
        hidden_size_per_layer_input=8,
        vocab_size_per_layer_input=128,
        num_kv_shared_layers=1,
        max_position_embeddings=16,
    )
    config = Gemma4Config.from_dict(
        dict(
            text_config=text,
            vision_config=_make_vision_config(),
            audio_config=None,
            image_token_id=128,
            video_token_id=129,
            audio_token_id=130,
        )
    )
    model = Gemma4ForConditionalGeneration(config).eval()
    adapter = Gemma4Adapter()
    adapter._disable_cache(model)
    x = torch.arange(3, 15).view(1, -1)
    ctx = RecipeContext(
        cfg,
        adapter,
        model=model,
        calibration_inputs=[dict(input_ids=x, attention_mask=torch.ones_like(x))],
    )
    ctx.artifacts["gemma4_ple_scale_fused_modules"] = fuse_gemma4_ple_embedding_scale(
        model
    )
    from tico.quantization.wrapq.wrappers.gemma4.vision_compaction import (
        install_gemma4_compact_vision,
    )

    with torch.no_grad():
        model.model.vision_tower.std_bias.zero_()
        model.model.vision_tower.std_scale.fill_(1)
    install_gemma4_compact_vision(model)
    ids = x.clone()
    ids[:, :4] = 128
    coords = torch.arange(16)
    ctx.calibration_inputs.append(
        dict(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            pixel_values=torch.linspace(0, 1, 16 * 48).view(1, 16, 48),
            image_position_ids=torch.stack((coords % 4, coords // 4), dim=-1).unsqueeze(
                0
            ),
        )
    )
    return ctx


def _snapshot(ctx):
    model = ctx.require_model()
    result = {
        "weights": dict(model.state_dict()),
        "grids": {
            name: (q.maxq, q.perchannel, q.scale, q.zero)
            for name, q in model.quantizers.items()
        },
    }
    calibrate = ctx.adapter.calibrate_prepared_model

    def record(context, prepared, stage):
        result["imported"] = _locked(prepared)
        report = calibrate(context, prepared, stage)
        result["passes"] = report.runtime_passes
        return report

    with patch.object(ctx.adapter, "calibrate_prepared_model", side_effect=record):
        PTQStage().run(ctx, ctx.cfg["pipeline"][1])
    result["locked"] = _locked(ctx.model)
    batch = ctx.calibration_inputs[0]
    with torch.no_grad():
        logits = ctx.model(**batch).logits
        result["logits"] = logits
        result["nll"] = torch.nn.functional.cross_entropy(
            logits[:, :-1].flatten(0, 1),
            batch["input_ids"][:, 1:].flatten(),
            reduction="sum",
        )
    return result


def _locked(model):
    return {
        module.fp_name: (
            grid.scale.clone(),
            grid.zero_point.clone(),
            grid.locked,
            grid.provenance == "imported",
        )
        for module in model.modules()
        if isinstance(module, QuantLinear)
        and (grid := module.obs_weight.frozen_state) is not None
        and grid.locked
    }


def _restore(path):
    ctx = _context()
    ctx.cfg["calibration"]["n_samples"] = 2
    stage = {"name": "GPTQ", "checkpoint": {"mode": "load", "path": str(path)}}
    ctx.cfg["pipeline"][0] = stage
    with (
        patch(
            "tico.quantization.recipes.stages.gptq.prepare", side_effect=AssertionError
        ),
        patch(
            "tico.quantization.recipes.stages.gptq.convert", side_effect=AssertionError
        ),
        patch.object(GPTQStage, "_resolve_sensitivity", side_effect=AssertionError),
        patch.object(ctx.adapter, "forward_calibration", side_effect=AssertionError),
    ):
        GPTQStage().run(ctx, stage)
    return ctx


@unittest.skipUnless(_has_gemma4(), "Gemma4 requires compatible transformers")
class TestGPTQCheckpointStage(unittest.TestCase):
    def test_real_gemma4_mixed_grids_and_logits_in_fresh_process(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            torch.random.fork_rng(devices=[]),
        ):
            path = Path(directory) / "weights.pt"
            torch.manual_seed(12)
            ctx = _context()
            stage = ctx.cfg["pipeline"][0]
            stage["checkpoint"] = {"mode": "save", "path": str(path)}
            GPTQStage().run(ctx, stage)
            direct = _snapshot(ctx)
            self.assertEqual(
                {int(row[0]) for row in direct["grids"].values()}, {15, 255}
            )
            self.assertEqual(direct["locked"].keys(), direct["grids"].keys())
            self.assertEqual(direct["passes"], 2)
            self.assertTrue(all(row[-1] for row in direct["locked"].values()))
            torch.testing.assert_close(
                direct["imported"], direct["locked"], atol=0, rtol=0
            )
            self.assertTrue(torch.isfinite(direct["nll"]))
            output = path.with_suffix(".result")
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "test.quantization.recipes.stages.test_gptq_checkpoint",
                    str(path),
                    str(output),
                ],
                check=True,
                cwd=Path(__file__).resolve().parents[4],
            )
            restored = torch.load(output, weights_only=True, map_location="cpu")
            self.assertEqual(
                restored.pop("checkpoint_id"), ctx.artifacts["gptq_checkpoint"]["id"]
            )
            torch.testing.assert_close(restored, direct, rtol=0, atol=0)
            loaded = _restore(path)
            self.assertEqual(
                loaded.artifacts["gptq_checkpoint"]["gptq_calibration"]["datasets"][0][
                    "n_samples"
                ],
                1,
            )
            loaded.cfg["pipeline"][1]["reuse_gptq_qparams"] = False
            self.assertFalse(_snapshot(loaded)["locked"])


if __name__ == "__main__":
    torch.manual_seed(99)
    context = _restore(Path(sys.argv[1]))
    snapshot = _snapshot(context)
    snapshot["checkpoint_id"] = context.artifacts["gptq_checkpoint"]["id"]
    torch.save(snapshot, sys.argv[2])
