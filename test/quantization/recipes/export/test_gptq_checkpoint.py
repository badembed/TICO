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

"""Storage and failure boundaries of intermediate GPTQ state."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from tico.quantization.algorithm.gptq.quant import Quantizer
from tico.quantization.config.gemma4_gptq import Gemma4GPTQConfig
from tico.quantization.recipes.context import RecipeContext
from tico.quantization.recipes.export.gptq_checkpoint import (
    checkpoint_provenance,
    load_gptq_checkpoint,
    save_gptq_checkpoint,
    verify_native_source,
)


class _Adapter:
    family = "test"

    def gptq_checkpoint_contract(self, ctx):
        return {"architecture": {"width": 4}, "ple_fusion": ctx.cfg.get("fusion", True)}


class TestGPTQCheckpointIO(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "w0.pt"
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(17)
        layers = [torch.nn.Linear(4, 4) for _ in range(3)]
        layers[2].weight = layers[0].weight
        model = torch.nn.Sequential(*layers)
        self.ctx = RecipeContext(
            {"model": {"name_or_path": "tiny", "hf_token": "never-save-this"}},
            _Adapter(),
            model=model,
        )
        self.ctx.model.quantizers = {}
        for index, bits in enumerate((4, 8)):
            q = Quantizer()
            q.configure(bits, perchannel=True, sym=False)
            q.find_params(model[index].weight, weight=True)
            self.ctx.model.quantizers[str(index)] = q
        self.config = Gemma4GPTQConfig(weight_bits=4, weight_bits_overrides={"1": 8})
        self.save()
        del self.ctx.model.quantizers

    def save(self):
        save_gptq_checkpoint(
            self.ctx, self.path, self.config, {"seed": 17, "datasets": []}
        )

    def read(self):
        return torch.load(self.path, weights_only=True, map_location="cpu")

    def test_tied_parameters_and_metadata(self):
        data = self.read()
        self.assertNotIn(b"never-save-this", self.path.read_bytes())
        model = self.ctx.model
        param = model[0].weight
        with torch.no_grad():
            param.zero_()
        load_gptq_checkpoint(self.ctx, self.path)
        self.assertIs(param, model[0].weight)
        self.assertIs(param, model[2].weight)
        torch.testing.assert_close(
            model.state_dict(), data["state_dict"], atol=0, rtol=0
        )
        for name, grid in model.quantizers.items():
            torch.testing.assert_close(
                vars(grid), data["quantizers"][name], atol=0, rtol=0
            )

    def test_corruption_rejected_before_copy(self):
        model = self.ctx.model
        original = self.read()
        with torch.no_grad():
            model[0].weight.zero_()
        for message, change in (
            ("version", lambda d: d.update(version=2)),
            ("kind", lambda d: d.update(kind="ptq")),
            ("groupsize", lambda d: d["gptq"].update(groupsize=32)),
            ("keys", lambda d: d["state_dict"].pop("1.bias")),
            (
                "aliases",
                lambda d: d["state_dict"].update(
                    {"2.weight": d["state_dict"]["2.weight"].clone()}
                ),
            ),
            (
                "dtype",
                lambda d: d["state_dict"].update(
                    {"1.bias": torch.ones(4, dtype=torch.float64)}
                ),
            ),
            ("shape", lambda d: d["state_dict"].update({"1.bias": torch.ones(3)})),
            ("content", lambda d: d["state_dict"]["1.bias"].add_(1)),
            ("incomplete", lambda d: d["quantizers"].clear()),
            ("incomplete", lambda d: d["quantizers"].pop("0")),
            (
                "owner",
                lambda d: [
                    d[k].update({"unknown": d[k].pop("1")})
                    for k in ("modules", "quantizers")
                ],
            ),
            ("scale", lambda d: d["quantizers"]["0"]["scale"].zero_()),
            ("scale", lambda d: d["quantizers"]["0"]["scale"].fill_(float("nan"))),
            ("zero", lambda d: d["quantizers"]["0"]["zero"].fill_(16)),
            ("zero", lambda d: d["quantizers"]["1"]["zero"].fill_(1.5)),
            ("unsigned", lambda d: d["quantizers"]["0"].update(maxq=torch.tensor(7))),
        ):
            with self.subTest(message=message):
                torch.save(original, self.path)
                data = self.read()
                change(data)
                torch.save(data, self.path)
                with self.assertRaisesRegex(ValueError, message):
                    load_gptq_checkpoint(self.ctx, self.path)
                self.assertEqual(model[0].weight.count_nonzero(), 0)
                self.assertFalse(hasattr(model, "quantizers"))
        self.path.write_bytes(b"bad checkpoint")
        with self.assertRaisesRegex(RuntimeError, "mmap|zip"):
            load_gptq_checkpoint(self.ctx, self.path)

    def test_legacy_checkpoint_only_blocks_native_reference(self):
        self.ctx.artifacts["gptq_preflight"] = checkpoint_provenance(self.path)
        with self.assertRaisesRegex(ValueError, "no native source digest"):
            verify_native_source(self.ctx)
        load_gptq_checkpoint(self.ctx, self.path)
        self.assertEqual(set(self.ctx.model.quantizers), {"0", "1"})

    def test_checkpoint_replaced_after_preflight(self):
        self.ctx.artifacts["gptq_preflight"] = {"id": "another checkpoint"}
        with self.assertRaisesRegex(ValueError, "changed after dataset preflight"):
            load_gptq_checkpoint(self.ctx, self.path)
        self.assertFalse(hasattr(self.ctx.model, "quantizers"))

    def test_incompatible_model_or_ple(self):
        for change in ({"fusion": False}, {"model": {"name_or_path": "other"}}):
            with (
                patch.dict(self.ctx.cfg, change),
                self.assertRaisesRegex(ValueError, "preprocessing mismatch"),
            ):
                load_gptq_checkpoint(self.ctx, self.path)

    def test_atomic_write_failure(self):
        load_gptq_checkpoint(self.ctx, self.path)
        previous = self.path.read_bytes()
        with (
            patch("torch.save", side_effect=OSError("disk full")),
            self.assertRaisesRegex(OSError, "disk full"),
        ):
            self.save()
        self.assertEqual(previous, self.path.read_bytes())
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
