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

"""Observer selection, CALIB recording and local replay on synthetic CPU inputs."""

import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import yaml
from tico.quantization import calibrate, convert, prepare
from tico.quantization.config import affine, PTQConfig
from tico.quantization.recipes.debug.layer_replay.cache import (
    CalibrationCache,
    input_id,
)
from tico.quantization.recipes.debug.layer_replay.evaluation import observer_record
from tico.quantization.recipes.debug.layer_replay.observers import (
    installed,
    replay_linear,
    validate_sites,
)
from tico.quantization.recipes.debug.layer_replay.runner import (
    run_observer_replay,
    validate_config,
)
from tico.quantization.recipes.qparams import inject_gptq_qparams
from tico.quantization.recipes.utils import quant_spec_from_config
from tico.quantization.wrapq.dtypes import DType

from test.quantization.recipes.stages import (
    test_gptq_checkpoint as fixture,
    test_ptq_qparam_handoff as handoff,
)


def _candidates():
    return [
        {"name": name, "spec": {"kind": "affine", "dtype": "int16", "observer": name}}
        for name in ("minmax", "mse", "dataset_mse", "mse_octav", "mse_matmul")
    ] + [
        {
            "name": "mx8",
            "spec": {
                "kind": "mx",
                "elem_format": "int8",
                "axis": -1,
                "round": "nearest",
            },
        }
    ]


def _options():
    return dict(
        target=dict(
            component="text",
            layers=[0, 1],
            modules=["mlp.down_proj"],
            observers=["act_in"],
        ),
        candidates=_candidates(),
        cache=dict(storage="cpu", max_bytes=32768),
        max_windows=2,
    )


class TestObserverReplayCapture(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(3)
        self.layer = torch.nn.Linear(3, 2)
        self.inputs = [{"input_ids": torch.ones(1, 2, dtype=torch.long)}]
        self.ctx = SimpleNamespace(adapter=self, calibration_inputs=self.inputs)
        self.owners = {
            "site": SimpleNamespace(
                module=self.layer,
                register_forward_pre_hook=self.layer.register_forward_pre_hook,
            )
        }
        self.options = dict(storage="cpu", max_bytes=256)

    def calibrate_prepared_model(self, ctx, model, stage, on_forward):
        for index in range(2):
            on_forward(index, 0, None)
            x = torch.ones(1, 2, 3)
            model(x)
            x.add_(2)
            model(x)
            on_forward(index, 0, 0)
            model(x[:, :1])
        return SimpleNamespace(runtime_passes=2)

    def test_order_passes_owned_storage_and_kwargs(self):
        cache = CalibrationCache(self.owners, self.inputs, 1, self.options, {})
        self.assertEqual(cache.collect(self.ctx, self.layer, {}), 2)
        self.assertEqual(cache.forward_count, 4)
        self.assertEqual([event["call"] for event in cache.events], [0, 1, 0])
        self.assertEqual(cache.used, 60)
        self.assertEqual([float(x.mean()) for x in cache.inputs("site")], [1, 3, 3])
        self.assertFalse(self.layer._forward_pre_hooks)
        cache.mark(2, 0, None)
        cache.capture("site", (), {"x": torch.zeros(2, 3)})
        self.assertEqual(len(cache.events), 3)
        other = CalibrationCache(self.owners, self.inputs, 1, self.options, {})
        other.mark(0, 0, None)
        other.capture("site", (), {"x": torch.ones(2, 3)})
        self.assertEqual(other.used, 24)

    def test_incomplete_overflow_and_registration_cleanup(self):
        with self.assertRaisesRegex(ValueError, "36 bytes"):
            CalibrationCache(
                self.owners, self.inputs, 1, dict(self.options, max_bytes=35), {}
            )
        cache = CalibrationCache(
            self.owners, self.inputs, 1, dict(self.options, max_bytes=36), {}
        )
        with self.assertRaisesRegex(ValueError, "48 bytes"):
            cache.collect(self.ctx, self.layer, {})
        self.assertFalse(self.layer._forward_pre_hooks)
        cache = CalibrationCache(self.owners, self.inputs, 1, self.options, {})
        cache.mark(0, 0, None)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            cache.mark(0, 0, 0)

        def boom(*a, **kw):
            raise RuntimeError("registration")

        self.owners["broken"] = SimpleNamespace(
            module=self.layer, register_forward_pre_hook=boom
        )
        with self.assertRaisesRegex(RuntimeError, "registration"):
            CalibrationCache(self.owners, self.inputs, 1, self.options, {}).collect(
                self.ctx, self.layer, {}
            )
        self.assertFalse(self.layer._forward_pre_hooks)


class TestObserverReplayParity(unittest.TestCase):
    def test_real_linear_grid_uneven_batches_and_observation_boundary(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1)
            for bits in (4, 8):
                source, q = handoff.TestPTQQParamHandoff._quantized_model(bits)
                del source.quantizers
                batches = [torch.randn(3, 2), torch.randn(1, 2)]

                def full(spec):
                    config = PTQConfig(weight=affine(DType.uint(bits)))
                    override = quant_spec_from_config(spec)
                    assert override is not None
                    config.set_override("0.act_in", override)
                    model = prepare(source, config, inplace=False)
                    inject_gptq_qparams(model, {"0": q})
                    owner = model[0].wrapped
                    captured = []
                    hook = owner.register_forward_pre_hook(
                        lambda m, args: captured.append(args[0].clone())
                    )
                    with patch.object(owner, "_fq", wraps=owner._fq) as fq:
                        calibrate(
                            model,
                            data_factory=lambda: iter(batches),
                            forward_fn=lambda m, x: m(x),
                        )
                    hook.remove()
                    observed = [
                        c.args[0]
                        for c in fq.call_args_list
                        if c.args[1] is owner.obs_act_in
                    ]
                    torch.testing.assert_close(captured, observed, rtol=0, atol=0)
                    return convert(model)[0].wrapped, captured

                baseline, xs = full(_candidates()[0]["spec"])
                for candidate in (_candidates()[0], _candidates()[2]):
                    direct, events = full(candidate["spec"])
                    actual = replay_linear(baseline, direct.qcfg, lambda: iter(xs))
                    self.assertEqual(
                        observer_record(actual.observer),
                        observer_record(direct.obs_act_in),
                    )
                    torch.testing.assert_close(
                        events, xs * actual.passes, rtol=0, atol=0
                    )


class TestObserverReplayIsolation(unittest.TestCase):
    def test_rollback_after_partial_install_and_body_exception(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(13)
            model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))
            prepared = prepare(model, PTQConfig())
            prepared(torch.ones(2, 2))
            model = convert(prepared)
            owners = {m.wrapped.obs_act_in.config_path: m.wrapped for m in model}
            original = [
                (m.obs_act_in, m.qcfg, m.module.weight) for m in owners.values()
            ]
            changes = {
                k: SimpleNamespace(
                    observer=deepcopy(m.obs_act_in), config=deepcopy(m.qcfg)
                )
                for k, m in owners.items()
            }
            with self.assertRaisesRegex(RuntimeError, "evaluation"):
                with installed(model, owners, changes):
                    with self.assertRaisesRegex(RuntimeError, "Overlapping"):
                        with installed(model, owners, changes):
                            self.fail()
                    raise RuntimeError("evaluation")
            last = list(changes.values())[-1]

            def fail(module, name, value):
                if value is last.observer:
                    raise ValueError("partial installation")

            with torch.nn.modules.module.register_module_module_registration_hook(fail):
                with self.assertRaisesRegex(ValueError, "partial installation"):
                    with installed(model, owners, changes):
                        self.fail()
            for owner, saved in zip(owners.values(), original):
                self.assertIs(owner.obs_act_in, saved[0])
                self.assertIs(owner.qcfg, saved[1])
                self.assertIs(owner.module.weight, saved[2])
            model[1].wrapped.obs_act_in = model[0].wrapped.obs_act_in
            with self.assertRaisesRegex(ValueError, "shared|Shared"):
                validate_sites(model, owners)

    def test_invalid_targets_and_policies(self):
        recipe = dict(
            pipeline=[
                dict(name="gptq", checkpoint=dict(mode="load")),
                dict(name="ptq"),
            ],
            evaluation=dict(enabled=True, selected_tasks=["ppl"]),
            observer_replay=_options(),
        )
        for key, value in (
            ("modules", ["mlp.mul"]),
            ("observers", ["weight"]),
            ("layers", "all"),
            ("layers", [1, 1]),
        ):
            cfg = deepcopy(recipe)
            cfg["observer_replay"]["target"][key] = value
            with self.assertRaisesRegex(ValueError, "mlp.down_proj.act_in"):
                validate_config(cfg)
        for spec in (
            dict(kind="mx", elem_format="int4"),
            dict(kind="affine", observer="mse_grad_octav"),
        ):
            cfg = deepcopy(recipe)
            cfg["observer_replay"]["candidates"][0]["spec"] = spec
            with self.assertRaisesRegex(ValueError, "MXINT8|Unsupported"):
                validate_config(cfg)
        recipe["pipeline"][1]["reuse_gptq_qparams"] = False
        with self.assertRaisesRegex(ValueError, "reuse_gptq_qparams"):
            validate_config(recipe)


class _TextRows(list):
    def __getitem__(self, key):
        return (
            [row["text"] for row in self] if key == "text" else super().__getitem__(key)
        )


class _Processor:
    def tokenizer(self, text, **kwargs):
        ids = [1, 2] if text == "prefix" else list(range(5, 30))
        return {"input_ids": torch.tensor([ids])}

    def apply_chat_template(self, *args, **kwargs):
        return "prefix"


class _ReplayFixture(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(torch.random.fork_rng(devices=[]))
        self.stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        torch.manual_seed(12)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        original = fixture._make_text_config
        self.stack.enter_context(
            patch.object(
                fixture,
                "_make_text_config",
                side_effect=lambda **kw: original(use_double_wide_mlp=True, **kw),
            )
        )
        ctx = fixture._context()
        self.inputs = ctx.calibration_inputs
        ctx.processor = _Processor()
        self.cfg = ctx.cfg
        gptq, ptq = self.cfg["pipeline"]
        ptq.pop("raw_overrides")
        self.cfg["evaluation"] = dict(
            enabled=True,
            selected_tasks=["ppl", "cached_nll"],
            max_seq_len=16,
            ppl=dict(
                dataset="wikitext2", split="test", stride=4, max_seq_len=12, mode="raw"
            ),
            cached_nll=dict(
                dataset="wikitext2",
                split="test",
                mode="raw",
                prefix_tokens=4,
                target_tokens=3,
                n_chunks=1,
            ),
        )
        gptq["checkpoint"] = dict(mode="save", path=str(self.root / "w0.pt"))
        self.save_stage = deepcopy(gptq)
        fixture.GPTQStage().run(ctx, gptq)
        self.cfg["pipeline"][0] = dict(
            name="gptq", checkpoint=dict(mode="load", path=str(self.root / "w0.pt"))
        )
        self.options = self.cfg["observer_replay"] = _options()

        def load(context):
            obj = fixture._context()
            context.model = obj.model
            context.processor = _Processor()
            context.artifacts = obj.artifacts
            return context

        self.load = self.stack.enter_context(
            patch.object(fixture.Gemma4Adapter, "load_model", side_effect=load)
        )
        self.stack.enter_context(
            patch.object(
                fixture.Gemma4Adapter,
                "build_calibration_inputs",
                return_value=ctx.calibration_inputs,
            )
        )
        self.block_convert = self.stack.enter_context(
            patch(
                "tico.quantization.recipes.stages.gptq.convert",
                side_effect=AssertionError,
            )
        )
        for module in ("recipes.evaluation.vlm", "evaluation.vlm_eval_utils"):
            self.stack.enter_context(
                patch(
                    f"tico.quantization.{module}.get_dataset",
                    return_value=(_TextRows([dict(text="test")]), lambda row: row),
                )
            )


@unittest.skipUnless(fixture._has_gemma4(), "Gemma4 requires compatible transformers")
class TestObserverReplayIntegration(_ReplayFixture):
    def test_processor_mapping_preserves_mixed_input_identity(self):
        from transformers.feature_extraction_utils import BatchFeature

        expected = input_id(self.inputs)
        self.inputs[1] = BatchFeature(data=self.inputs[1])
        self.options["candidates"] = self.options["candidates"][:1]
        result = run_observer_replay(self.cfg, self.root / "mixed")
        self.assertEqual(result["identity"]["inputs"], expected)
        self.inputs[1]["pixel_values"].add_(1)
        self.assertNotEqual(input_id(self.inputs), expected)

    def test_inspector_all_candidates_agree_with_full_ptq(self):
        from tico.quantization.examples import inspector

        names = [c["name"] for c in self.options["candidates"]]
        self.options["verify_full_ptq"] = names
        path = self.root / "replay.yaml"
        path.write_text(yaml.safe_dump(self.cfg))
        out = self.root / "results"
        with patch.object(
            sys,
            "argv",
            [
                "inspector",
                "--config",
                str(path),
                "--mode",
                "observer-replay",
                "--output-dir",
                str(out),
            ],
        ):
            inspector.main()
        report = json.loads((out / "results.json").read_text())
        self.assertEqual(report["status"], "complete")
        (group,) = report["groups"]
        self.assertEqual(
            (group["passes"], group["events"], group["forwards"]), (1, 12, 6)
        )
        self.assertEqual(group["bytes"], (32 + 64) * 28 * 4)
        baseline, *rows = report["results"]
        self.assertEqual([r["name"] for r in rows], names)
        self.assertTrue(rows[0]["control"])
        self.assertFalse(rows[-1]["control"])
        for row in rows:
            self.assertEqual(row["verification"], "exact")
            self.assertEqual(row["full_ptq"]["metrics"], row["metrics"])
            self.assertEqual(row["metrics"]["ppl"]["scored_tokens"], 15)
            self.assertEqual(row["metrics"]["cached_nll"]["scored_tokens"], 3)
            self.assertEqual(row["weights"], baseline["weights"])
            self.assertEqual(
                row["full_ptq"]["output_count"], 5 * row["evaluation_forwards"]
            )
            self.assertEqual(
                yaml.safe_load((out / (row["name"] + ".yaml")).read_text()),
                row["override"],
            )
        with (out / "results.csv").open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 14)

    def test_export_selected_recipe_and_evaluate_checkpoint(self):
        from tico.quantization.examples import evaluate, quantize

        self.options.pop("max_windows")
        self.options["candidates"] = [_candidates()[1], _candidates()[-1]]
        recipe = deepcopy(self.cfg)
        recipe.pop("observer_replay")
        outputs = []
        original = fixture.Gemma4Adapter.evaluate

        def score(adapter, context):
            original(adapter, context)
            outputs.append(
                (context.artifacts["ppl"], context.artifacts["cached_nll"]["mean_nll"])
            )

        def cli(entry, name, config, *args):
            path = self.root / (name + ".yaml")
            path.write_text(yaml.safe_dump(config))
            with patch.object(sys, "argv", [name, "--config", str(path), *args]):
                entry.main()

        saving = deepcopy(recipe)
        saving["pipeline"][0] = self.save_stage
        path = str(self.root / "saved.pt")
        saving["pipeline"][0]["checkpoint"]["path"] = path
        recipe["pipeline"][0]["checkpoint"]["path"] = path
        self.cfg["pipeline"][0] = recipe["pipeline"][0]
        with patch.object(fixture.Gemma4Adapter, "evaluate", score):
            with patch("tico.quantization.recipes.stages.gptq.convert", convert):
                cli(quantize, "save", saving, "--output-dir", str(self.root / "save"))
            cli(quantize, "load", recipe, "--output-dir", str(self.root / "load"))
            self.assertEqual(outputs[0], outputs[1])
            replay = self.root / "replay"
            report = run_observer_replay(self.cfg, replay)
            self.assertEqual(outputs[2], outputs[0])
            chosen = min(
                report["results"][1:], key=lambda r: r["metrics"]["ppl"]["mean_nll"]
            )
            recipe["pipeline"][1] = yaml.safe_load(
                (replay / (chosen["name"] + ".yaml")).read_text()
            )
            cli(quantize, "winner", recipe, "--output-dir", str(self.root / "winner"))
            cli(
                evaluate,
                "evaluate",
                recipe,
                "--checkpoint",
                str(self.root / "winner" / "quantized_model.pt"),
            )
            expected = (
                chosen["metrics"]["ppl"]["ppl"],
                chosen["metrics"]["cached_nll"]["mean_nll"],
            )
            self.assertEqual(outputs[-2:], [expected, expected])
            self.block_convert.assert_not_called()

    def test_eight_decode_steps_with_bounded_groups(self):
        self.cfg["calibration"]["decode_steps"] = 8
        for batch in self.inputs:
            for key in ("input_ids", "attention_mask"):
                batch[key] = batch[key][:, :8]
        self.options["cache"].update(group_size=1, max_bytes=8192)
        self.options["candidates"] = [_candidates()[2]]
        self.options["verify_full_ptq"] = ["dataset_mse"]
        result = run_observer_replay(self.cfg, self.root / "grouped")
        self.assertEqual(len(result["groups"]), 2)
        for group in result["groups"]:
            self.assertEqual((group["forwards"], group["events"]), (18, 18))
        self.assertEqual(result["results"][1]["verification"], "exact")

    def test_mx_shape_without_local_runtime_pass_matches_full_ptq(self):
        path = "model.language_model.layers.0.mlp.down_proj"
        self.cfg["pipeline"][1]["raw_overrides"] = {
            f"{path}.act_out": {"kind": "no_quant"}
        }
        self.options["candidates"] = [_candidates()[-1]]
        self.options["verify_full_ptq"] = ["mx8"]
        result = run_observer_replay(self.cfg, self.root / "mx")
        row = result["results"][1]
        self.assertEqual(row["passes"][f"{path}.act_in"], 0)
        self.assertEqual(row["sites"][f"{path}.act_in"]["shape"][:2], (1, 1))
        self.assertEqual(row["verification"], "exact")

    def test_disk_restore_changed_candidates_and_damage(self):
        folder = self.root / "cache"
        self.options["cache"].update(storage="disk", mode="save", path=str(folder))
        self.options["target"]["layers"] = [1]
        self.options["candidates"] = [_candidates()[0]]
        self.cfg["evaluation"]["ppl"]["mode"] = "chat-prefix"
        saved = run_observer_replay(self.cfg, self.root / "first")
        self.options["cache"]["mode"] = "load"
        self.options["candidates"] = [_candidates()[-1], _candidates()[0]]
        self.options["verify_full_ptq"] = ["mx8"]
        restored = run_observer_replay(self.cfg, self.root / "second")
        self.assertEqual(restored["groups"][0]["forwards"], 0)
        self.assertEqual(
            restored["results"][2]["metrics"], saved["results"][1]["metrics"]
        )
        self.assertEqual(restored["results"][0]["metrics"]["ppl"]["prefix_tokens"], 2)
        self.cfg["calibration"]["decode_steps"] = 1
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            run_observer_replay(self.cfg, self.root / "wrong")
        self.cfg["calibration"]["decode_steps"] = 2
        (folder / "0.pt").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Damaged CALIB"):
            run_observer_replay(self.cfg, self.root / "bad")
        self.assertEqual(
            json.loads((self.root / "bad/results.json").read_text())["status"],
            "incomplete",
        )

    def test_conflicting_raw_override_and_preflight(self):
        self.cfg["pipeline"][1]["raw_overrides"] = {
            "model.language_model.layers.0.mlp.down_proj.act_in": _candidates()[2][
                "spec"
            ]
        }
        with self.assertRaisesRegex(ValueError, "Conflicting.*down_proj"):
            run_observer_replay(self.cfg, self.root / "conflict")
        self.load.reset_mock()
        self.cfg["calibration"]["split"] = "test"
        with self.assertRaisesRegex(ValueError, "calibration"):
            run_observer_replay(self.cfg, self.root / "unsafe")
        self.load.assert_not_called()


@unittest.skipUnless(fixture._has_gemma4(), "Gemma4 requires compatible transformers")
class TestObserverReplayCost(_ReplayFixture):
    def test_single_capture_multiple_passes_no_model_forward_in_replay(self):
        from tico.quantization.recipes.debug.layer_replay import runner

        self.cfg["pipeline"][1]["activation"] = dict(
            kind="affine", dtype="int16", observer="dataset_mse", num_grid=4
        )
        self.options["candidates"] = [
            _candidates()[0],
            _candidates()[-1],
            dict(_candidates()[0], name="repeat"),
        ]
        original = runner.replay_linear

        def local(*a, **kw):
            from tico.quantization.wrapq.wrappers.gemma4.quant_for_conditional_generation import (
                QuantGemma4ForConditionalGeneration,
            )

            with patch.object(
                QuantGemma4ForConditionalGeneration,
                "forward",
                side_effect=AssertionError,
            ):
                return original(*a, **kw)

        with patch.object(runner, "replay_linear", side_effect=local):
            report = run_observer_replay(self.cfg, self.root / "run")
        (group,) = report["groups"]
        self.assertEqual(
            (group["passes"], group["forwards"], group["events"]), (2, 12, 12)
        )
        self.assertEqual(self.load.call_count, 1)
        self.assertEqual(
            report["results"][1]["metrics"], report["results"][3]["metrics"]
        )
