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

"""Gemma4 observer experiments with one W0 and independent full PTQ controls."""

import csv
import gc
import json
import re
from copy import deepcopy
from pathlib import Path

import torch
import yaml

from tico.quantization import convert
from tico.quantization.recipes.config import to_plain_data
from tico.quantization.recipes.data.dataset_usage import validate_recipe_dataset_usage
from tico.quantization.recipes.debug.layer_replay.cache import (
    CalibrationCache,
    digest,
    input_id,
)
from tico.quantization.recipes.debug.layer_replay.evaluation import (
    compare,
    evaluate,
    inventory,
    isolated_rng,
    now,
    observer_record,
)
from tico.quantization.recipes.debug.layer_replay.observers import (
    candidate_stage,
    installed,
    replay_linear,
    resolve_sites,
    scoped_configs,
)
from tico.quantization.recipes.evaluation.selection import (
    get_selected_evaluation_targets,
)
from tico.quantization.recipes.runner import QuantizationRunner
from tico.quantization.recipes.stages.gptq import GPTQStage
from tico.quantization.recipes.stages.ptq import PTQStage
from tico.quantization.recipes.utils import quant_spec_from_config
from tico.quantization.wrapq.lifecycle import validate_frozen_model
from tico.quantization.wrapq.wrappers.quant_module_base import QuantModuleBase


def _stages(cfg):
    return [s for s in cfg["pipeline"] if s.get("enabled", True)]


def validate_config(cfg):
    active = _stages(cfg)
    if (
        [s["name"].lower() for s in active] != ["gptq", "ptq"]
        or active[0].get("checkpoint", {}).get("mode") != "load"
        or active[1].get("reuse_gptq_qparams", True) is not True
    ):
        raise ValueError(
            "observer-replay requires GPTQ checkpoint load then PTQ with reuse_gptq_qparams=true"
        )
    evaluation = cfg.get("evaluation", {})
    tasks = get_selected_evaluation_targets(evaluation)
    if not evaluation.get("enabled") or not tasks or set(tasks) - {"ppl", "cached_nll"}:
        raise ValueError("Enable evaluation.selected_tasks with ppl and/or cached_nll")
    if "cached_nll" in tasks:
        # The shared dataset preflight knows the text source as evaluation.ppl.
        cached = deepcopy(cfg)
        cached["evaluation"].update(
            selected_tasks=["ppl"], ppl=evaluation.get("cached_nll", {})
        )
        validate_recipe_dataset_usage(
            cached, include_calibration=True, emit_summary=False
        )
    options = cfg["observer_replay"]
    if set(options) - {
        "target",
        "cache",
        "candidates",
        "verify_full_ptq",
        "max_windows",
    }:
        raise ValueError("Unknown observer_replay option")
    target = options["target"]
    layers = target.get("layers")
    if (
        target
        != {
            "component": "text",
            "modules": ["mlp.down_proj"],
            "observers": ["act_in"],
            "layers": layers,
        }
        or not isinstance(layers, list)
        or not layers
        or any(type(i) is not int or i < 0 for i in layers)
        or len(set(layers)) != len(layers)
    ):
        raise ValueError(
            "Expected explicit unique text layers for mlp.down_proj.act_in"
        )
    cache = options["cache"]
    storage = cache.get("storage")
    allowed = {"storage", "max_bytes"}
    if storage == "disk":
        allowed.update(("path", "mode"))
        if (
            cache.get("mode") not in ("save", "load")
            or not isinstance(cache.get("path"), str)
            or not cache["path"].strip()
        ):
            raise ValueError("Disk cache needs mode save/load and path")
    elif storage == "cpu":
        allowed.add("group_size")
    else:
        raise ValueError("Expected cpu or disk cache")
    if set(cache) - allowed:
        raise ValueError("Unknown cache option")
    for count in (
        cache.get("max_bytes"),
        cache.get("group_size", 1),
        options.get("max_windows", 1),
    ):
        if type(count) is not int or count < 1:
            raise ValueError("Expected positive max_bytes, group_size and max_windows")
    names = {"baseline"}
    if not isinstance(options["candidates"], list) or not options["candidates"]:
        raise ValueError("Empty candidate list")
    for c in options["candidates"]:
        if (
            set(c) != {"name", "spec"}
            or not isinstance(c["name"], str)
            or not re.fullmatch(r"[a-zA-Z0-9_-]+", c["name"])
            or c["name"] in names
        ):
            raise ValueError("Expected unique candidate name and spec only")
        names.add(c["name"])
        spec = c["spec"]
        if not isinstance(spec, dict):
            raise ValueError("Expected a quantization spec mapping")
        if spec.get("kind") == "mx":
            if (
                set(spec)
                - {"kind", "elem_format", "axis", "round", "shared_exp_method"}
                or spec.get("elem_format") != "int8"
                or spec.get("axis", -1) != -1
                or spec.get("round", "nearest") != "nearest"
                or spec.get("shared_exp_method", "max") != "max"
            ):
                raise ValueError(
                    "Only dynamic MXINT8 with axis=-1 and nearest rounding is supported"
                )
        elif spec.get("kind") != "affine" or spec.get("observer", "minmax") not in {
            "minmax",
            "mse",
            "dataset_mse",
            "mse_octav",
            "mse_matmul",
        }:
            raise ValueError("Unsupported act_in observer")
        quant_spec_from_config(spec)
    verify = options.get("verify_full_ptq", [])
    if (
        not isinstance(verify, list)
        or set(verify) - (names - {"baseline"})
        or len(set(verify)) != len(verify)
    ):
        raise ValueError("Invalid verify_full_ptq candidate list")


def _prepare(cfg, before_gptq=None):
    start = now()
    ctx = QuantizationRunner().prepare_context(deepcopy(cfg))
    load = now()
    if before_gptq is not None:
        with isolated_rng():
            before_gptq(ctx)
    restore_start = now()
    gptq, ptq = _stages(ctx.cfg)
    GPTQStage().run(ctx, gptq)
    restored = now()
    model = PTQStage().prepare_model(ctx, ptq)
    owners = resolve_sites(ctx, model, cfg["observer_replay"]["target"])
    identity = dict(
        schema=1,
        mode="CALIB",
        w0=ctx.artifacts["gptq_checkpoint"]["id"],
        inputs=input_id(ctx.calibration_inputs),
        sites=sorted(owners),
        torch=str(torch.__version__),
        template=digest(to_plain_data(getattr(ctx.processor, "chat_template", None))),
        steps=ctx.adapter.replay_decode_steps(ctx, ptq),
        calibration=digest(
            to_plain_data(
                [
                    ctx.cfg.get(k)
                    for k in ("calibration", "runtime", "model_args", "extensions")
                ]
            )
        ),
    )
    return (
        ctx,
        model,
        owners,
        identity,
        dict(
            model_and_inputs_seconds=load - start,
            w0_seconds=restored - restore_start,
            prepare_seconds=now() - restored,
        ),
    )


def _weights(model):
    return digest(
        {
            m.fp_name: observer_record(m.obs_weight)
            for m in model.modules()
            if isinstance(m, QuantModuleBase)
            and m.fp_name
            and hasattr(m, "obs_weight")
            and m.obs_weight.frozen_state is not None
            and m.obs_weight.frozen_state.locked
        }
    )


def prepare_replacements(cfg, report, before_gptq=None):
    options = cfg["observer_replay"]
    ctx, model, owners, identity, timing = _prepare(cfg, before_gptq)
    if not ctx.calibration_inputs:
        raise ValueError("Empty calibration inputs")
    stage = _stages(ctx.cfg)[1]
    candidates = options["candidates"]
    configs = {}
    for c in candidates:
        start = now()
        configs[c["name"]] = scoped_configs(ctx, stage, c, options["target"], owners)
        report.setdefault("policy_seconds", {})[c["name"]] = now() - start
    report.update(
        identity=identity,
        **timing,
        groups=[],
        gptq_calibration=ctx.artifacts["gptq_checkpoint"]["gptq_calibration"],
    )
    cache_cfg = options["cache"]
    size = cache_cfg.get("group_size", len(owners))
    changes = {name: {} for name in configs}
    seconds = dict.fromkeys(configs, 0.0)
    paths = list(owners)
    identity["baseline"] = digest(to_plain_data(stage))
    root = Path(__file__).resolve().parents[3]
    identity["code"] = digest(
        {str(p.relative_to(root)): p.read_text() for p in root.rglob("*.py")}
    )
    report["max_windows"] = options.get("max_windows")
    report["seed"] = ctx.cfg.get("runtime", {}).get("seed", 42)
    locked = _weights(model)
    for offset in range(0, len(paths), size):
        group = {k: owners[k] for k in paths[offset : offset + size]}
        cache = CalibrationCache(
            group, ctx.calibration_inputs, identity["steps"], cache_cfg, identity
        )
        start = now()
        if cache.loading:
            model = cache.restore(model)
            passes = 0
        else:
            passes = cache.collect(ctx, model, stage)
            if offset + size >= len(paths):
                model = convert(model)
                validate_frozen_model(model)
                cache.publish(model)
        if _weights(model) != locked:
            raise ValueError("Baseline locked weights differ from W0 handoff")
        report["groups"].append(
            dict(
                sites=list(group),
                estimated_bytes=cache.estimate,
                bytes=cache.used,
                events=len(cache.events),
                counts={k: sum(e["site"] == k for e in cache.events) for k in group},
                passes=passes,
                forwards=cache.forward_count,
                seconds=now() - start,
            )
        )
        for name, configs_by_path in configs.items():
            start = now()
            with isolated_rng():
                for path, owner in group.items():
                    changes[name][path] = replay_linear(
                        owner, configs_by_path[path], lambda: cache.inputs(path)
                    )
            seconds[name] += now() - start
        del cache
    ctx.model = model.eval()
    report["events_by_site"] = {path: 0 for path in owners}
    for group_report in report["groups"]:
        report["events_by_site"].update(group_report["counts"])
    report["capabilities"] = {
        name: m.get_extra_state()["capabilities"]
        for name, m in model.named_modules()
        if isinstance(m, QuantModuleBase) and m.get_extra_state()["capabilities"]
    }
    return ctx, owners, changes, seconds, locked


def _baseline(cfg, report):
    ctx, owners, changes, seconds, weights = prepare_replacements(cfg, report)
    model = ctx.require_model()
    options = cfg["observer_replay"]
    stage = _stages(ctx.cfg)[1]
    candidates = options["candidates"]
    baseline = inventory(model)
    base, _ = evaluate(ctx, owners)
    if baseline != inventory(model):
        raise RuntimeError("Evaluation mutated baseline")
    report["results"].append(
        dict(
            base,
            name="baseline",
            weights=weights,
            replay_seconds=0,
            verification="baseline",
        )
    )
    traces = {}
    for candidate in candidates:
        name = candidate["name"]
        verify = name in options.get("verify_full_ptq", [])
        with installed(model, owners, changes[name]):
            row, outputs = evaluate(ctx, owners, trace=verify)
            row["weights"] = _weights(model)
            if row["requests"] != base["requests"] or weights != row["weights"]:
                raise ValueError(
                    f"Evaluation requests or locked grids changed for {name}"
                )
        row.update(
            name=name,
            replay_seconds=seconds[name],
            verification="pending" if verify else "not_requested",
            passes={p: r.passes for p, r in changes[name].items()},
            control=row["sites"] == base["sites"],
            override=candidate_stage(stage, candidate, options["target"]),
        )
        report["results"].append(row)
        if verify:
            traces[name] = outputs
    return traces


def _verify(cfg, report, row, reference):
    start = now()
    control = deepcopy(cfg)
    stage = _stages(control)[1]
    stage.update(row["override"])
    ctx, model, owners, identity, timing = _prepare(control)
    if any(identity[k] != report["identity"][k] for k in identity):
        raise ValueError("Control model or input sequence changed")
    start_calibration = now()
    calls = []
    calibration = ctx.adapter.calibrate_prepared_model(
        ctx, model, stage, on_forward=lambda *a: calls.append(a)
    )
    ctx.model = convert(model).eval()
    calibration_seconds = now() - start_calibration
    result, outputs = evaluate(ctx, owners, trace=True)
    result["weights"] = _weights(ctx.model)
    compare(result, row, outputs, reference)
    row["verification"] = "exact"
    row["full_ptq"] = dict(
        timing,
        seconds=now() - start,
        calibration_seconds=calibration_seconds,
        evaluation_seconds=result["evaluation_seconds"],
        passes=calibration.runtime_passes,
        calibration_forwards=len(calls),
        evaluation_forwards=result["evaluation_forwards"],
        metrics=result["metrics"],
        output_count=len(outputs),
        output_digest=digest(outputs),
    )


def run_observer_replay(cfg, output: Path):
    validate_config(cfg)
    output.mkdir(exist_ok=True, parents=True)
    start = now()
    report = {"status": "incomplete", "results": []}
    destination = output / "results.json"
    overrides = [
        output / (c["name"] + ".yaml") for c in cfg["observer_replay"]["candidates"]
    ]
    if any(p.exists() for p in (destination, output / "results.csv", *overrides)):
        raise FileExistsError("Use a fresh observer-replay output directory")
    destination.write_text(json.dumps(report))
    with isolated_rng():
        try:
            traces = _baseline(cfg, report)
            report["experiment_seconds"] = now() - start
            for row in report["results"]:
                if row["name"] in traces:
                    gc.collect()
                    _verify(cfg, report, row, traces.pop(row["name"]))
            with (output / "results.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(
                    [
                        "name",
                        "task",
                        "mean_nll",
                        "ppl",
                        "scored_tokens",
                        "replay_seconds",
                        "evaluation_seconds",
                        "verification",
                    ]
                )
                for row in report["results"]:
                    for task, metrics in row["metrics"].items():
                        writer.writerow(
                            [
                                row["name"],
                                task,
                                metrics["mean_nll"],
                                metrics["ppl"],
                                metrics["scored_tokens"],
                                row["replay_seconds"],
                                row["evaluation_seconds"],
                                row["verification"],
                            ]
                        )
                    if "override" in row:
                        (output / (row["name"] + ".yaml")).write_text(
                            yaml.safe_dump(row["override"], sort_keys=False)
                        )
            report["total_seconds"] = now() - start
            report["status"] = "complete"
        finally:
            destination.write_text(
                json.dumps(to_plain_data(report), indent=2, allow_nan=False)
            )
    return report
