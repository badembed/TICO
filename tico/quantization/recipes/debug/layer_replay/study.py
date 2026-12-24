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

"""Validate or run a fixed-input MLP shortlist before long-context scoring."""

import gc
import json
from contextlib import nullcontext
from copy import deepcopy
from typing import Any

import torch
import yaml

from tico.quantization import convert
from tico.quantization.recipes.config import to_plain_data
from tico.quantization.recipes.debug.layer_replay import gradients
from tico.quantization.recipes.debug.layer_replay.cache import digest, input_id
from tico.quantization.recipes.debug.layer_replay.evaluation import (
    inventory,
    isolated_rng,
    memory,
    now,
    observer_record,
)
from tico.quantization.recipes.debug.layer_replay.mlp import BlockCache
from tico.quantization.recipes.debug.layer_replay.observers import (
    candidate_stage,
    installed,
)
from tico.quantization.recipes.debug.layer_replay.ranking import plans, summarize
from tico.quantization.recipes.debug.layer_replay.runner import (
    _prepare,
    _stages,
    _weights,
    prepare_replacements,
    validate_config,
)
from tico.quantization.recipes.debug.layer_replay.windows import (
    evaluate_windows,
    windows,
)
from tico.quantization.recipes.export.gptq_checkpoint import verify_native_source
from tico.quantization.wrapq.lifecycle import validate_frozen_model


def validate_study(cfg):
    validate_config(cfg)
    opts = cfg["layer_replay"]
    evaluation = cfg["evaluation"]
    ppl = evaluation["ppl"]
    if "gradient_scoring" in opts:
        gradients.validate_gradient_options(opts["gradient_scoring"])
    if (
        evaluation["selected_tasks"] != ["ppl"]
        or ppl.get("mode") not in ("raw", "chat-prefix")
        or (
            ppl.get("dataset"),
            ppl.get("split"),
        )
        != ("wikitext2", "validation")
    ):
        raise ValueError(
            "Layer replay requires raw or chat-prefix wikitext2 validation PPL only"
        )
    if (
        "max_windows" in cfg["observer_replay"]
        or "stride" in ppl
        or "max_seq_len" in ppl
    ):
        raise ValueError("Use layer_replay window counts and lengths")
    if set(opts) - {
        "mode",
        "max_bytes",
        "representatives",
        "shortlist",
        "seed",
        "fold",
        "folds",
        "selection",
        "development",
        "fp_max_bytes",
        "hash_logits",
        "gradient_scoring",
    }:
        raise ValueError("Unknown layer_replay option")
    if (
        opts["mode"] not in ("validate", "cascade")
        or opts["mode"] == "cascade"
        and cfg["observer_replay"].get("verify_full_ptq")
    ):
        raise ValueError("Use validate for full controls, or cascade without controls")
    if not isinstance(opts.get("hash_logits", False), bool):
        raise ValueError("Expected boolean layer_replay.hash_logits")
    for field in ("selection", "development"):
        spec = opts[field]
        if (
            set(spec) != {"count", "length"}
            or any(type(n) != int or n < 1 for n in spec.values())
            or spec["length"] < 2
        ):
            raise ValueError("Expected positive count and length >= 2")
    if (
        type(evaluation.get("max_seq_len")) is not int
        or opts["development"]["length"] <= opts["selection"]["length"]
        or opts["development"]["length"] > evaluation["max_seq_len"]
    ):
        raise ValueError(
            "Expected longer development windows within evaluation context"
        )
    for field in ("max_bytes", "representatives", "shortlist", "folds", "fp_max_bytes"):
        n = opts.get(field, 1) if field in ("folds", "fp_max_bytes") else opts[field]
        if type(n) != int or n < 1:
            raise ValueError(f"Expected positive {field}")
    if (
        type(opts["seed"]) != int
        or type(opts.get("fold", 0)) != int
        or not 0 <= opts.get("fold", 0) < opts.get("folds", 1)
        or opts["shortlist"] < 3
    ):
        raise ValueError("Invalid seed, fold or shortlist below three")


def grid_id(owners):
    # Different searches may converge to the very same execution grid.
    grids = {}
    for path, owner in owners.items():
        obs = owner.obs_act_in
        state = observer_record(obs)
        grids[path] = (
            (
                state["policy"]
                if state["scale"] is None
                else (str(obs.dtype), obs.channel_axis, state["scale"], state["zero"])
            ),
            state["fake_quant"],
        )
    return digest(grids)


def _study(cfg, report):
    opts = cfg["layer_replay"]
    replay = cfg["observer_replay"]
    validating = opts["mode"] == "validate"
    groups = {}
    fp: dict[str, torch.Tensor] = {}
    native = []
    gradient_options = opts.get("gradient_scoring")
    local_quant = validating or not gradient_options
    hash_logits = opts.get("hash_logits", False)
    controls = set(replay.get("verify_full_ptq", []))

    def prepare_inputs(ctx):
        if gradient_options or "fp_max_bytes" in opts:
            report["native_source_digest"] = verify_native_source(ctx)
        groups.update(windows(ctx, opts))
        report["windows"] = {
            phase: [
                dict(document=k, tokens=input_id(x), prefix_tokens=n)
                for k, x, n in group
            ]
            for phase, group in groups.items()
        }
        if gradient_options:
            batches, report["gradient_capture"] = gradients.collect(
                ctx,
                groups["selection"],
                gradient_options,
                replay["target"]["layers"],
                opts["seed"],
            )
            native.extend(batches)
        if "fp_max_bytes" in opts:
            report["fp"] = evaluate_windows(
                ctx,
                groups["selection"],
                fp=fp,
                save_limit=opts["fp_max_bytes"],
                hash_logits=hash_logits,
            )

    ctx, owners, changes, seconds, locked = prepare_replacements(
        cfg, report, prepare_inputs
    )
    model = ctx.require_model()
    blocks, roles = ctx.adapter.replay_mlp_blocks(model, owners)
    if local_quant:
        coverage = plans(roles, opts["representatives"])
        if not validating:
            coverage = {"stratified": coverage["stratified"]}
    else:
        coverage = {}
    cache = BlockCache(coverage, opts["max_bytes"])
    report.update(
        roles=roles,
        coverage=coverage,
        weights=locked,
        options=opts,
        source=dict(
            dataset="wikitext2",
            split="validation",
            mode=cfg["evaluation"]["ppl"]["mode"],
            role="evaluation",
        ),
    )
    rows = report["results"]
    original = inventory(model)
    start = now()
    baseline = evaluate_windows(
        ctx,
        groups["selection"],
        cache=cache if local_quant else None,
        blocks=blocks,
        fp=fp,
        hash_logits=hash_logits,
    )
    report["capture_seconds"] = now() - start if local_quant else 0.0
    report["quant_bytes"] = cache.used
    report["quant_events"] = sum(map(len, cache.samples.values()))
    rows["baseline"] = dict(selection=baseline, replay_seconds=0)
    for c in replay["candidates"]:
        name = c["name"]
        rows[name] = dict(
            replay_seconds=seconds[name],
            override=candidate_stage(_stages(cfg)[1], c, replay["target"]),
        )

    def apply(name):
        return (
            installed(model, owners, changes[name])
            if name != "baseline"
            else nullcontext()
        )

    distinct: dict[str, str] = {}
    for name, row in rows.items():
        start = now()
        with apply(name):
            row["sites"] = {k: observer_record(m.obs_act_in) for k, m in owners.items()}
            grid = row["grid"] = grid_id(owners)
            row["duplicate_of"] = distinct.get(grid)
            if not row["duplicate_of"] or validating:
                if local_quant:
                    row["local"] = cache.score(blocks, baseline=name == "baseline")
                if native:
                    row["gradient"] = gradients.score(native, blocks)
            distinct.setdefault(grid, name)
        row["local_seconds"] = now() - start

    def priority(k):
        if gradient_options:
            return rows[k]["gradient"]["scores"][
                gradient_options.get("metric", "seq_grad2")
            ]
        return rows[k]["local"]["aggregate"]["stratified"]["target_off"]["nmse"]

    pool = sorted(
        distinct.values(),
        key=lambda k: (
            priority(k),
            k,
        ),
    )[: opts["shortlist"]]
    for name in rows if validating else pool:
        if name != "baseline":
            with apply(name):
                rows[name]["selection"] = evaluate_windows(
                    ctx,
                    groups["selection"],
                    fp=fp,
                    hash_logits=hash_logits or name in controls,
                )
    finalists = sorted(pool, key=lambda k: (rows[k]["selection"]["mean_nll"], k))[:3]
    report.update(shortlist=pool, finalists=finalists)
    for name in rows if validating else finalists:
        with apply(name):
            rows[name]["development"] = evaluate_windows(
                ctx, groups["development"], hash_logits=hash_logits or name in controls
            )
    if inventory(model) != original or _weights(model) != locked:
        raise RuntimeError("Layer replay changed the frozen model")
    if validating:
        report["ranks"] = summarize(
            {k: rows[k] for k in distinct.values()}, opts["shortlist"]
        )
    report.update(memory())
    return cache, groups


def _control(cfg, report, name, cache, groups):
    start = now()
    row = report["results"][name]
    control = deepcopy(cfg)
    stage = _stages(control)[1]
    stage.update(row["override"])
    ctx, model, owners, identity, timing = _prepare(control)
    if any(report["identity"][k] != v for k, v in identity.items()):
        raise ValueError("Full PTQ model or calibration inputs changed")
    calls = []
    calibration = now()
    result = ctx.adapter.calibrate_prepared_model(
        ctx, model, stage, on_forward=lambda *a: calls.append(a)
    )
    ctx.model = convert(model).eval()
    validate_frozen_model(ctx.model)
    timing.update(
        calibration_seconds=now() - calibration,
        passes=result.runtime_passes,
        forwards=len(calls),
    )
    if _weights(ctx.model) != report["weights"] or row["sites"] != {
        k: observer_record(m.obs_act_in) for k, m in owners.items()
    }:
        raise ValueError(f"Frozen state mismatch for {name}")
    blocks, _ = ctx.adapter.replay_mlp_blocks(ctx.model, owners)
    local = now()
    if cache.score(blocks) != row["local"]:
        raise ValueError(f"Fixed-input MLP mismatch for {name}")
    timing["fixed_input_seconds"] = now() - local
    for phase in ("selection", "development"):
        actual = evaluate_windows(ctx, groups[phase], hash_logits=True)
        if any(
            actual[k] != row[phase][k] for k in ("logits", "documents", "scored_tokens")
        ):
            raise ValueError(f"Full PTQ {phase} mismatch for {name}")
        timing[phase] = actual
    row["full_ptq"] = dict(timing, seconds=now() - start, verification="exact")


@torch.no_grad()
def run_layer_replay(cfg, output):
    validate_study(cfg)
    output.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {"status": "incomplete", "results": {}}
    path = output / "study.json"
    path.write_text(json.dumps(report))
    with isolated_rng():
        start = now()
        cache, groups = _study(cfg, report)
        report["experiment_seconds"] = now() - start
        for name in cfg["observer_replay"].get("verify_full_ptq", []):
            gc.collect()
            _control(cfg, report, name, cache, groups)
        for name, row in report["results"].items():
            if "override" in row:
                (output / f"{name}.yaml").write_text(
                    yaml.safe_dump(row["override"], sort_keys=False)
                )
        report.update(total_seconds=now() - start, status="complete")
        tmp = output / "pending.json"
        tmp.write_text(json.dumps(to_plain_data(report), allow_nan=False, indent=2))
        tmp.replace(path)
    return report
