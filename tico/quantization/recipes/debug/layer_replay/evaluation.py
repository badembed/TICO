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

"""Run the normal adapter with isolated request state and optional exact traces."""

import random
import sys
from contextlib import contextmanager, ExitStack
from copy import deepcopy
from dataclasses import replace
from time import perf_counter

import numpy as np
import torch

from tico.quantization.recipes.debug.layer_replay.cache import (
    digest,
    input_id,
    tensor_record,
)
from tico.quantization.recipes.utils import set_seed
from tico.quantization.wrapq.lifecycle import validate_frozen_model
from tico.quantization.wrapq.observers.base import ObserverBase
from tico.quantization.wrapq.wrappers.quant_module_base import QuantModuleBase


def now():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return perf_counter()


def memory():
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        peak_rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        peak_cuda_bytes=(
            torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
        ),
    )


def observer_record(obs):
    state = obs.require_frozen()
    return dict(
        policy=state.policy,
        provenance=state.provenance,
        locked=state.locked,
        enabled=obs.enabled,
        fake_quant=state.fake_quant_enabled,
        shape=state.observed_shape,
        scale=tensor_record(state.scale) if state.scale is not None else None,
        zero=tensor_record(state.zero_point) if state.zero_point is not None else None,
        clipping=(
            [tensor_record(x) for x in state.clipping_bounds]
            if state.clipping_bounds
            else None
        ),
    )


def inventory(model):
    """Detect registration, parameter and grid mutation without copying weights."""
    tensors = [
        (n, id(x), x._version, str(x.device))
        for n, x in list(model.named_parameters()) + list(model.named_buffers())
    ]
    modules = [
        (n, id(m), m.training, m.enabled, m.fake_quant_enabled)
        for n, m in model.named_modules()
        if isinstance(m, ObserverBase)
    ]
    bindings = [
        (n, id(m), id(m.qcfg), m.training)
        for n, m in model.named_modules()
        if isinstance(m, QuantModuleBase)
    ]
    return tensors, modules, bindings


@contextmanager
def isolated_rng():
    state = random.getstate()
    numpy_state = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
            yield
    finally:
        random.setstate(state)
        np.random.set_state(numpy_state)


def evaluate(ctx, owners, *, trace=False):
    model = ctx.require_model()
    validate_frozen_model(model)
    cfg = deepcopy(ctx.cfg)
    evaluation = cfg["evaluation"]
    evaluation.pop("output_dir", None)
    if isinstance(evaluation.get("cached_nll"), dict):
        evaluation["cached_nll"].pop("output_json", None)
    statistics = {}
    options = {
        "statistics": statistics,
        "max_windows": cfg["observer_replay"].get("max_windows"),
    }
    request = replace(
        ctx,
        cfg=cfg,
        artifacts={**ctx.artifacts, "ppl_options": options},
        calibration_inputs=[],
    )
    signatures = []
    outputs = []

    def record_input(module, args, kwargs):
        signatures.append(
            input_id(
                [
                    args,
                    kwargs.get("input_ids"),
                    kwargs.get("attention_mask"),
                    kwargs.get("labels"),
                    kwargs.get("position_ids"),
                ]
            )
        )

    def hook(key):
        def record(module, args, output):
            outputs.append(
                (key, tensor_record(output.logits if key == "logits" else output))
            )

        return record

    start = now()
    with isolated_rng(), ExitStack() as cleanup:
        set_seed(cfg.get("runtime", {}).get("seed", 42))
        root = getattr(model, "wrapped", model)
        config = getattr(root, "config", None)
        for item in (
            config,
            getattr(config, "text_config", None),
            getattr(root, "generation_config", None),
        ):
            if hasattr(item, "use_cache"):
                cleanup.callback(setattr, item, "use_cache", item.use_cache)
        cleanup.callback(
            model.register_forward_pre_hook(record_input, with_kwargs=True).remove
        )
        if trace:
            modules = {
                m.fp_name: m
                for m in model.modules()
                if isinstance(m, QuantModuleBase) and m.fp_name
            }
            for path, owner in owners.items():
                mlp = modules[owner.fp_name.rsplit(".", 1)[0]]
                cleanup.callback(owner.register_forward_hook(hook(path)).remove)
                cleanup.callback(mlp.register_forward_hook(hook(mlp.fp_name)).remove)
            cleanup.callback(model.register_forward_hook(hook("logits")).remove)
        ctx.adapter.evaluate(request)
    duration = now() - start
    if not signatures:
        raise ValueError("Evaluation produced no model calls")
    result = {}
    if "ppl" in request.artifacts:
        if not statistics:
            raise ValueError("Missing PPL token statistics")
        result["ppl"] = dict(statistics, ppl=request.artifacts["ppl"])
    if "cached_nll" in request.artifacts:
        cached = request.artifacts["cached_nll"]
        result["cached_nll"] = {
            key: cached[key]
            for key in ("mean_nll", "ppl", "scored_tokens", "protocol", "dataset")
        }
        result["cached_nll"]["nll_sum"] = sum(
            c["target_nll_sum"] for c in cached["chunks"]
        )
    if not result:
        raise ValueError("Expected PPL or cached NLL")
    return (
        dict(
            metrics=result,
            evaluation_seconds=duration,
            evaluation_forwards=len(signatures),
            requests=digest(signatures),
            sites={p: observer_record(m.obs_act_in) for p, m in owners.items()},
            protocol=request.artifacts["evaluation_protocol"],
            **memory(),
        ),
        outputs,
    )


def compare(actual, expected, outputs, reference):
    for path, site in expected["sites"].items():
        for field, value in site.items():
            if actual["sites"][path][field] != value:
                raise ValueError(f"Full PTQ mismatch at {path} {field}")
    for i, (left, right) in enumerate(zip(outputs, reference, strict=True)):
        if left != right:
            raise ValueError(f"Full PTQ mismatch at output {i}: {left[0]}")
    for key in ("metrics", "requests", "weights"):
        if actual[key] != expected[key]:
            raise ValueError(f"Full PTQ mismatch in {key}")
