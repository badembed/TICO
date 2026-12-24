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

"""Resolve physical observer owners and calibrate isolated Linear copies."""

from contextlib import contextmanager, ExitStack
from copy import deepcopy
from dataclasses import dataclass
from typing import Callable, Iterable

import torch

from tico.quantization import calibrate, convert, prepare
from tico.quantization.config.ptq import PTQConfig
from tico.quantization.recipes.debug.layer_replay.evaluation import inventory
from tico.quantization.recipes.override_policies import compile_override_policies
from tico.quantization.recipes.stages.ptq import PTQStage
from tico.quantization.recipes.utils import quant_spec_from_config
from tico.quantization.wrapq.lifecycle import validate_frozen_model
from tico.quantization.wrapq.observers.base import ObserverBase
from tico.quantization.wrapq.observers.dataset_mse import DatasetMSEObserver
from tico.quantization.wrapq.observers.minmax import MinMaxObserver
from tico.quantization.wrapq.observers.mse import MSEObserver
from tico.quantization.wrapq.observers.mse_matmul import MSEMatMulObserver
from tico.quantization.wrapq.observers.mse_octav import MSEOCTAVObserver
from tico.quantization.wrapq.observers.mx import MXObserver
from tico.quantization.wrapq.wrappers.nn.quant_linear import QuantLinear
from tico.quantization.wrapq.wrappers.quant_module_base import (
    QuantModuleBase,
    RuntimeObservationSource,
)


@dataclass
class Replacement:
    observer: ObserverBase
    config: PTQConfig
    passes: int


def policy(candidate, target):
    return {
        "name": "replay_" + candidate["name"],
        "target": target,
        "spec": candidate["spec"],
    }


def candidate_stage(stage, candidate, target):
    updated = deepcopy(stage)
    updated["override_policies"] = [
        *(stage.get("override_policies") or []),
        policy(candidate, target),
    ]
    return updated


def resolve_sites(ctx, model, target) -> dict[str, QuantLinear]:
    context = ctx.adapter.build_quant_target_context(ctx.require_model())
    selector = {
        "name": "resolve",
        "target": target,
        "spec": {"kind": "affine", "dtype": "int16"},
    }
    paths = compile_override_policies([selector], specs={}, context=context)
    wanted = {".".join(item.path): int(item.path[-4]) for item in paths}
    owners = {}
    found = set()
    for module in model.modules():
        if not isinstance(module, QuantLinear):
            continue
        path = module.obs_act_in.config_path
        if path not in wanted:
            continue
        if path != f"{module.fp_name}.act_in" or wanted[path] in found:
            raise ValueError(f"Ambiguous Linear owner for {path}")
        found.add(wanted[path])
        owners[path] = module
    if found != set(target["layers"]):
        raise ValueError(
            f"Missing mlp.down_proj.act_in for layers {set(target['layers'])-found}"
        )
    validate_sites(model, owners)
    return owners


def validate_sites(model, owners):
    selected = {m.obs_act_in: path for path, m in owners.items()}
    counts = dict.fromkeys(selected, 0)
    registrations = {obs: 0 for obs in selected}
    for _, item in model.named_modules(remove_duplicate=False):
        if item in selected:
            registrations[item] += 1
    for module in model.modules():
        if not isinstance(module, QuantModuleBase):
            continue
        for dependency in module._freeze_dependencies():
            if dependency in selected:
                raise ValueError(f"Borrowed observer at {selected[dependency]}")
        for source in module.observation_sources():
            obs = source.observer
            if obs not in selected:
                continue
            path = selected[obs]
            counts[obs] += 1
            if (
                not isinstance(source, RuntimeObservationSource)
                or source.site != "act_in"
                or module is not owners[path]
                or obs.name != "act_in"
                or not obs.enabled
                or type(obs)
                not in (
                    MinMaxObserver,
                    MSEObserver,
                    DatasetMSEObserver,
                    MSEMatMulObserver,
                    MSEOCTAVObserver,
                    MXObserver,
                )
                or any(step.requires_grad for step in obs.collection_steps())
            ):
                raise ValueError(f"Unsupported or shared observer at {path}")
    for path, m in owners.items():
        if (
            registrations[m.obs_act_in] != 1
            or counts[m.obs_act_in] != 1
            or len(selected) != len(owners)
        ):
            raise ValueError(f"Shared or uncovered observer at {path}")
        grid = m.obs_weight.require_frozen()
        if not grid.locked or grid.provenance != "imported":
            raise ValueError(f"Expected locked GPTQ weight for {path}")


def scoped_configs(ctx, stage, candidate, target, owners):
    updated = candidate_stage(stage, candidate, target)
    config = PTQStage.build_config(ctx, updated)._with_root_scope()
    spec = quant_spec_from_config(candidate["spec"])
    assert spec is not None
    expected = spec.to_kwargs(
        obs_name="act_in", context="observer_replay", mark_replace=True
    )
    result = {}
    # Creating a child normalizes its entire override subtree. Share common
    # read-only ancestors across targets in the same candidate.
    scopes: dict[tuple[str, ...], PTQConfig] = {(): config}
    for path, owner in owners.items():
        prefix: tuple[str, ...] = ()
        for key in path.split(".")[:-1]:
            child = (*prefix, key)
            if child not in scopes:
                scopes[child] = scopes[prefix].child(key)
            prefix = child
        scoped = scopes[prefix]
        if scoped.get_kwargs("act_in") != expected:
            raise ValueError(f"Conflicting higher-priority override at {path}")
        for key in ("weight", "act_out"):
            if scoped.get_kwargs(key) != owner.qcfg.get_kwargs(
                key
            ) or scoped.get_role_kwargs(key) != owner.qcfg.get_role_kwargs(key):
                raise ValueError(f"Candidate changes {key} at {path}")
        result[path] = scoped
    return result


def replay_linear(
    owner: QuantLinear, config: PTQConfig, inputs: Callable[[], Iterable[torch.Tensor]]
) -> Replacement:
    """Replay exactly one site's CALIB events using the public collection planner."""
    prepared = prepare(owner.module, config, inplace=False).eval()
    local = prepared.wrapped
    local.fp_name = owner.fp_name
    if config._observer_config_path("act_in") != owner.obs_act_in.config_path:
        raise ValueError(f"Invalid observer scope at {owner.fp_name}")
    local.qcfg = config
    for key in ("weight", "act_in", "act_out"):
        obs = local.get_observer(key)
        source = owner.get_observer(key)
        if obs is None or source is None:
            raise ValueError(f"Missing {owner.fp_name}.{key}")
        if key != "act_in" and obs.policy_signature() != source.policy_signature():
            raise ValueError(f"Unexpected policy change at {owner.fp_name}.{key}")
        obs.config_path = source.config_path
    grid = owner.obs_weight.require_frozen()
    if (
        not grid.locked
        or grid.provenance != "imported"
        or grid.observed_shape != tuple(local.module.weight.shape)
    ):
        raise ValueError(f"Invalid locked weight at {owner.fp_name}")
    # Already adjusted for folding during the original handoff.
    local.obs_weight.install_candidate(grid)
    device = local.module.weight.device
    report = calibrate(
        prepared, data_factory=inputs, forward_fn=lambda m, x: m(x.to(device))
    )
    if isinstance(local.obs_act_in, MXObserver) and not report.runtime_passes:
        # In the full model, other layers drive CALIB even when this Linear
        # has no collecting sites. Preserve their ordered shape observations.
        for x in inputs():
            local.obs_act_in.observe_shape_only(x)
    frozen = convert(prepared).wrapped
    validate_frozen_model(frozen)
    frozen.obs_act_in.require_frozen()
    return Replacement(frozen.obs_act_in, config, report.runtime_passes)


@contextmanager
def installed(model, owners, changes):
    """Validate every swap before touching the tree and restore on any exception."""
    if owners.keys() != changes.keys():
        raise ValueError("Incomplete replacement set")
    for path, change in changes.items():
        if change.observer.config_path != path or change.observer.name != "act_in":
            raise ValueError(f"Wrong observer replacement for {path}")
        change.observer.require_frozen()
    baseline = inventory(model)
    token = object()
    marker = "_active_observer_replay"
    if vars(model).setdefault(marker, token) is not token:
        raise RuntimeError("Overlapping or invalidated observer replay")

    def release():
        validate_frozen_model(model)
        if baseline != inventory(model):
            raise RuntimeError("Invalidated replay session after failed rollback")
        del vars(model)[marker]

    with ExitStack() as cleanup:
        cleanup.callback(release)
        for path, owner in owners.items():
            cleanup.callback(setattr, owner, "qcfg", owner.qcfg)
            cleanup.callback(setattr, owner, "obs_act_in", owner.obs_act_in)
            owner.obs_act_in = changes[path].observer
            owner.qcfg = changes[path].config
        validate_frozen_model(model)
        yield
