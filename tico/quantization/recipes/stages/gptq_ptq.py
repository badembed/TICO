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

"""Interleave classic GPTQ and WrapQ calibration in adapter execution order."""

from typing import Any, Mapping

import torch
from tqdm.auto import tqdm

from tico.quantization import convert, prepare
from tico.quantization.algorithm.gptq.block import GPTQBlockQuantizer
from tico.quantization.config.gptq import GPTQConfig
from tico.quantization.recipes.blockwise import BlockwisePlan, CalibrationRegion
from tico.quantization.recipes.context import RecipeContext
from tico.quantization.recipes.qparams import inject_gptq_qparams
from tico.quantization.recipes.stages.base import Stage
from tico.quantization.recipes.stages.ptq import resolve_ptq_config
from tico.quantization.wrapq.calibration import blockwise_collection, run_calibration
from tico.quantization.wrapq.lifecycle import freeze_qparams, suspend_observation
from tico.quantization.wrapq.observers.affine_base import AffineObserverBase
from tico.quantization.wrapq.observers.base import ObserverBase
from tico.quantization.wrapq.qscheme import QScheme
from tico.utils.utils import move_to_device


def _validate_plan(plan: BlockwisePlan, config: GPTQConfig) -> None:
    """Reject incompatible targets before the first in-place weight update."""
    if not plan.blocks:
        raise ValueError("Joint GPTQ requires at least one decoder block.")
    names = set()
    weights = set()
    for index, block in enumerate(plan.blocks):
        if not block.targets:
            raise ValueError(f"Block {index} has no GPTQ targets.")
        for target in block.targets:
            weight = target.weight_module.weight
            if target.name in names or id(weight) in weights:
                raise ValueError(f"Repeated GPTQ target or weight: {target.name}.")
            names.add(target.name)
            weights.add(id(weight))
            obs = getattr(target.execution_module, "obs_weight", None)
            if (
                not isinstance(obs, AffineObserverBase)
                or obs.qscheme != QScheme.PER_CHANNEL_ASYMM
                or obs.channel_axis != 0
                or obs.dtype.signed
                or obs.dtype.bits != target.weight_bits(config)
                or not obs.fake_quant_enabled
            ):
                raise ValueError(
                    f"{target.name} requires a matching unsigned per-channel "
                    "affine weight observer on axis 0."
                )


def _calibrate(region: CalibrationRegion, batches: list[Any]):
    return run_calibration(
        region.module,
        data_factory=lambda: iter(batches),
        forward_fn=region.forward,
        exclude=region.exclude,
    )


def _freeze_and_replay(region: CalibrationRegion, batches: list[Any]) -> None:
    freeze_qparams(region.module, exclude=region.exclude)
    for i, batch in enumerate(batches):
        batches[i] = move_to_device(region.forward(region.module, batch), "cpu")


class JointGPTQPTQStage(Stage):
    name = "gptq_ptq"
    requires_calibration_inputs = True

    @staticmethod
    def resolve_config(
        cfg: Mapping[str, Any], stage_cfg: Mapping[str, Any]
    ) -> tuple[GPTQConfig, Mapping[str, Any]]:
        gptq_cfg = stage_cfg.get("gptq")
        ptq_cfg = stage_cfg.get("ptq")
        if not isinstance(gptq_cfg, Mapping) or not isinstance(ptq_cfg, Mapping):
            raise ValueError("gptq_ptq requires gptq and ptq mappings.")
        if ptq_cfg.get("reuse_gptq_qparams", True) is not True:
            raise ValueError("gptq_ptq requires reuse_gptq_qparams=true.")
        if ptq_cfg.get(
            "decode_calibration_steps",
            cfg.get("calibration", {}).get("decode_steps", 0),
        ):
            raise ValueError("gptq_ptq supports prefill only.")
        if "enabled" in gptq_cfg or "enabled" in ptq_cfg:
            raise ValueError("Set enabled on gptq_ptq, not on its nested settings.")
        options = dict(gptq_cfg)
        options.setdefault(
            "show_progress", cfg.get("runtime", {}).get("show_progress", True)
        )
        if options.pop("variant", "default") != "default":
            raise ValueError("gptq_ptq supports only the classic GPTQ variant.")
        config = GPTQConfig(**options)
        config.validate()
        if config.mse not in (None, "mse", "mse_for_gptq"):
            raise ValueError("gptq_ptq supports mse, mse_for_gptq or no MSE search.")
        if (
            config.groupsize != -1
            or not config.perchannel
            or config.quantize_lm_head
            or config.use_orig_model_inference
        ):
            raise ValueError(
                "gptq_ptq requires perchannel=true, groupsize=-1, "
                "quantize_lm_head=false and use_orig_model_inference=false."
            )

        return config, ptq_cfg

    @torch.no_grad()
    def run(self, ctx: RecipeContext, stage_cfg: Mapping[str, Any]) -> RecipeContext:
        build_plan = getattr(ctx.adapter, "build_blockwise_plan", None)
        if not callable(build_plan):
            raise ValueError(
                "gptq_ptq requires an adapter with build_blockwise_plan()."
            )
        if not ctx.calibration_inputs:
            raise ValueError("gptq_ptq requires nonempty calibration inputs.")
        config, ptq_cfg = self.resolve_config(ctx.cfg, stage_cfg)
        batches = list(ctx.calibration_inputs)
        driver = GPTQBlockQuantizer(config, len(batches))
        source = ctx.require_model()
        if len({p.device for p in source.parameters()}) > 1:
            raise ValueError("gptq_ptq requires a single-device model.")
        model = prepare(source, resolve_ptq_config(ctx, ptq_cfg)).eval()
        if any(
            step.requires_grad
            for obs in model.modules()
            if isinstance(obs, ObserverBase)
            for step in obs.collection_plan()
        ):
            raise ValueError("gptq_ptq does not support gradient calibration.")
        plan = build_plan(ctx, model)
        _validate_plan(plan, config)

        with blockwise_collection(model):
            reports = [_calibrate(plan.prefix, batches)]
            _freeze_and_replay(plan.prefix, batches)

            for index, block in enumerate(
                tqdm(
                    plan.blocks,
                    desc="Joint GPTQ + PTQ",
                    unit="block",
                    disable=not config.show_progress,
                )
            ):
                with suspend_observation(block.module):
                    grids = driver.quantize(
                        block.targets,
                        replay=lambda i: block.forward(block.module, batches[i]),
                        block_index=index,
                        require_observed=True,
                    )
                inject_gptq_qparams(block.module, grids, source_domain="prepared")
                del grids
                reports.append(_calibrate(block, batches))
                _freeze_and_replay(block, batches)

            reports.append(_calibrate(plan.suffix, batches))
        ctx.model = convert(model)
        ctx.artifacts["gptq_ptq_reports"] = reports
        return ctx
