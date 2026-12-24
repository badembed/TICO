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


"""Opt-in Gemma 4 causal LM adapter for text quantization and replay."""

from types import SimpleNamespace
from typing import Any, Mapping

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from tico.quantization.config.gemma4_builders import build_gemma4_ptq_config
from tico.quantization.evaluation.vlm_eval_utils import DATASETS
from tico.quantization.recipes.adapters import register_adapter
from tico.quantization.recipes.adapters.gemma4 import Gemma4Adapter
from tico.quantization.recipes.context import RecipeContext
from tico.quantization.recipes.data.dataset_config import normalize_mixed_dataset_config
from tico.quantization.recipes.evaluation.selection import (
    get_selected_evaluation_targets,
)
from tico.quantization.recipes.override_policies import (
    COMMON_LINEAR_MODULES,
    ComponentQuantTargetInfo,
    QuantTargetResolverContext,
)
from tico.quantization.recipes.sequence_length import model_context_length
from tico.quantization.recipes.utils import (
    quant_spec_from_config,
    torch_dtype_from_name,
)
from tico.quantization.wrapq.wrappers.gemma4.embedding_scale_fusion import (
    fuse_gemma4_ple_embedding_scale,
    gemma4_ple_scale_fusion_enabled,
)
from tico.quantization.wrapq.wrappers.gemma4.utils import assert_gemma4_dense_no_moe


class Gemma4TextAdapter(Gemma4Adapter):
    """Use Gemma4ForCausalLM with the existing Gemma 4 replay hooks."""

    evaluation_targets = frozenset({"ppl", "cached_nll"})

    def validate_evaluation_config(self, cfg: Mapping[str, Any]) -> None:
        super().validate_evaluation_config(cfg)
        evaluation = cfg.get("evaluation") or {}
        if evaluation.get("enabled") and not get_selected_evaluation_targets(
            evaluation
        ):
            raise ValueError(
                "gemma4_text requires evaluation.selected_tasks with ppl or cached_nll"
            )

    def load_model(self, ctx: RecipeContext) -> RecipeContext:
        model = ctx.cfg["model"]
        runtime = ctx.cfg.get("runtime", {})
        ctx.device = torch.device(runtime.get("device", "cpu"))
        ctx.dtype = torch_dtype_from_name(runtime.get("dtype", "float32"))
        name = model["name_or_path"]
        device_map = runtime.get("device_map")
        # Record the effective default for the inherited W0 contract.
        model.setdefault("trust_remote_code", False)
        options = dict(
            revision=model.get("revision"),
            cache_dir=model.get("cache_dir"),
            token=model.get("hf_token"),
            trust_remote_code=bool(model["trust_remote_code"]),
        )
        ctx.tokenizer = AutoTokenizer.from_pretrained(name, **options)
        # The shared calibration, scoring and checkpoint code expects a processor.
        ctx.processor = SimpleNamespace(
            tokenizer=ctx.tokenizer,
            chat_template=getattr(ctx.tokenizer, "chat_template", None),
        )
        ctx.model = AutoModelForCausalLM.from_pretrained(
            name,
            dtype=ctx.dtype,
            device_map=str(ctx.device) if device_map is None else device_map,
            **options,
        ).eval()
        if ctx.model.config.model_type != "gemma4_text":
            raise ValueError("gemma4_text requires a Gemma4ForCausalLM checkpoint")
        assert_gemma4_dense_no_moe(ctx.model)
        self._disable_cache(ctx.model)
        if gemma4_ple_scale_fusion_enabled(ctx.cfg.get("model_args", {})):
            ctx.artifacts["gemma4_ple_scale_fused_modules"] = (
                fuse_gemma4_ple_embedding_scale(ctx.model)
            )
        ctx.artifacts["pretrained_context_length"] = model_context_length(ctx.model)
        return ctx

    def get_calibration_contract(self, ctx: RecipeContext) -> Mapping[str, Any]:
        return {
            "version": 1,
            "family": self.family,
            "model": ctx.cfg["model"]["name_or_path"],
            "model_revision": ctx.cfg["model"].get("revision"),
            "preprocessing": "gemma4_text",
        }

    def build_calibration_inputs(self, ctx: RecipeContext) -> list[dict]:
        calib = ctx.cfg.get("calibration", {})
        datasets = calib.get("datasets")
        if not datasets:
            raise ValueError(
                "gemma4_text requires text sources in calibration.datasets"
            )
        sources = normalize_mixed_dataset_config(
            datasets, int(calib.get("n_samples", 128))
        )
        for name in sources:
            if not DATASETS.get(name, {}).get("is_text_only"):
                raise ValueError(
                    f"gemma4_text requires a text calibration dataset, got {name!r}"
                )
        return super().build_calibration_inputs(ctx)

    def build_ptq_config(self, ctx: RecipeContext, stage_cfg: Mapping[str, Any]):
        return build_gemma4_ptq_config(
            num_text_layers=ctx.require_model().config.num_hidden_layers,
            num_vision_layers=0,
            model_args=ctx.cfg.get("model_args", {}),
            activation=quant_spec_from_config(stage_cfg.get("activation", "int16")),
            weight=quant_spec_from_config(stage_cfg.get("weight")),
            linear_weight=quant_spec_from_config(stage_cfg.get("linear_weight")),
            embedding_weight=quant_spec_from_config(stage_cfg.get("embedding_weight")),
            lm_head_weight=quant_spec_from_config(stage_cfg.get("lm_head_weight")),
            norm_weight=quant_spec_from_config(stage_cfg.get("norm_weight")),
            strict_wrap=bool(stage_cfg.get("strict_wrap", True)),
        )

    def build_quant_target_context(self, model: Any) -> QuantTargetResolverContext:
        return QuantTargetResolverContext(
            components={
                "text": ComponentQuantTargetInfo(
                    name="text",
                    layer_path_prefixes=(("model", "layers"),),
                    num_layers=len(model.model.layers),
                    op_aliases={"linear": COMMON_LINEAR_MODULES},
                )
            }
        )

    def export(self, ctx: RecipeContext) -> None:
        export = ctx.cfg.get("export", {})
        if export.get("enabled") and set(export.get("artifacts", [])) - {
            "ptq_checkpoint",
            "checkpoint",
        }:
            raise ValueError("gemma4_text supports PTQ checkpoint export only")
        super().export(ctx)


_ADAPTER = Gemma4TextAdapter()


def register() -> None:
    """Register the same adapter instance on each explicit extension load."""
    register_adapter("gemma4_text", _ADAPTER)
