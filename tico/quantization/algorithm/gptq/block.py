# Copyright (c) 2024 Intel Corporation
# Copyright (c) 2025 Samsung Electronics Co., Ltd. All Rights Reserved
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

"""Classic GPTQ for one group of projections sharing a calibration replay."""

from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass

import torch
from torch import nn
from tqdm.auto import tqdm

from tico.quantization.algorithm.gptq.gptq import GPTQ, SampleWeightError
from tico.quantization.algorithm.gptq.quant import Quantizer
from tico.quantization.algorithm.gptq.utils import resolve_weight_bits
from tico.quantization.config.gptq import GPTQConfig


@dataclass(frozen=True)
class GPTQTarget:
    """The module receiving the activation may wrap the module owning the weight."""

    name: str
    local_name: str
    execution_module: nn.Module
    weight_module: nn.Module

    def weight_bits(self, config: GPTQConfig) -> int:
        return resolve_weight_bits(
            default_bits=config.weight_bits,
            weight_bits_overrides=config.weight_bits_overrides,
            full_module_name=self.name,
            local_module_name=self.local_name,
        )


class GPTQBlockQuantizer:
    """Collect statistics in one replay, then update all selected weights in place.

    The caller supplies one forward per batch index and owns the input cache,
    device placement and any subsequent forward with the new weights.
    """

    def __init__(self, config: GPTQConfig, num_batches: int):
        self.config = config
        self.num_batches = num_batches
        weights = config.sample_weights
        self.sample_weights: list[float | int | torch.Tensor] | None = None
        if weights is not None:
            if len(weights) < num_batches:
                raise ValueError(
                    f"sample_weights has {len(weights)} entries but "
                    f"{num_batches} calibration batches were captured; "
                    "provide one weight (scalar or per-batch tensor) per batch."
                )
            self.sample_weights = (
                [float(w) for w in weights.tolist()]
                if isinstance(weights, torch.Tensor)
                else list(weights)
            )

    @torch.no_grad()
    def quantize(
        self,
        targets: Sequence[GPTQTarget],
        replay: Callable[[int], object],
        *,
        block_index: int,
        require_observed: bool = False,
    ) -> dict[str, Quantizer]:
        config = self.config
        solvers: dict[str, GPTQ] = {}
        grids = {}
        try:
            for target in targets:
                if target.name in solvers:
                    raise ValueError(f"Duplicate GPTQ target {target.name!r}.")
                solver = GPTQ(target.weight_module)
                solvers[target.name] = solver
                solver.quantizer.configure(
                    bits=target.weight_bits(config),
                    perchannel=config.perchannel,
                    sym=config.symmetric,
                    mse=config.mse,
                    sensitivity=(
                        config.sensitivity.get(target.name)
                        if isinstance(config.sensitivity, dict)
                        else None
                    ),
                    mse_tolerance=config.mse_tolerance,
                    chunk_size=config.chunk_size,
                )

            self._collect(targets, solvers, replay, block_index)
            if require_observed:
                missing = [
                    name for name, solver in solvers.items() if not solver.nsamples
                ]
                if missing:
                    raise ValueError(f"No GPTQ observations for {missing}.")

            for target in targets:
                solver = solvers[target.name]
                if config.verbose:
                    print(
                        f"[Layer {block_index}] {target.local_name} -> Quantizing ..."
                    )
                solver.fasterquant(
                    percdamp=config.percdamp,
                    groupsize=config.groupsize,
                    actorder=config.actorder,
                    static_groups=config.static_groups,
                    verbose=config.verbose,
                    actorder_precision=config.actorder_precision,
                )
                grids[target.name] = solver.quantizer
                solvers.pop(target.name).free()
        finally:
            # Also release Hessians if registration, replay or a later solve fails.
            for solver in solvers.values():
                solver.free()
        return grids

    def _collect(self, targets, solvers, replay, block_index):
        def hook_for(target):
            def collect(_module, inputs, output):
                try:
                    solvers[target.name].add_batch(
                        inputs[0].detach(), output.detach(), weight=weight
                    )
                except SampleWeightError as exc:
                    raise ValueError(
                        f"sample_weights[{batch_idx}] for module "
                        f"{target.local_name!r}: {exc}"
                    ) from exc

            return collect

        with ExitStack() as hooks:
            for target in targets:
                handle = target.execution_module.register_forward_hook(hook_for(target))
                hooks.callback(handle.remove)

            for batch_idx in tqdm(
                range(self.num_batches),
                desc=f"[L{block_index}] collecting",
                leave=False,
                unit="batch",
                disable=not self.config.show_progress,
            ):
                # Every hook fired by this forward sees the same batch weight.
                weight = (
                    self.sample_weights[batch_idx]
                    if self.sample_weights is not None
                    else None
                )
                replay(batch_idx)
