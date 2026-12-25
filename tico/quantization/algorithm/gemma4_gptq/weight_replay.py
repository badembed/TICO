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

"""Local W4 search for a Gemma 4 decoder Linear with one GPTQ collection."""

import math
from copy import copy, deepcopy
from typing import Any

import torch
from torch import nn

from tico.quantization.algorithm.gemma4_gptq.gptq import GPTQ
from tico.quantization.config.gemma4_gptq import Gemma4GPTQConfig


def _energy(weight: torch.Tensor, gram: torch.Tensor) -> float:
    # H is a scaled X.T @ X. Its normalization cancels in the ratio.
    energy = ((weight @ gram) * weight).sum(dtype=torch.float64).item()
    if not math.isfinite(energy) or energy < 0:
        raise ValueError(f"Invalid weight replay output energy: {energy}")
    return energy


@torch.no_grad()
def replay_linear(
    source: GPTQ,
    score: GPTQ,
    config: Gemma4GPTQConfig,
    name: str,
) -> dict[str, Any]:
    """Evaluate independent GPTQ trials and commit only the selected W4 grid."""
    options = config.weight_replay
    assert options is not None
    if not isinstance(source.layer, nn.Linear) or source.quantizer.maxq.item() != 15:
        raise ValueError(f"Weight replay requires a W4 Linear: {name}")
    if source.H is None or score.H is None or not source.nsamples or not score.nsamples:
        raise ValueError(f"Missing fit or scoring observations for {name}")

    baseline = dict(percdamp=config.percdamp, mse=config.mse, actorder=config.actorder)
    if "selected" in options:
        policies = [options["selected"][name]]
    else:
        policies = [baseline, *(dict(baseline, **c) for c in options["candidates"])]

    weight = source.layer.weight
    reference = weight.detach().float()
    energy = _energy(reference, score.H)
    rows: list[dict[str, Any]] = []
    best = None
    best_error = math.inf
    chosen = 0
    for index, policy in enumerate(policies):
        # fasterquant consumes H, updates the quantizer and writes to its layer.
        # Avoid copying module hooks or allocating a random weight on the device.
        trial = copy(source)
        trial.layer = nn.Linear(
            weight.shape[1], weight.shape[0], bias=False, device="meta"
        )
        trial.layer.weight = nn.Parameter(weight.detach().clone(), requires_grad=False)
        trial.H = source.H.clone()
        trial.quantizer = deepcopy(source.quantizer)
        trial.quantizer.mse = policy["mse"]
        trial.fasterquant(
            percdamp=policy["percdamp"], actorder=policy["actorder"], groupsize=-1
        )

        q = trial.quantizer
        if (
            q.maxq.item() != 15
            or not q.perchannel
            or q.scale.shape != (weight.shape[0], 1)
            or q.zero.shape != q.scale.shape
            or not torch.isfinite(q.scale).all()
            or not (q.scale > 0).all()
            or not ((q.zero == q.zero.round()) & (q.zero >= 0) & (q.zero <= 15)).all()
        ):
            raise ValueError(f"Invalid replay W4 grid for {name}")
        error = _energy(trial.layer.weight.float() - reference, score.H)
        # With no reference signal use absolute error and retain ties in order.
        loss = error / energy if energy else error
        if not math.isfinite(loss):
            raise ValueError(f"Invalid replay loss for {name}")
        rows.append(dict(policy=policy, error=loss))
        if index == 0 or (
            loss < best_error
            and loss < rows[0]["error"] * (1 - options.get("min_improvement", 0.0))
        ):
            chosen = index
            best_error = loss
            best = (trial.layer.weight.detach(), q)
        del trial
    assert best is not None
    weight.copy_(best[0])
    source.quantizer = best[1]
    return dict(
        bits=4,
        fit_samples=source.nsamples,
        score_samples=score.nsamples,
        metric="output_nmse" if energy else "output_sse_scaled",
        candidates=rows,
        selected=chosen,
    )
