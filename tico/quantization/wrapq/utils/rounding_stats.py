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

"""Measure local affine rounding differences on frozen WrapQ activations."""

import csv
from collections.abc import Iterable
from pathlib import Path

import torch

from tico.quantization.wrapq.observers.affine_base import AffineObserverBase
from tico.quantization.wrapq.observers.base import ObserverBase
from tico.quantization.wrapq.observers.identity import IdentityObserver
from tico.quantization.wrapq.wrappers.quant_module_base import QuantModuleBase


_CHUNK_ELEMENTS = 1 << 20


class _Totals:
    def __init__(self, device: torch.device):
        # Keep reductions on device until CSV generation to avoid GPU syncs.
        self.elements = 0
        self.counts = torch.zeros(3, dtype=torch.int64, device=device)
        dtype = torch.float32 if device.type == "mps" else torch.float64
        self.errors = torch.zeros(2, dtype=dtype, device=device)

    def add(
        self, obs: AffineObserverBase, x: torch.Tensor, output: torch.Tensor
    ) -> None:
        scale = obs._cached_scale.to(device=x.device, dtype=torch.float32)
        zp = obs._cached_zp.to(device=x.device, dtype=torch.float32)
        if obs.channel_axis is not None:
            shape = [1] * x.ndim
            shape[obs.channel_axis] = -1
            scale = scale.reshape(shape)
            zp = zp.reshape(shape)

        # Bound temporary storage for attention matrices. Split expanded views
        # together so a chunk can also cover a subset of the channels.
        tensors = torch.broadcast_tensors(x, output, scale, zp)
        if x.numel() <= _CHUNK_ELEMENTS:
            self._add_chunk(obs, *tensors)
            return
        axis = max(range(x.ndim), key=lambda i: x.size(i))
        size = max(1, _CHUNK_ELEMENTS // (x.numel() // x.size(axis)))
        for chunk in zip(*(t.split(size, dim=axis) for t in tensors)):
            self._add_chunk(obs, *chunk)

    def _add_chunk(
        self,
        obs: AffineObserverBase,
        x: torch.Tensor,
        output: torch.Tensor,
        scale: torch.Tensor,
        zp: torch.Tensor,
    ) -> None:
        # Share the FP32 quotient to isolate just the tie-breaking rule.
        scaled = x.float() / scale
        ties = scaled.frac().abs() == 0.5
        even = scaled.round()
        away = torch.where(ties, scaled.trunc() + scaled.sign(), even)
        qmin, qmax = obs.dtype.qmin, obs.dtype.qmax
        even_codes = (even + zp).clamp(qmin, qmax)
        away_codes = (away + zp).clamp(qmin, qmax)
        even_output = (even_codes - zp) * scale
        away_output = (away_codes - zp) * scale

        # Compare the actual forward result separately: PyTorch may multiply
        # by a reciprocal instead of dividing, or use a different precision.
        self.elements += x.numel()
        self.counts += torch.stack(
            [ties.sum(), (even_codes != away_codes).sum(), (output != away_output).sum()]
        )
        self.errors += torch.stack(
            [
                (even_output - away_output).square().sum(dtype=self.errors.dtype),
                (output - away_output).square().sum(dtype=self.errors.dtype),
            ]
        )

    def row(self, name: str, obs: AffineObserverBase) -> dict[str, object]:
        ties, mismatches, output_mismatches = self.counts.tolist()
        mse, output_mse = (self.errors / self.elements).tolist()
        return {
            "observer": name,
            "dtype": str(obs.dtype),
            "elements": self.elements,
            "ties": ties,
            "tie_pct": 100 * ties / self.elements,
            "code_mismatches": mismatches,
            "code_mismatch_pct": 100 * mismatches / self.elements,
            "mse": mse,
            "wrapq_output_mismatch_pct": 100 * output_mismatches / self.elements,
            "wrapq_output_mse": output_mse,
        }


@torch.no_grad()
def collect_rounding_stats(
    model: torch.nn.Module, batches: Iterable[torch.Tensor], path: Path
) -> None:
    """Run frozen WrapQ forwards and write one CSV row per active affine observer."""
    totals: dict[AffineObserverBase, _Totals] = {}

    def record(obs: ObserverBase, x: torch.Tensor, output: torch.Tensor) -> None:
        if not isinstance(obs, AffineObserverBase) or isinstance(obs, IdentityObserver):
            return
        if not x.numel():
            return
        if obs not in totals:
            totals[obs] = _Totals(x.device)
        totals[obs].add(obs, x, output)

    names = {module: name for name, module in model.named_modules()}
    wrappers = [m for m in names if isinstance(m, QuantModuleBase)]
    if any(m._activation_hook is not None for m in wrappers):
        raise RuntimeError("An activation hook is already active on this model.")
    try:
        for wrapper in wrappers:
            wrapper._activation_hook = record
        for batch in batches:
            model(batch)
    finally:
        for wrapper in wrappers:
            wrapper._activation_hook = None

    if not totals:
        raise ValueError(
            "No affine activations were measured. Check the calibration inputs "
            "and enable an affine activation dtype such as --linear_io_qdtype uint8."
        )

    rows = [stats.row(names[obs], obs) for obs, stats in totals.items()]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
