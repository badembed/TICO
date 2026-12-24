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

"""Independent fixed-input MLP evaluation on frozen QUANT activations."""

import math
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass

import torch

from tico.quantization.algorithm.block_reconstruction.cache import (
    BlockInvocation,
    invoke_block,
    tree_tensor_pairs,
)
from tico.quantization.recipes.debug.layer_replay.cache import digest, tensor_record
from tico.quantization.wrapq.observers.mx import MXObserver
from tico.utils.mx.mx_ops import _shared_exponents


@dataclass
class Errors:
    sse: float = 0
    energy: float = 0
    n: float = 0
    max_abs: float = 0

    def update(self, value, target, mask):
        ((value, target),) = tree_tensor_pairs(value, target)
        if mask.dtype != torch.bool or mask.shape != value.shape[:-1]:
            raise ValueError("Expected boolean token mask matching MLP output")
        reference = target[mask].double()
        delta = value[mask].double() - reference
        if not delta.numel():
            raise ValueError("Empty valid token mask")
        self.sse += delta.square().sum().item()
        self.energy += reference.square().sum().item()
        self.n += delta.numel()
        self.max_abs = max(self.max_abs, delta.abs().max().item())
        if not math.isfinite(self.sse + self.energy):
            raise ValueError("Non-finite MLP error or energy")

    def add(self, other, weight):
        self.n += weight * other.n
        self.sse += weight * other.sse
        self.energy += weight * other.energy
        self.max_abs = max(self.max_abs, other.max_abs)

    def report(self):
        if not self.n:
            raise ValueError("No MLP observations")
        return dict(
            vars(self), mse=self.sse / self.n, nmse=self.sse / (self.energy + 1e-12)
        )


def saturation(obs, x, mask):
    """Count pre-rounding inputs outside the representable range."""
    if isinstance(obs, MXObserver):
        if (
            obs.elem_format != "int8"
            or obs.axis != -1
            or obs.shared_exp_method != "max"
        ):
            raise ValueError("Expected last-axis MXINT8")
        selected = x[mask]
        values = torch.nn.functional.pad(selected, (0, -x.shape[-1] % 32)).reshape(
            -1, 32
        )
        exponent = _shared_exponents(values, axes=[1]).clamp_min(-127)
        # The eager operator uses signed INT8 with six fractional bits.
        outside = (values.abs() > (127 / 64) * 2**exponent).reshape(
            selected.shape[0], -1
        )[:, : x.shape[-1]]
    else:
        state = obs.require_frozen()
        shape = [1] * x.ndim
        if obs.channel_axis is not None:
            shape[obs.channel_axis] = -1
        scale = state.scale.to(x.device).reshape(shape)
        zero = state.zero_point.to(x.device).reshape(shape)
        outside = (
            (x < (obs.dtype.qmin - zero) * scale)
            | (x > (obs.dtype.qmax - zero) * scale)
        )[mask]
    if not torch.isfinite(x[mask]).all():
        raise ValueError("Non-finite down projection input")
    return outside.sum().item(), outside.numel()


@dataclass
class Sample:
    x: torch.Tensor
    baseline: torch.Tensor
    mask: torch.Tensor
    target_off: torch.Tensor | None = None


class BlockCache:
    def __init__(self, plans, limit):
        self.plans = plans
        self.limit = limit
        self.used = 0
        self.samples = {key: [] for plan in plans.values() for key in plan}

    @contextmanager
    def capture(self, blocks, mask):
        seen = set()

        def record(key):
            def hook(module, args, y):
                (x,) = args
                if key in seen or module.get_extra_state()["mode"] != "QUANT":
                    raise ValueError(f"Expected one QUANT call at layer {key}")
                seen.add(key)
                self.used += x.nbytes + 2 * y.nbytes
                if self.used > self.limit:
                    raise ValueError(f"QUANT cache needs at least {self.used} bytes")
                self.samples[key].append(
                    Sample(
                        x.detach().to("cpu", copy=True),
                        y.detach().to("cpu", copy=True),
                        mask,
                    )
                )

            return hook

        with ExitStack() as stack:
            for key in self.samples:
                stack.callback(blocks[key].register_forward_hook(record(key)).remove)
            yield
        if seen != self.samples.keys():
            raise ValueError("Incomplete MLP capture")

    def score(self, blocks, *, baseline=False):
        errors = {}
        counts = {}
        outputs = []
        for key, samples in self.samples.items():
            block = blocks[key]
            owner = block.down_proj.wrapped
            obs = owner.obs_act_in
            device = owner.module.weight.device
            if not obs.fake_quant_enabled:
                raise ValueError("Expected active down_proj.act_in")
            errors[key] = dict(baseline=Errors(), target_off=Errors())
            clipped = total = 0
            for sample in samples:
                invocation = BlockInvocation((sample.x.to(device),))
                if baseline:
                    obs.disable_fake_quant()
                    try:
                        sample.target_off = (
                            invoke_block(block, invocation)
                            .detach()
                            .to("cpu", copy=True)
                        )
                    finally:
                        obs.enable_fake_quant()
                hits = []

                def measure(module, args):
                    hits.append(saturation(obs, args[0], sample.mask.to(device)))

                with owner.register_forward_pre_hook(measure):
                    y = invoke_block(block, invocation).detach().cpu()
                ((hit, n),) = hits
                clipped += hit
                total += n
                if baseline and not torch.equal(y, sample.baseline):
                    raise ValueError(f"Baseline fixed-input mismatch at layer {key}")
                outputs.append((key, tensor_record(y)))
                for reference, stats in errors[key].items():
                    stats.update(y, getattr(sample, reference), sample.mask)
            counts[key] = (clipped, total)

        def aggregate(weights):
            out = {}
            for reference in ("baseline", "target_off"):
                stats = Errors()
                for key, w in weights.items():
                    stats.add(errors[key][reference], w)
                out[reference] = stats.report()
            out["saturation"] = sum(counts[k][0] * w for k, w in weights.items()) / sum(
                counts[k][1] * w for k, w in weights.items()
            )
            return out

        return dict(
            layers={key: aggregate({key: 1}) for key in errors},
            aggregate={
                name: aggregate(weights) for name, weights in self.plans.items()
            },
            output_digest=digest(outputs),
        )
