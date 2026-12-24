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

"""Optional native FP output sensitivities for held-out MLP replay."""

import math
from contextlib import ExitStack
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from tico.quantization.algorithm.block_reconstruction.cache import (
    BlockInvocation,
    invoke_block,
)
from tico.quantization.recipes.debug.layer_replay.evaluation import now
from tico.quantization.recipes.debug.layer_replay.mlp import Errors


def validate_gradient_options(options):
    if not isinstance(options, dict) or set(options) - {
        "max_bytes",
        "probes",
        "metric",
    }:
        raise ValueError(
            "Expected gradient_scoring with max_bytes, optional probes and metric"
        )
    limit = options.get("max_bytes")
    probes = options.get("probes", 0)
    if (
        type(limit) is not int
        or limit <= 0
        or type(probes) is not int
        or not 0 <= probes <= 4
    ):
        raise ValueError("Expected positive gradient max_bytes and 0 to 4 probes")
    if options.get("metric", "seq_grad2") not in {
        "native_nmse",
        "signed",
        "abs_grad",
        "seq_grad2",
        *(f"vjp_{i}" for i in range(1, probes + 1)),
    }:
        raise ValueError("Unsupported gradient metric or insufficient probes")


@dataclass
class Boundary:
    key: int
    x: torch.Tensor
    y: torch.Tensor
    g: torch.Tensor
    probes: tuple[torch.Tensor, ...]


@dataclass
class Batch:
    boundaries: list[Boundary]
    mask: torch.Tensor
    targets: int
    nll: float
    used: int


def _cpu(t):
    return t.detach().to("cpu", copy=True)


def _sample(logits, generator):
    # Draw only at scored positions. Keep the same prefixes in every probe.
    return torch.cat(
        [
            torch.multinomial(
                chunk.detach().cpu().softmax(-1), 1, generator=generator
            ).flatten()
            for chunk in logits.split(32)
        ]
    ).to(logits.device)


@torch.enable_grad()
def capture_batch(model, blocks, ids, mask, targets, *, limit, probes, generator):
    """Return owned CPU tensors only. The first boundary starts the live graph."""
    if (
        model.training
        or not blocks
        or any(p.grad is not None for p in model.parameters())
    ):
        raise ValueError(
            "Expected eval model, selected MLPs and no parameter gradients"
        )
    if (
        mask.dtype != torch.bool
        or targets.dtype != torch.bool
        or mask.shape != ids.shape
        or targets.shape != ids.shape
    ):
        raise ValueError(
            "Expected boolean activation and target masks matching token IDs"
        )
    valid = mask[:, :-1] & mask[:, 1:] & targets[:, 1:]
    if not valid.any(dim=1).all():
        raise ValueError("Each sequence needs a scored target")
    calls = []
    used = mask.nbytes

    def hook(key):
        def record(module, args, y):
            nonlocal used
            (x,) = args
            if x.shape[:2] != ids.shape or y.shape[:2] != ids.shape:
                raise ValueError(f"Invalid boundary at {key}")
            used += x.nbytes + (2 + probes) * y.nbytes
            if used > limit:
                raise ValueError(
                    f"Gradient cache needs at least {used} bytes for this batch"
                )
            if not calls:
                y = y.detach().requires_grad_(True)
            elif not y.requires_grad:
                raise RuntimeError(f"Disconnected native gradient graph at {key}")
            calls.append((key, _cpu(x), y))
            return y

        return record

    with ExitStack() as stack:
        for p in model.parameters():
            if p.requires_grad:
                stack.callback(p.requires_grad_, True)
                p.requires_grad_(False)
        for key, block in blocks.items():
            stack.callback(block.register_forward_hook(hook(key)).remove)
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        if {k for k, _, _ in calls} != blocks.keys() or not logits.requires_grad:
            raise RuntimeError("Incomplete or disconnected native MLP graph")
        active = valid.to(logits.device)
        scores = logits[:, :-1][active]
        if scores.dtype in (torch.float16, torch.bfloat16):
            scores = scores.float()
        labels = ids[:, 1:][valid].to(scores.device)
        outputs = [y for _, _, y in calls]
        derivatives = []
        for i in range(probes + 1):
            loss = F.cross_entropy(
                scores,
                labels if i == 0 else _sample(scores, generator),
                reduction="sum",
            )
            if not torch.isfinite(loss):
                raise ValueError("Non-finite native loss")
            if i == 0:
                nll = loss.item()
            grads = torch.autograd.grad(loss, outputs, retain_graph=i < probes)
            if not all(torch.isfinite(g).all() for g in grads):
                raise ValueError("Non-finite MLP gradient")
            derivatives.append([_cpu(g) for g in grads])
            del grads
        if any(p.grad is not None for p in model.parameters()):
            raise RuntimeError("Native replay accumulated parameter gradients")
        events = [
            Boundary(
                key, x, _cpu(y), derivatives[0][i], tuple(d[i] for d in derivatives[1:])
            )
            for i, (key, x, y) in enumerate(calls)
        ]
    return Batch(events, _cpu(mask), int(valid.sum()), nll, used)


def collect(ctx, group, options, layers, seed):
    start = now()
    model = ctx.require_model()
    blocks = ctx.adapter.native_replay_mlps(model, layers)
    batches = []
    used = 0
    probes = options.get("probes", 0)
    for index, (_, ids, prefix) in enumerate(group):
        # Extra probes on one document must not change the first draw on another.
        generator = torch.Generator().manual_seed((seed + index) % (2**63))
        ids = ids.to(ctx.device)
        mask = torch.ones_like(ids, dtype=torch.bool)
        targets = mask.clone()
        targets[:, :prefix] = False
        batch = capture_batch(
            model,
            blocks,
            ids,
            mask,
            targets,
            limit=options["max_bytes"] - used,
            probes=probes,
            generator=generator,
        )
        used += batch.used
        batches.append(batch)
    return batches, dict(
        reference="native_fp",
        seconds=now() - start,
        bytes=used,
        forwards=len(batches),
        backwards=len(batches) * (probes + 1),
        targets=sum(b.targets for b in batches),
        nll_sum=sum(b.nll for b in batches),
        calls=sum(len(b.boundaries) for b in batches),
        layers=sorted(blocks),
    )


@torch.no_grad()
def score(batches, blocks):
    """Combine simultaneous boundary perturbations before squaring each sequence VJP."""
    start = now()
    errors = Errors()
    totals = dict(signed=0.0, abs_grad=0.0, seq_grad2=0.0)
    targets = 0
    probes = len(batches[0].boundaries[0].probes)
    quadratic = torch.zeros(probes, dtype=torch.float64)
    for batch in batches:
        targets += batch.targets
        projections = torch.zeros((probes, len(batch.mask)), dtype=torch.float64)
        for event in batch.boundaries:
            block = blocks[event.key]
            device = next(block.parameters()).device
            value = invoke_block(block, BlockInvocation((event.x.to(device),))).cpu()
            errors.update(value, event.y, batch.mask)
            delta = value.double() - event.y.double()
            delta = delta.masked_fill(~batch.mask.unsqueeze(-1), 0.0)
            g = event.g.double()
            totals["signed"] += (g * delta).sum().item()
            totals["abs_grad"] += (g.abs() * delta.square()).sum().item()
            totals["seq_grad2"] += (g * delta).square().sum().item()
            for index, v in enumerate(event.probes):
                projections[index] += (v.double() * delta).flatten(1).sum(1)
        quadratic += projections.square().sum(1) / 2
    for n in range(1, probes + 1):
        totals[f"vjp_{n}"] = quadratic[:n].mean().item()
    if not all(math.isfinite(v) for v in totals.values()):
        raise ValueError("Non-finite sensitivity score")
    metrics = {k: v / targets for k, v in totals.items()}
    metrics["native_nmse"] = errors.report()["nmse"]
    return dict(
        scores=metrics,
        sums=totals,
        targets=targets,
        errors=errors.report(),
        probe_sums=quadratic.tolist(),
        seconds=now() - start,
    )
