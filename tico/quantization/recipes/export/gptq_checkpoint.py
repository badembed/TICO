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

"""Versioned post-GPTQ state for a freshly loaded, materialized model."""

import hashlib
import json
import tempfile
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import torch

from tico.quantization.recipes.context import RecipeContext

_KIND = "tico.gptq"
_VERSION = 1


@dataclass(frozen=True)
class GPTQGrid:
    """Only the attributes consumed by the PTQ handoff."""

    maxq: torch.Tensor
    perchannel: bool
    scale: torch.Tensor
    zero: torch.Tensor


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _identity(ctx: RecipeContext) -> dict[str, Any]:
    contract = ctx.adapter.gptq_checkpoint_contract(ctx)
    adapter = type(ctx.adapter)
    model = type(ctx.require_model())
    return {
        "family": ctx.adapter.family,
        "adapter": f"{adapter.__module__}.{adapter.__qualname__}",
        "model": ctx.cfg["model"]["name_or_path"],
        "class": f"{model.__module__}.{model.__qualname__}",
        "dtype": str(ctx.dtype),
        "revision": contract.get("revision"),
        "ple_fusion": contract.get("ple_fusion"),
        "architecture": _digest(contract["architecture"]),
        "preprocessing": _digest(contract),
    }


def _aliases(state: dict[str, torch.Tensor]) -> dict[str, str]:
    owners: dict[tuple[torch.device, int], str] = {}
    aliases = {}
    for key, value in state.items():
        if (
            not isinstance(value, torch.Tensor)
            or value.is_meta
            or value.layout != torch.strided
        ):
            raise ValueError(f"Expected materialized GPTQ tensor for {key}")
        if value.numel():
            owner = owners.setdefault(
                (value.device, value.untyped_storage().data_ptr()), key
            )
            if owner != key:
                aliases[key] = owner
    return aliases


def _content_id(
    metadata: dict[str, Any], state: dict[str, torch.Tensor], grids: dict[str, Any]
) -> str:
    """Bound host staging memory even for a multi-GiB GPU embedding."""
    digest = hashlib.sha256(_digest(metadata).encode())

    def update(tensor: torch.Tensor) -> None:
        digest.update(str((tensor.dtype, tuple(tensor.shape))).encode())
        flat = tensor.detach().contiguous().view(-1).view(torch.uint8)
        for chunk in flat.split(16 * 1024 * 1024):
            digest.update(chunk.cpu().numpy())

    for name in sorted(state):
        digest.update(name.encode())
        update(state[name])
    for name in sorted(grids):
        grid = grids[name]
        digest.update(name.encode())
        digest.update(bytes([grid["perchannel"]]))
        for key in ("maxq", "scale", "zero"):
            update(grid[key])
    return digest.hexdigest()


def source_digest(model: torch.nn.Module) -> str:
    """Fingerprint the materialized native state before any GPTQ mutation."""
    return _content_id({"stage": "native"}, model.state_dict(), {})


def verify_native_source(ctx: RecipeContext) -> str:
    """Require the original FP weights only for native reference measurements."""
    expected = ctx.artifacts["gptq_preflight"].get("source_digest")
    if not expected:
        raise ValueError(
            "GPTQ checkpoint has no native source digest. Save W0 again for FP scoring."
        )
    if source_digest(ctx.require_model()) != expected:
        raise ValueError("Native FP weights mismatch with GPTQ checkpoint source")
    return expected


def _validate_grids(model: torch.nn.Module, shapes: Any, grids: Any) -> None:
    if (
        not isinstance(shapes, dict)
        or not isinstance(grids, dict)
        or not grids
        or grids.keys() != shapes.keys()
    ):
        raise ValueError("Empty or incomplete GPTQ quantizer table")
    modules = dict(model.named_modules())
    for name, row in grids.items():
        module = modules.get(name)
        if not isinstance(module, torch.nn.Linear) or shapes[name] != list(
            module.weight.shape
        ):
            raise ValueError(f"Invalid GPTQ Linear owner or weight shape: {name}")
        if not isinstance(row, dict) or set(row) != {
            "maxq",
            "perchannel",
            "scale",
            "zero",
        }:
            raise ValueError(f"Invalid GPTQ grid schema: {name}")
        grid = GPTQGrid(**row)
        maxq, scale, zero = grid.maxq, grid.scale, grid.zero
        if (
            not isinstance(maxq, torch.Tensor)
            or maxq.dtype != torch.int64
            or maxq.ndim != 0
            or maxq.item() not in (15, 255)
            or not isinstance(grid.perchannel, bool)
        ):
            raise ValueError(f"Expected unsigned GPTQ W4/W8 grid: {name}")
        channels = module.out_features
        for key, tensor in (("scale", scale), ("zero", zero)):
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.dtype != torch.float32
                or tensor.numel()
                not in ({channels} if grid.perchannel else {1, channels})
                or any(dim != 1 for dim in tensor.shape[1:])
                or not torch.isfinite(tensor).all()
                or (not grid.perchannel and not (tensor == tensor.flatten()[0]).all())
            ):
                raise ValueError(f"Invalid GPTQ {key}: {name}")
        if not (scale > 0).all():
            raise ValueError(f"Non-positive GPTQ scale: {name}")
        if not ((zero == zero.round()) & (zero >= 0) & (zero <= maxq.item())).all():
            raise ValueError(f"Invalid GPTQ zero point: {name}")


def _record(ctx: RecipeContext, path: Path, status: str, data: dict[str, Any]) -> None:
    print(f"[GPTQ] {status} {path} (id={data['id']}, grids={len(data['modules'])})")
    ctx.artifacts["gptq_checkpoint"] = {
        "path": str(path),
        "status": status,
        "id": data["id"],
        "expected_names": sorted(data["modules"]),
        "gptq": data["gptq"],
        "gptq_calibration": data["calibration"],
    }


def save_gptq_checkpoint(
    ctx: RecipeContext,
    path: Path,
    config: Any,
    calibration: dict[str, Any],
    *,
    native_digest: str | None = None,
) -> None:
    """Publish W0 only after the complete quantizer inventory has been checked."""
    model = ctx.require_model()
    if config.groupsize != -1:
        raise ValueError("GPTQ checkpoint v1 requires groupsize=-1")
    state = model.state_dict()
    grids = {
        name: dict(
            maxq=q.maxq.detach(),
            perchannel=q.perchannel,
            scale=q.scale.detach(),
            zero=q.zero.detach(),
        )
        for name, q in getattr(model, "quantizers", {}).items()
    }
    shapes = {
        name: list(module.weight.shape)
        for name, module in model.named_modules()
        if name in grids and isinstance(module, torch.nn.Linear)
    }
    _validate_grids(model, shapes, grids)
    # Never serialize sensitivity tensors, input samples or the source recipe.
    params = {
        f.name: getattr(config, f.name)
        for f in fields(config)
        if f.name not in {"sensitivity", "sample_weights"}
    }
    # Preserve existing W0 identifiers for recipes without a search.
    if params.get("weight_replay") is None:
        params.pop("weight_replay", None)
    if params.get("cache_dtype") is not None:
        params["cache_dtype"] = str(params["cache_dtype"])
    identity = _identity(ctx)
    if native_digest is not None:
        identity["source_digest"] = native_digest
    metadata = dict(
        kind=_KIND,
        version=_VERSION,
        identity=identity,
        gptq=params,
        calibration=calibration,
        modules=shapes,
        aliases=_aliases(state),
    )
    data = dict(
        metadata,
        id=_content_id(metadata, state, grids),
        state_dict=state,
        quantizers=grids,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            torch.save(data, stream)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    _record(ctx, path, "saved", data)


def _read_checkpoint(path: Path) -> dict[str, Any]:
    """Map tensor storage lazily so preflight can inspect just the metadata."""
    data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (
        not isinstance(data, dict)
        or data.get("kind") != _KIND
        or type(data.get("version")) is not int
        or data["version"] != _VERSION
    ):
        raise ValueError("Unsupported GPTQ checkpoint kind or version")
    if set(data) != {
        "kind",
        "version",
        "identity",
        "gptq",
        "calibration",
        "modules",
        "aliases",
        "id",
        "state_dict",
        "quantizers",
    }:
        raise ValueError("Invalid GPTQ checkpoint schema")
    if not isinstance(data["gptq"], dict) or data["gptq"].get("groupsize") != -1:
        raise ValueError("GPTQ checkpoint v1 requires groupsize=-1")
    params = data["gptq"]
    calibration = data["calibration"]
    if (
        params.get("weight_bits") not in (4, 8)
        or not isinstance(params.get("weight_bits_overrides"), dict)
        or not isinstance(params.get("perchannel"), bool)
        or not isinstance(calibration, dict)
        or not isinstance(calibration.get("datasets"), list)
        or not isinstance(calibration.get("seed"), int)
    ):
        raise ValueError("Invalid GPTQ configuration or calibration provenance")
    return data


def checkpoint_provenance(path: Path) -> dict[str, Any]:
    data = _read_checkpoint(path)
    return {
        "id": data["id"],
        "calibration": data["calibration"],
        "source_digest": data["identity"].get("source_digest"),
    }


def load_gptq_checkpoint(ctx: RecipeContext, path: Path) -> None:
    """Verify the whole artifact before updating any parameter in the fresh model."""
    data = _read_checkpoint(path)
    preflight = ctx.artifacts.get("gptq_preflight")
    if preflight and (
        preflight["id"] != data["id"]
        or preflight["calibration"] != data["calibration"]
        or preflight.get("source_digest") != data["identity"].get("source_digest")
    ):
        raise ValueError("GPTQ checkpoint changed after dataset preflight")
    params = data["gptq"]
    # Loading W0 replaces the fresh weights. Native reference scoring verifies
    # their digest separately, before running the unquantized model.
    identity = dict(data["identity"])
    identity.pop("source_digest", None)
    if identity != _identity(ctx):
        raise ValueError(
            "GPTQ checkpoint model, architecture, dtype or preprocessing mismatch"
        )
    model = ctx.require_model()
    target = model.state_dict()
    state = data.pop("state_dict")
    if not isinstance(state, dict) or state.keys() != target.keys():
        raise ValueError("GPTQ state_dict keys mismatch")
    if _aliases(state) != data["aliases"] or _aliases(target) != data["aliases"]:
        raise ValueError("GPTQ tied weight aliases mismatch")
    for name, value in state.items():
        dest = target[name]
        if (value.dtype, value.shape, value.stride(), value.storage_offset()) != (
            dest.dtype,
            dest.shape,
            dest.stride(),
            dest.storage_offset(),
        ):
            raise ValueError(f"GPTQ dtype, shape or layout mismatch: {name}")
    grids = data.pop("quantizers")
    _validate_grids(model, data["modules"], grids)
    if any(row["perchannel"] != params["perchannel"] for row in grids.values()):
        raise ValueError("GPTQ grid granularity mismatch")
    identifier = data.pop("id")
    if identifier != _content_id(data, state, grids):
        raise ValueError("GPTQ checkpoint content mismatch")
    data["id"] = identifier
    # Keep only independent grids on each owner's device after releasing the map.
    restored = {}
    for name, row in grids.items():
        device = model.get_submodule(name).weight.device
        restored[name] = GPTQGrid(
            maxq=row["maxq"].to(device, copy=True),
            perchannel=row["perchannel"],
            scale=row["scale"].to(device, copy=True),
            zero=row["zero"].to(device, copy=True),
        )
    model.load_state_dict(state, strict=True)
    model.quantizers = restored
    _record(ctx, path, "loaded", data)
