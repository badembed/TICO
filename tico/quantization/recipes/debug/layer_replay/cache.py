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

"""Ordered, bounded CALIB inputs. A disk cache also owns its frozen baseline."""

import hashlib
import json
from collections.abc import Mapping
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import torch

from tico.quantization.public_interface import QUANTIZER_ATTRIBUTE_NAME

from tico.quantization.recipes.debug.export_regression import _file_sha256 as _file_id
from tico.quantization.wrapq.lifecycle import validate_frozen_model
from tico.quantization.wrapq.observers.base import ObserverBase
from tico.quantization.wrapq.wrappers.quant_module_base import QuantModuleBase


def tensor_record(x):
    data = x.detach().contiguous().reshape(-1).view(torch.uint8)
    digest = hashlib.sha256()
    for chunk in data.split(8 * 1024 * 1024):
        digest.update(chunk.cpu().numpy())
    return dict(
        shape=list(x.shape),
        dtype=str(x.dtype),
        device=str(x.device),
        sha256=digest.hexdigest(),
    )


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def input_id(inputs):
    def record(value):
        if isinstance(value, torch.Tensor):
            return tensor_record(value)
        if isinstance(value, Mapping):
            return {k: record(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [record(v) for v in value]
        return value

    return digest(record(inputs))


def _baseline_keys(model):
    # Parameters already came from W0. Only persist the WrapQ lifecycle state.
    keys: set[str] = set()
    for name, module in model.named_modules(remove_duplicate=False):
        prefix = f"{name}." if name else ""
        if isinstance(module, ObserverBase):
            keys.update(prefix + k for k in module.state_dict())
        elif isinstance(module, QuantModuleBase):
            keys.add(prefix + "_extra_state")
    return keys


class CalibrationCache:
    def __init__(self, owners, batches, steps, options, identity):
        self.owners = owners
        self.limit = options["max_bytes"]
        self.events: list[dict[str, Any]] = []
        self.tensors: list[torch.Tensor] = []
        self.used = 0
        self.cursor = None
        self.calls: dict[str, int] = {}
        self.forward_count = 0
        self.identity = identity
        self.schedule = [
            (i, s) for i in range(len(batches)) for s in (None, *range(steps))
        ]
        self.disk = Path(options["path"]) if options["storage"] == "disk" else None
        self.loading = options.get("mode") == "load"
        tokens = sum(
            b["input_ids"].numel() + steps * b["input_ids"].shape[0] for b in batches
        )
        self.estimate = tokens * sum(
            m.module.in_features * m.module.weight.element_size()
            for m in owners.values()
        )
        if self.estimate > self.limit:
            raise ValueError(
                f"CALIB needs at least {self.estimate} bytes, max_bytes={self.limit}. Reduce layers per group."
            )
        if self.disk and not self.loading:
            self.disk.mkdir(parents=True, exist_ok=False)

    def mark(self, pass_index, request, step):
        if self.cursor is not None:
            self._check_coverage()
        self.cursor = None
        if self.schedule[self.forward_count % len(self.schedule)] != (
            request,
            step,
        ) or pass_index != self.forward_count // len(self.schedule):
            raise ValueError("Unexpected calibration event order")
        self.forward_count += 1
        if pass_index == 0:
            self.cursor = (request, step)
            self.calls = {}

    def _check_coverage(self):
        if self.calls.keys() != self.owners.keys():
            raise ValueError(
                f"Incomplete CALIB capture at {self.cursor}: missing {self.owners.keys()-self.calls.keys()}"
            )

    def capture(self, path, args, kwargs):
        if self.cursor is None:
            return
        x = args[0] if args else kwargs["x"]
        request, step = self.cursor
        index = self.calls.get(path, 0)
        self.calls[path] = index + 1
        self.used += x.numel() * x.element_size()
        if self.used > self.limit:
            raise ValueError(
                f"CALIB needs at least {self.used} bytes, max_bytes={self.limit}"
            )
        snapshot = x.detach().to("cpu", copy=True)
        event = dict(
            site=path,
            batch=request,
            request=request,
            phase="prefill" if step is None else "decode",
            step=step,
            call=index,
            stride=list(x.stride()),
            stored_stride=list(snapshot.stride()),
            shape=list(x.shape),
            dtype=str(x.dtype),
        )
        if self.disk:
            part = self.disk / f"{len(self.events)}.pt"
            torch.save(snapshot, part)
            event["sha256"] = _file_id(part)
        else:
            self.tensors.append(snapshot)
        self.events.append(event)

    def collect(self, ctx, model, stage):
        with ExitStack() as stack:
            for path, owner in self.owners.items():
                hook = owner.register_forward_pre_hook(
                    lambda mod, args, kwargs, key=path: self.capture(key, args, kwargs),
                    with_kwargs=True,
                )
                stack.callback(hook.remove)
            report = ctx.adapter.calibrate_prepared_model(
                ctx, model, stage, on_forward=self.mark
            )
        if self.cursor is not None:
            self._check_coverage()
        if (
            not self.events
            or self.forward_count != len(self.schedule) * report.runtime_passes
        ):
            raise ValueError("Incomplete CALIB capture")
        return report.runtime_passes

    def inputs(self, path):
        for i, event in enumerate(self.events):
            if event["site"] != path:
                continue
            if self.disk:
                part = self.disk / f"{i}.pt"
                if _file_id(part) != event["sha256"]:
                    raise ValueError(f"Damaged CALIB part {i}")
                value = torch.load(part, weights_only=True, map_location="cpu")
            else:
                value = self.tensors[i]
            if (
                list(value.shape) != event["shape"]
                or str(value.dtype) != event["dtype"]
                or list(value.stride()) != event["stored_stride"]
            ):
                raise ValueError(f"CALIB tensor mismatch at {path} event {i}")
            yield value

    def publish(self, model):
        if not self.disk:
            return
        state = model.state_dict()
        path = self.disk / "baseline.pt"
        torch.save({k: state[k] for k in _baseline_keys(model)}, path)
        payload = dict(
            identity=self.identity,
            baseline=_file_id(path),
            events=self.events,
            used=self.used,
        )
        temporary = self.disk / "pending.json"
        temporary.write_text(json.dumps(dict(payload, checksum=digest(payload))))
        temporary.replace(self.disk / "manifest.json")

    def restore(self, model):
        assert self.disk is not None
        data = json.loads((self.disk / "manifest.json").read_text())
        checksum = data.pop("checksum")
        path = self.disk / "baseline.pt"
        if (
            checksum != digest(data)
            or data["identity"] != self.identity
            or _file_id(path) != data["baseline"]
        ):
            raise ValueError("Incompatible or damaged CALIB cache or baseline")
        self.events = data["events"]
        if not self.events or data["used"] > self.limit:
            raise ValueError("Empty or oversized CALIB cache")
        for key in self.owners:
            actual = [
                (e["request"], e["step"])
                for e in self.events
                if e["site"] == key and e["call"] == 0
            ]
            if actual != self.schedule:
                raise ValueError(f"Incomplete CALIB sequence for {key}")
            self.used += sum(x.numel() * x.element_size() for x in self.inputs(key))
        if self.used != data["used"]:
            raise ValueError("Incorrect CALIB byte count")
        saved = torch.load(path, weights_only=True, map_location="cpu")
        if saved.keys() != _baseline_keys(model):
            raise ValueError("Incompatible frozen observer inventory")
        state = model.state_dict()
        state.update(saved)
        model.load_state_dict(state, strict=True)
        validate_frozen_model(model)
        delattr(model, QUANTIZER_ATTRIBUTE_NAME)
        return model.eval()
