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

"""Dump every FX pass for a quantized embedding, Q/K projection, and QKᵀ."""

import os
from pathlib import Path

import numpy as np
import tico
import torch
from tico.circle import CircleDocument
from tico.circle.runtime import CircleReferenceRuntime, ExecutionMode
from torch import nn
from torch.nn import functional as F


def fake_quantize_u8(value: torch.Tensor) -> torch.Tensor:
    return torch.fake_quantize_per_tensor_affine(value, 0.25, 3, 0, 255)


class QuantizedQKT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(
            torch.tensor(
                [[1.0, 2.0, 3.0], [0.0, 1.0, 2.0], [2.0, 0.0, 1.0], [1.0, 1.0, 0.0]]
            )
        )
        self.qproj = nn.Linear(3, 2, bias=False)
        self.kproj = nn.Linear(3, 2, bias=False)
        # Q selects the first two embedding features. K selects the last two.
        with torch.no_grad():
            self.qproj.weight.copy_(torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
            self.kproj.weight.copy_(torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))
        self.register_buffer("weight_scales", torch.tensor([0.5, 0.5]))
        self.register_buffer(
            "weight_zero_points", torch.tensor([2, 2], dtype=torch.int32)
        )

    def project(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        weight = torch.fake_quantize_per_channel_affine(
            weight, self.weight_scales, self.weight_zero_points, 0, 0, 255
        )
        return fake_quantize_u8(F.linear(x, weight))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        table = fake_quantize_u8(self.embedding.weight)
        x = fake_quantize_u8(F.embedding(ids, table))
        q = self.project(x, self.qproj.weight)
        k = self.project(x, self.kproj.weight)
        kt = k.transpose(-2, -1)
        scores = q @ kt
        return fake_quantize_u8(scores)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    dump_directory = Path(
        os.environ.setdefault(
            "TICO_FX_PASS_DUMP_DIR", str(project_root / "qkt_fx_dump")
        )
    ).resolve()

    model = QuantizedQKT().eval()
    ids = torch.tensor([[0, 2, 1]], dtype=torch.int32)
    converted = tico.convert(model, (ids,))
    document = CircleDocument.from_bytes(converted.circle_binary)
    if not document.verify().ok:
        raise RuntimeError("Circle structure verification failed")

    runtime = CircleReferenceRuntime(document)
    result = runtime.run((ids.numpy(),), mode=ExecutionMode.FAKE_QUANTIZE)
    (scores,) = result.outputs
    expected = np.array([[[8, 2, 5], [4, 0, 2], [3, 1, 2]]], dtype=np.float32)
    np.testing.assert_array_equal(scores, expected)
    print("Circle operators:", ", ".join(op.name for op in runtime.program.operators))
    print("Scores:", scores.tolist())
    print(f"FX snapshots: {dump_directory}/run_*")


if __name__ == "__main__":
    main()
