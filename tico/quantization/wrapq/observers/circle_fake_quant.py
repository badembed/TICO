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

"""UINT8 fake quantization with Circle QUANTIZE's halfway rounding."""

import torch
from torch.library import custom_op, register_autograd, register_fake


def round_half_away_from_zero(value: torch.Tensor) -> torch.Tensor:
    """Round tensor values with the Circle QUANTIZE halfway rule."""
    integral = torch.trunc(value)
    fractional = value - integral
    return integral + torch.where(
        fractional.abs() >= 0.5, fractional.sign(), 0.0
    )


@custom_op("tico::circle_fake_quantize_per_tensor", mutates_args=())
def circle_fake_quantize_per_tensor(
    input: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor,
    quant_min: int,
    quant_max: int,
) -> torch.Tensor:
    if (quant_min, quant_max) != (0, 255):
        raise ValueError("Circle fake quantization currently supports UINT8 only")
    rounded = round_half_away_from_zero(input / scale)
    codes = (rounded + zero_point).clamp(quant_min, quant_max)
    return (codes - zero_point) * scale


@register_fake("tico::circle_fake_quantize_per_tensor")
def _circle_fake_quantize_per_tensor_fake(
    input: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor,
    quant_min: int,
    quant_max: int,
) -> torch.Tensor:
    return torch.empty_like(input)


def _setup_context(ctx, inputs, output) -> None:
    input, scale, zero_point, _, _ = inputs
    ctx.save_for_backward(input, scale, zero_point)
    ctx.quant_min = inputs[3]
    ctx.quant_max = inputs[4]


def _backward(ctx, grad_output: torch.Tensor):
    input, scale, zero_point = ctx.saved_tensors
    codes = round_half_away_from_zero(input / scale) + zero_point
    mask = (codes >= ctx.quant_min) & (codes <= ctx.quant_max)
    return grad_output * mask, None, None, None, None


register_autograd(
    "tico::circle_fake_quantize_per_tensor",
    _backward,
    setup_context=_setup_context,
)
