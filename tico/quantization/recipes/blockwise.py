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

"""Model-owned execution boundaries for layer-wise calibration."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from tico.quantization.algorithm.gptq.block import GPTQTarget


@dataclass(frozen=True)
class CalibrationRegion:
    """One replayable forward. The adapter owns the sample representation.

    For prefix owners with local observers, exclude child subtrees executed
    later. A quantized forward returns the sample for the next region.
    The stage moves its tensors to the CPU between replays.
    """

    module: torch.nn.Module
    forward: Callable[[Any, Any], Any]
    exclude: tuple[torch.nn.Module, ...] = ()
    targets: tuple[GPTQTarget, ...] = ()


@dataclass(frozen=True)
class BlockwisePlan:
    prefix: CalibrationRegion
    blocks: tuple[CalibrationRegion, ...]
    suffix: CalibrationRegion
