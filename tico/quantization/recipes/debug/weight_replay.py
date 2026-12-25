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

"""Inspect per-Linear GPTQ choices and retain the selected W0 for PTQ."""

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from tico.quantization.recipes.config import stage_name_matches
from tico.quantization.recipes.runner import QuantizationRunner


def run_weight_replay(cfg: dict[str, Any], output: Path) -> None:
    """Run one sequential search. Publish a compact policy with no model secrets."""
    config = deepcopy(cfg)
    stages = [stage for stage in config["pipeline"] if stage.get("enabled", True)]
    if len(stages) != 1 or not stage_name_matches(stages[0]["name"], "gptq"):
        raise ValueError("Weight replay expects one enabled GPTQ stage")
    stage = stages[0]
    options = stage.get("weight_replay")
    if not isinstance(options, dict) or not options.get("candidates"):
        raise ValueError("Expected weight_replay.candidates on the GPTQ stage")
    if (
        "checkpoint" in stage
        or config.get("evaluation", {}).get("enabled")
        or config.get("export", {}).get("enabled")
    ):
        raise ValueError(
            "Weight replay owns W0. Omit checkpoint and disable evaluation and export"
        )
    output.mkdir(parents=True, exist_ok=False)
    stage["checkpoint"] = {"mode": "save", "path": str(output / "w0.pt")}
    # Keep the runner's effective recipe next to the generated checkpoint.
    config["export"] = {"enabled": False, "output_dir": str(output)}
    ctx = QuantizationRunner().run(config)
    results = ctx.artifacts["weight_replay"]
    selected = {
        name: row["candidates"][row["selected"]]["policy"]
        for name, row in results.items()
    }
    fixed = dict(selected=selected, holdout_batches=options.get("holdout_batches", 0))
    (output / "selected.json").write_text(json.dumps(fixed, allow_nan=False))
    report = dict(
        status="complete", w0=ctx.artifacts["gptq_checkpoint"]["id"], modules=results
    )
    (output / "study.json").write_text(json.dumps(report, indent=2, allow_nan=False))
