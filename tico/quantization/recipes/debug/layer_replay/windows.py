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

"""Disjoint WikiText validation documents for screening and development."""

import math
import random
import re
from contextlib import nullcontext

import torch

from tico.quantization.evaluation.vlm_eval_utils import get_dataset
from tico.quantization.recipes.data.dataset_usage import EVALUATION_ROLE
from tico.quantization.recipes.debug.layer_replay.cache import digest, tensor_record
from tico.quantization.recipes.debug.layer_replay.evaluation import now

from tico.quantization.wrapq.utils.metrics import _render_chat_prefix


def documents(rows):
    lines: list[str] = []
    for row in rows:
        text = row["text"].strip()
        if re.fullmatch(r"= [^=]+ =", text):
            if lines:
                yield "\n".join(lines)
            lines = [text]
        elif lines and text:
            lines.append(text)
    if lines:
        yield "\n".join(lines)


def windows(ctx, options):
    rows, _ = get_dataset("wikitext2", role=EVALUATION_ROLE, split="validation", n=-1)
    tokenizer = ctx.processor.tokenizer
    prefix = None
    length = 0
    if ctx.cfg["evaluation"]["ppl"]["mode"] == "chat-prefix":
        text = _render_chat_prefix(ctx.processor, tokenizer)
        prefix = tokenizer(text, return_tensors="pt", add_special_tokens=False)[
            "input_ids"
        ]
        length = prefix.size(1)
        if not 0 < length < options["selection"]["length"]:
            raise ValueError("Chat prefix must leave room for selection content")
    docs = list(dict.fromkeys(documents(rows)))
    # Partition before shuffling so repeated runs can use disjoint documents.
    docs = docs[options.get("fold", 0) :: options.get("folds", 1)]
    random.Random(options["seed"]).shuffle(docs)
    seen = set()
    result = {}
    for phase in ("development", "selection"):
        spec = options[phase]
        group = []
        for text in reversed(docs):
            key = digest(text)
            if key in seen:
                continue
            size = spec["length"] - length
            ids = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=size,
                **({"add_special_tokens": False} if prefix is not None else {}),
            )["input_ids"][:, :size]
            if prefix is not None:
                ids = torch.cat((prefix, ids), dim=1)
            if ids.shape != (1, spec["length"]):
                continue
            seen.add(key)
            group.append((key, ids, length))
            if len(group) == spec["count"]:
                break
        if len(group) != spec["count"]:
            raise ValueError(
                f"Insufficient disjoint WikiText validation documents for {phase}"
            )
        result[phase] = group
    return result


def token_loss(logits, ids, reference=None, *, prefix=0):
    if (
        logits.shape[:2] != ids.shape
        or reference is not None
        and reference.shape != logits.shape
    ):
        raise ValueError("Logit and window shape mismatch")
    loss = kl = 0.0
    for i in range(max(0, prefix - 1), ids.size(1) - 1, 32):
        end = min(i + 32, ids.size(1) - 1)
        logq = logits[:, i:end].double().log_softmax(-1)
        loss -= (
            logq.gather(-1, ids[:, i + 1 : end + 1].to(logq.device).unsqueeze(-1))
            .sum()
            .item()
        )
        if reference is not None:
            logp = reference[:, i:end].to(logq.device).double().log_softmax(-1)
            kl += (logp.exp() * (logp - logq)).sum().item()
    if not math.isfinite(loss) or not math.isfinite(kl):
        raise ValueError("Non-finite window loss or KL")
    return loss, kl


@torch.no_grad()
def evaluate_windows(
    ctx, group, *, cache=None, blocks=None, fp=None, save_limit=None, hash_logits=False
):
    start = now()
    per_document = {}
    kl = tokens = used = 0
    outputs = []
    for key, ids, prefix in group:
        mask = torch.ones_like(ids, dtype=torch.bool)
        with cache.capture(blocks, mask) if cache is not None else nullcontext():
            logits = ctx.require_model()(
                input_ids=ids.to(ctx.device),
                attention_mask=mask.to(ctx.device),
                use_cache=False,
            ).logits
        if save_limit is not None:
            used += logits.nbytes
            if used > save_limit:
                raise ValueError(f"FP logits need at least {used} bytes")
            fp[key] = logits.detach().to("cpu", copy=True)
        reference = fp[key] if fp and save_limit is None else None
        loss, div = token_loss(logits, ids, reference, prefix=prefix)
        if hash_logits:
            outputs.append(tensor_record(fp[key] if save_limit is not None else logits))
        count = ids.numel() - max(1, prefix)
        per_document[key] = loss / count
        kl += div
        tokens += count
        del logits
    result = dict(
        mean_nll=sum(per_document.values()) / len(group),
        scored_tokens=tokens,
        documents=per_document,
        seconds=now() - start,
        forwards=len(group),
    )
    if hash_logits:
        result["logits"] = digest(outputs)
    if fp and save_limit is None:
        result["kl"] = kl / tokens
    if save_limit is not None:
        result["bytes"] = used
    return result
