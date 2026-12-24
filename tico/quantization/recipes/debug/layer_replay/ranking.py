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

"""Rank distinct numerical grids, retaining ties in prediction and outcome."""

import math
from itertools import combinations


def _ranks(values):
    return [1 + sum(y < x for y in values) + (values.count(x) - 1) / 2 for x in values]


def rank_report(scores, development):
    if scores.keys() != development.keys() or any(
        not math.isfinite(x) for x in [*scores.values(), *development.values()]
    ):
        raise ValueError("Expected complete finite paired scores")
    order = sorted(scores, key=lambda k: (scores[k], k))
    result = dict(
        order=order,
        spearman=None,
        kendall_tau_b=None,
        hit_at_3=None,
        recall_at_3=None,
        regret_at_1=None,
        regret_at_3=None,
        relative_ppl_at_1=None,
        relative_ppl_at_3=None,
    )
    if not order:
        return result
    x = _ranks([scores[k] for k in order])
    y = _ranks([development[k] for k in order])
    mid = (len(order) + 1) / 2
    denom = math.sqrt(sum((v - mid) ** 2 for v in x) * sum((v - mid) ** 2 for v in y))
    if denom:
        result["spearman"] = sum((a - mid) * (b - mid) for a, b in zip(x, y)) / denom
        count = nx = ny = 0
        for i, j in combinations(range(len(order)), 2):
            nx += x[i] != x[j]
            ny += y[i] != y[j]
            count += (x[i] < x[j]) * ((y[i] < y[j]) - (y[i] > y[j]))
        result["kendall_tau_b"] = count / math.sqrt(nx * ny)
    best = min(development.values())
    actual = sorted(order, key=lambda k: (development[k], k))[:3]
    result["hit_at_3"] = any(development[k] == best for k in order[:3])
    result["recall_at_3"] = len(set(order[:3]) & set(actual)) / len(actual)
    for n in (1, 3):
        regret = min(development[k] for k in order[:n]) - best
        result[f"regret_at_{n}"] = regret
        result[f"relative_ppl_at_{n}"] = math.expm1(regret)
    return result


def plans(roles, budget):
    """Return layer -> population weight for three coverage policies."""
    keys = sorted(roles)
    if not keys or budget < 1:
        raise ValueError("Need positive coverage and nonempty layers")

    def uniform(items, n):
        return [items[round(i * (len(items) - 1) / max(n - 1, 1))] for i in range(n)]

    size = min(budget, len(keys))
    groups = {}
    for key in keys:
        groups.setdefault(tuple(roles[key]), []).append(key)
    if len(groups) > size:
        raise ValueError(
            f"Need at least {len(groups)} representatives to cover all strata"
        )
    counts = dict.fromkeys(groups, 1)
    for _ in range(size - len(groups)):
        group = max(groups, key=lambda k: len(groups[k]) / counts[k])
        counts[group] += 1
    return dict(
        first={k: 1 for k in keys[:2]},
        uniform={k: 1 for k in uniform(keys, size)},
        stratified={
            k: len(items) / counts[g]
            for g, items in groups.items()
            for k in uniform(items, counts[g])
        },
    )


def summarize(rows, shortlist):
    """Use long NLL only for retrospective comparison."""
    dev = {k: r["development"]["mean_nll"] for k, r in rows.items()}
    short = {k: r["selection"]["mean_nll"] for k, r in rows.items()}
    ranks = {"short": rank_report(short, dev)}
    if all("kl" in r["selection"] for r in rows.values()):
        ranks["kl"] = rank_report(
            {k: r["selection"]["kl"] for k, r in rows.items()}, dev
        )
    methods = {}
    for plan in ("first", "uniform", "stratified"):
        methods[plan] = {
            k: r["local"]["aggregate"][plan]["target_off"]["nmse"]
            for k, r in rows.items()
        }
    first = next(iter(rows.values()))
    if "gradient" in first:
        for metric in first["gradient"]["scores"]:
            methods[metric] = {
                k: r["gradient"]["scores"][metric] for k, r in rows.items()
            }
    for plan, scores in methods.items():
        ranks[plan] = rank_report(scores, dev)
        pool = ranks[plan]["order"][:shortlist]
        # Lexicographic stages prevent rejected candidates from entering the top K.
        keys = {k: (0, short[k]) if k in pool else (1, scores[k]) for k in scores}
        ordered = sorted(set(keys.values()))
        ranks[plan + "_cascade"] = rank_report(
            {k: ordered.index(v) for k, v in keys.items()}, dev
        )
    return ranks
