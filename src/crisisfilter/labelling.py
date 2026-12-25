"""Which tweets of a new disaster should be labelled first?

For every event, half of its tweets (a fixed random half) are held out as the test set; the other half is the pool
from which a responder can label ``k`` tweets. Every strategy is scored on the same held-out half, so the strategies
are directly comparable. The model is always trained on all other events plus the ``k`` chosen tweets.

Strategies
  none         no labels from the new event (leave one event out)
  first        the first k tweets in crawl order (what happens if you label as they arrive)
  random       k tweets at random (mean of 3 seeds)
  uncertainty  the k pool tweets whose predicted probability is closest to 0.5 under the no-label model
  diverse      one tweet per k-means cluster of the pool (TF-IDF space), the one nearest each centre
  event_only   a model trained on the k first tweets alone, with no past disasters (shows what past data is worth)
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import roc_auc_score

from . import data as D
from .run import Model, clean

STRATEGIES = ("first", "random", "uncertainty", "diverse", "event_only")


def _auc(model: Model, test: List[dict]) -> float:
    y = np.array([x["label"] == D.INFORMATIVE for x in test])
    if not 0 < y.sum() < len(y):
        return float("nan")
    return float(roc_auc_score(y, model.proba([clean(x["text"]) for x in test])[:, 1]))


def _fit(rows: List[dict]) -> Model:
    return Model().fit([clean(x["text"]) for x in rows], np.array([x["label"] == D.INFORMATIVE for x in rows]))


def choose(strategy: str, pool: List[dict], k: int, base: Model, seed: int = 0) -> List[int]:
    if k >= len(pool):
        return list(range(len(pool)))
    if strategy in ("first", "event_only"):
        return list(range(k))
    if strategy == "random":
        return list(np.random.default_rng(seed).choice(len(pool), k, replace=False))
    if strategy == "uncertainty":
        p = base.proba([clean(x["text"]) for x in pool])[:, 1]
        return list(np.argsort(np.abs(p - 0.5), kind="stable")[:k])
    if strategy == "diverse":
        X = base.X([clean(x["text"]) for x in pool])
        km = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=3, batch_size=1024).fit(X)
        d = km.transform(X)
        picked: List[int] = []
        for c in range(k):
            for i in np.argsort(d[:, c]):
                if i not in picked:
                    picked.append(int(i))
                    break
        return picked
    raise ValueError(strategy)


def run(rows: List[dict], budgets=(25, 50, 100, 200), seeds: int = 3, log=print) -> Dict:
    events = sorted({x["event"] for x in rows})
    out = {"none": {}, **{f"{s}_{k}": {} for s in STRATEGIES for k in budgets}}
    for e in events:
        ev = [x for x in rows if x["event"] == e]  # crawl order
        rng = np.random.default_rng(0)
        test_idx = set(rng.permutation(len(ev))[: len(ev) // 2].tolist())
        test = [x for i, x in enumerate(ev) if i in test_idx]
        pool = [x for i, x in enumerate(ev) if i not in test_idx]
        past = [x for x in rows if x["event"] != e]
        base = _fit(past)
        out["none"][e] = _auc(base, test)
        for k in budgets:
            for s in STRATEGIES:
                if s == "event_only":
                    lab = [pool[i] for i in choose(s, pool, k, base)]
                    y = [x["label"] == D.INFORMATIVE for x in lab]
                    out[f"{s}_{k}"][e] = _auc(_fit(lab), test) if 0 < sum(y) < len(y) else float("nan")
                    continue
                runs = range(seeds) if s == "random" else [0]
                aucs = [_auc(_fit(past + [pool[i] for i in choose(s, pool, k, base, seed)]), test) for seed in runs]
                out[f"{s}_{k}"][e] = float(np.nanmean(aucs))
        kmax = max(budgets)
        log(
            f"  {e}: none {out['none'][e]:.3f}  first_{kmax} {out[f'first_{kmax}'][e]:.3f}  "
            f"uncertainty_{kmax} {out[f'uncertainty_{kmax}'][e]:.3f}"
        )
    return out


def summarise(per_event: Dict[str, Dict[str, float]], n: int = 2000, seed: int = 0) -> Dict:
    """Mean per-event AUROC for each setting, and paired bootstrap intervals against 'first' at the same budget."""
    res = {}
    rng = np.random.default_rng(seed)
    for name, d in per_event.items():
        v = np.array([x for x in d.values() if not np.isnan(x)])
        res[name] = {"mean_auroc": float(v.mean()), "events": int(len(v))}
    for name in per_event:
        if name == "none" or name.startswith("first_"):
            continue
        k = name.rsplit("_", 1)[1]
        a, b = per_event[f"first_{k}"], per_event[name]
        ev = [e for e in a if not (np.isnan(a[e]) or np.isnan(b[e]))]
        diff = np.array([b[e] - a[e] for e in ev])
        m = diff[rng.integers(0, len(diff), (n, len(diff)))].mean(1)
        res[name]["minus_first"] = [float(diff.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]
    return res
