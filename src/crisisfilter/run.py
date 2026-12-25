"""Three ways to evaluate the same filter, from optimistic to realistic:
  random   5-fold split over all tweets (the event is seen in training)
  loeo     leave one event out (a new disaster of a known kind)
  loho     leave one hazard type out (a new kind of disaster)
plus warm start: LOEO with the first k labelled tweets of the new event added to training.

Tasks: (1) informative or not (AUROC, F1); (2) among informative tweets, the information type (macro-F1).
Model: TF-IDF (word 1-2 grams) and logistic regression."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from . import __version__
from . import data as D

URL = re.compile(r"https?://\S+")
USER = re.compile(r"@\w+")


def clean(t: str) -> str:
    return USER.sub("@user", URL.sub("http", t)).lower()


class Model:
    def fit(self, texts, y):
        self.w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        X = self.w.fit_transform(texts)
        self.m = LogisticRegression(
            C=4, max_iter=3000, class_weight="balanced", solver="liblinear" if len(set(y)) == 2 else "lbfgs"
        ).fit(X, y)
        return self

    def X(self, texts):
        return self.w.transform(texts)

    def proba(self, texts):
        return self.m.predict_proba(self.X(texts))

    def predict(self, texts):
        return self.m.predict(self.X(texts))


def scores(tr, te):
    """Fit both tasks on tr, score on te. Returns per-tweet outputs for later pooling."""
    t_tr = [clean(x["text"]) for x in tr]
    t_te = [clean(x["text"]) for x in te]
    yb = np.array([x["label"] == D.INFORMATIVE for x in tr])
    p = Model().fit(t_tr, yb).proba(t_te)[:, 1]
    inf_tr = [i for i, x in enumerate(tr) if x["label"] == D.INFORMATIVE and x["type"] != "Not labeled"]
    inf_te = [i for i, x in enumerate(te) if x["label"] == D.INFORMATIVE and x["type"] != "Not labeled"]
    mt = Model().fit([t_tr[i] for i in inf_tr], [tr[i]["type"] for i in inf_tr])
    return {
        "p": p,
        "y": np.array([x["label"] == D.INFORMATIVE for x in te]),
        "type_pred": list(mt.predict([t_te[i] for i in inf_te])),
        "type_true": [te[i]["type"] for i in inf_te],
        "event": [x["event"] for x in te],
    }


def summarise(parts):
    p = np.concatenate([r["p"] for r in parts])
    y = np.concatenate([r["y"] for r in parts])
    ev = sum([r["event"] for r in parts], [])
    tp = sum([r["type_pred"] for r in parts], [])
    tt = sum([r["type_true"] for r in parts], [])
    per_event_auc = {}
    for e in sorted(set(ev)):
        m = np.array([x == e for x in ev])
        if 0 < y[m].sum() < m.sum():
            per_event_auc[e] = float(roc_auc_score(y[m], p[m]))
    return {
        "auroc_pooled": float(roc_auc_score(y, p)),
        "auroc_mean_over_events": float(np.mean(list(per_event_auc.values()))),
        "f1_informative": float(f1_score(y, p >= 0.5)),
        "type_macro_f1": float(f1_score(tt, tp, average="macro")),
        "per_event_auroc": per_event_auc,
    }


def boot_events(a: dict, b: dict, n=2000, seed=0):
    """Paired bootstrap over events of the per-event AUROC difference b - a."""
    ev = sorted(set(a) & set(b))
    d = np.array([b[e] - a[e] for e in ev])
    r = np.random.default_rng(seed)
    m = d[r.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(prog="crisisfilter", description=__doc__)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--skip-labelling", action="store_true", help="skip the label-selection study (~30 min)")
    ap.add_argument("--version", action="version", version=__version__)
    a = ap.parse_args(argv)
    rows = D.load(a.data)
    res = {
        "n_tweets": len(rows),
        "n_events": len({x["event"] for x in rows}),
        "share_informative": float(np.mean([x["label"] == D.INFORMATIVE for x in rows])),
    }
    y = np.array([x["label"] == D.INFORMATIVE for x in rows])
    parts = []
    for i, j in StratifiedKFold(5, shuffle=True, random_state=0).split(rows, y):
        parts.append(scores([rows[k] for k in i], [rows[k] for k in j]))
    res["random"] = summarise(parts)
    print("random", res["random"]["auroc_pooled"], flush=True)
    events = sorted({x["event"] for x in rows})
    res["loeo"] = summarise(
        [scores([x for x in rows if x["event"] != e], [x for x in rows if x["event"] == e]) for e in events]
    )
    print("loeo", res["loeo"]["auroc_pooled"], flush=True)
    res["loho"] = summarise(
        [scores([x for x in rows if x["hazard"] != h], [x for x in rows if x["hazard"] == h]) for h in D.HAZARD]
    )
    print("loho", res["loho"]["auroc_pooled"], flush=True)
    for k in (50, 100):
        parts = []
        for e in events:
            ev = [
                x for x in rows if x["event"] == e
            ]  # file order is the crawl order; the first k stand for early labels
            parts.append(scores([x for x in rows if x["event"] != e] + ev[:k], ev[k:]))
        res[f"loeo_plus_{k}"] = summarise(parts)
        print(f"loeo+{k}", res[f"loeo_plus_{k}"]["auroc_pooled"], flush=True)
    res["diff_random_minus_loeo"] = boot_events(res["loeo"]["per_event_auroc"], res["random"]["per_event_auroc"])
    res["diff_loeo_plus_100_minus_loeo"] = boot_events(
        res["loeo"]["per_event_auroc"], res["loeo_plus_100"]["per_event_auroc"]
    )
    res["version"] = __version__
    if not a.skip_labelling:
        from . import labelling

        per_event = labelling.run(rows)
        res["labelling"] = {"summary": labelling.summarise(per_event), "per_event": per_event}
    Path(a.out).mkdir(exist_ok=True)
    Path(a.out, "summary.json").write_text(json.dumps(res, indent=1))
    from .report import figures

    figures(res, Path(a.figures))
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)}, indent=1))
    for k in ("random", "loeo", "loho", "loeo_plus_50", "loeo_plus_100"):
        r = res[k]
        print(
            k,
            round(r["auroc_pooled"], 3),
            round(r["auroc_mean_over_events"], 3),
            round(r["f1_informative"], 3),
            round(r["type_macro_f1"], 3),
        )
    return res


if __name__ == "__main__":
    main()
