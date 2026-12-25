import numpy as np
import pytest

from crisisfilter import data as D
from crisisfilter import labelling as L
from crisisfilter.report import figures


def tweet(text, inf, event):
    return {
        "text": text,
        "label": D.INFORMATIVE if inf else "Not related",
        "type": "Other Useful Information",
        "event": event,
        "hazard": "flood",
    }


def corpus():
    rng = np.random.default_rng(0)
    good = ["road closed flood water", "bridge damaged by storm", "people trapped need rescue", "donate water food"]
    bad = ["love this song", "pizza tonight", "great match today", "happy birthday friend"]
    rows = []
    for e in ("e1", "e2", "e3"):
        for i in range(60):
            inf = bool(rng.random() < 0.5)
            words = good if inf else bad
            rows.append(tweet(f"{words[i % 4]} {e} {i % 7}", inf, e))
    return rows


@pytest.mark.parametrize("strategy", ["first", "random", "uncertainty", "diverse", "event_only"])
def test_choose_returns_k_distinct_pool_indices(strategy):
    rows = corpus()
    pool = [x for x in rows if x["event"] == "e1"]
    base = L._fit([x for x in rows if x["event"] != "e1"])
    idx = L.choose(strategy, pool, 10, base)
    assert len(idx) == 10 and len(set(idx)) == 10 and all(0 <= i < len(pool) for i in idx)
    assert L.choose(strategy, pool, len(pool) + 5, base) == list(range(len(pool)))


def test_unknown_strategy():
    rows = corpus()
    with pytest.raises(ValueError):
        L.choose("magic", rows[:20], 5, L._fit(rows))


def test_run_and_summary(tmp_path):
    per = L.run(corpus(), budgets=(5, 10), seeds=2, log=lambda *_: None)
    assert set(per["none"]) == {"e1", "e2", "e3"}
    s = L.summarise(per, n=200)
    assert "minus_first" in s["uncertainty_10"] and "minus_first" not in s["first_10"]
    assert all(0 <= v["mean_auroc"] <= 1 for v in s.values())
    res = {
        k: {"auroc_mean_over_events": 0.8, "type_macro_f1": 0.5}
        for k in ("random", "loeo", "loho", "loeo_plus_50", "loeo_plus_100")
    }
    res["labelling"] = {"summary": s}
    figures(res, tmp_path)
    assert (tmp_path / "generalisation.png").exists() and (tmp_path / "label_selection.png").exists()
