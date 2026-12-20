from crisisfilter import data as D
from crisisfilter.run import boot_events, clean, scores


def test_every_event_has_a_hazard():
    assert len(D.EVENT_HAZARD) == 26 and set(D.EVENT_HAZARD.values()) == set(D.HAZARD)


def test_clean_masks_urls_and_users():
    assert clean("RT @Bob: flood here http://t.co/x") == "rt @user: flood here http"


def test_scores_run_end_to_end():
    mk = lambda t, inf, ty, e: {"text": t, "label": D.INFORMATIVE if inf else "Not related", "type": ty, "event": e}
    tr = [
        mk("road closed flood water rising", 1, "Infrastructure and utilities", "a"),
        mk("donate blood at red cross", 1, "Donations and volunteering", "a"),
        mk("i love pizza tonight", 0, "Not labeled", "a"),
    ] * 4
    te = [
        mk("bridge closed by flood water", 1, "Infrastructure and utilities", "b"),
        mk("pizza party", 0, "Not labeled", "b"),
    ]
    r = scores(tr, te)
    assert r["p"][0] > r["p"][1] and r["type_pred"] == ["Infrastructure and utilities"]


def test_boot_events_sign():
    d, (lo, hi) = boot_events({"a": 0.5, "b": 0.6}, {"a": 0.7, "b": 0.8})
    assert abs(d - 0.2) < 1e-9 and lo <= d <= hi
