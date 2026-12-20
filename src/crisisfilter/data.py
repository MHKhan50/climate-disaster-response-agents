"""CrisisLexT26 (Olteanu, Vieweg and Castillo, 2015, CSCW; MIT licence): about 1,000 crowd-labelled tweets from each of
26 crises of 2012-2013. Downloaded from the authors' GitHub repository into data/; tweet text is never committed."""

from __future__ import annotations

import csv
import subprocess
from pathlib import Path
from typing import Dict, List

REPO = "https://github.com/sajao/CrisisLex.git"
HAZARD = {
    "earthquake": [
        "2012_Costa_Rica_earthquake",
        "2012_Guatemala_earthquake",
        "2012_Italy_earthquakes",
        "2013_Bohol_earthquake",
    ],
    "flood": [
        "2012_Philipinnes_floods",
        "2013_Alberta_floods",
        "2013_Colorado_floods",
        "2013_Manila_floods",
        "2013_Queensland_floods",
        "2013_Sardinia_floods",
    ],
    "typhoon": ["2012_Typhoon_Pablo", "2013_Typhoon_Yolanda"],
    "wildfire": ["2012_Colorado_wildfires", "2013_Australia_bushfire"],
    "other natural": ["2013_Russia_meteor", "2013_Singapore_haze"],
    "human-induced": [
        "2012_Venezuela_refinery",
        "2013_Boston_bombings",
        "2013_Brazil_nightclub_fire",
        "2013_Glasgow_helicopter_crash",
        "2013_LA_airport_shootings",
        "2013_Lac_Megantic_train_crash",
        "2013_NY_train_crash",
        "2013_Savar_building_collapse",
        "2013_Spain_train_crash",
        "2013_West_Texas_explosion",
    ],
}
EVENT_HAZARD = {e: h for h, es in HAZARD.items() for e in es}
INFORMATIVE = "Related and informative"


def fetch(root: str = "data") -> Path:
    p = Path(root) / "CrisisLex"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", "--depth", "1", REPO, str(p)], check=True)
    return p / "data" / "CrisisLexT26"


def load(root: str = "data") -> List[Dict]:
    out = []
    for d in sorted(fetch(root).iterdir()):
        if not d.is_dir():
            continue
        f = next(d.glob("*labeled.csv"))
        with open(f, encoding="utf-8", errors="replace") as fh:
            r = csv.reader(fh)
            next(r)
            for row in r:
                if len(row) < 5:
                    continue
                out.append(
                    {
                        "event": d.name,
                        "hazard": EVENT_HAZARD[d.name],
                        "text": row[1],
                        "source": row[2].strip(),
                        "type": row[3].strip(),
                        "label": row[4].strip(),
                    }
                )
    return out
