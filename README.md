# Climate and Disaster Response: Will the Tweet Filter Work on the Next Disaster?

[![CI](https://github.com/MHKhan50/climate-disaster-response-agents/actions/workflows/ci.yml/badge.svg)](https://github.com/MHKhan50/climate-disaster-response-agents/actions/workflows/ci.yml)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25128645.svg)](https://doi.org/10.5281/zenodo.25128645)

**Responders filter social media for posts that help (damage, people affected, needs). A filter trained on past
disasters is used on a new one. How much worse is it there than the usual random-split score suggests, and how many
labels from the new disaster close the gap?**

Version `0.1.0` · Python 3.9+ · numpy, scikit-learn · CPU, about 8 minutes

## Data
**CrisisLexT26** (Olteanu, Vieweg and Castillo, 2015, CSCW; MIT): 27,933 crowd-labelled tweets from 26 crises of
2012-2013 (floods, earthquakes, typhoons, wildfires, a meteor, haze, and ten human-induced events such as explosions,
train crashes and a building collapse). 60.3% are "related and informative". Informative tweets also carry an
information type (affected individuals, infrastructure and utilities, donations and volunteering, caution and advice,
sympathy, other useful information). Downloaded from the authors' GitHub repository; tweet text is not committed.

## Design
One model (TF-IDF word 1-2 grams and logistic regression), four ways to test it, from optimistic to realistic:

| Setting | What the model has seen |
|---|---|
| random | a 5-fold split over all tweets: the test disaster is in training |
| leave one event out (LOEO) | the other 25 disasters, not this one |
| leave one hazard type out (LOHO) | no disaster of this kind (e.g. no floods when testing floods) |
| LOEO + k | the other 25 disasters plus the first k labelled tweets of the new one (k = 50, 100) |

Tasks: informative or not (AUROC, F1) and the information type of informative tweets (macro-F1). Intervals: paired
bootstrap over the 26 events.

## Results

| Setting | AUROC (pooled) | AUROC (mean over events) | F1 informative | Type macro-F1 |
|---|---|---|---|---|
| random | 0.926 | 0.917 | 0.878 | 0.599 |
| LOEO | 0.847 | 0.850 | 0.819 | 0.502 |
| LOHO | 0.821 | 0.830 | 0.795 | 0.446 |
| LOEO + 50 | 0.874 | 0.869 | 0.830 | 0.515 |
| LOEO + 100 | 0.881 | 0.876 | 0.832 | 0.518 |

![Scores by evaluation setting](figures/generalisation.png)

- Random minus LOEO, AUROC per event: **+0.068 [+0.050, +0.088]**.
- LOEO + 100 minus LOEO: **+0.027 [+0.015, +0.041]**.
- Hardest unseen events: Savar building collapse 0.736, Costa Rica earthquake 0.742, Russian meteor 0.746. Easiest:
  NY train crash 0.955, Typhoon Pablo 0.920.

**What the numbers say**
1. **A random split overstates the filter by about seven AUROC points.** The honest test for a response tool is a
   disaster it has not seen.
2. **A new kind of disaster costs more again.** Without any disaster of the same type in training, AUROC drops to
   0.821 and the type of information is the most fragile (macro-F1 0.599 → 0.446): what counts as "infrastructure" or
   "caution" depends on the hazard.
3. **A hundred early labels recover about a third of the gap** (0.847 → 0.881 against 0.926). Labelling the first
   tweets of a new disaster is worth doing, but it does not replace data from similar past events.
4. **Unusual events are the hardest**, such as a meteor or a building collapse, where the vocabulary of help and damage
   differs from floods and storms, which make up most of the training data.

**Limits.** Tweets from 2012-2013 in English, Spanish, Italian and Portuguese; one bag-of-words model (a multilingual
transformer is the next comparison); the "first k" tweets follow the file order, used as a stand-in for the first
labels collected; crowd labels contain noise.

## Run
```bash
bash scripts/run.sh
```
Output: `results/summary.json`.

## Related work
- Olteanu, Vieweg and Castillo (2015). What to expect when the unexpected happens: social media communications across
  crises. CSCW.
- Imran, Mitra and Castillo (2016). Twitter as a lifeline: human-annotated Twitter corpora for NLP of crisis-related
  messages. LREC.
- Alam et al. (2021). HumAID: human-annotated disaster incidents data from Twitter. ICWSM.

## Licence and citation
Code: MIT. See `CITATION.cff`. CrisisLexT26 keeps its own licence (MIT) and Twitter's terms for tweet content.

## Development

```bash
make install   # dependencies
make test      # unit tests
make lint      # ruff lint and format check
```

Every push runs lint and tests on Python 3.10 and 3.12 (GitHub Actions).

## Authors

**Muzammal Hussain**

Software engineer, data scientist and AI researcher based in Glasgow, United Kingdom (ORCID: [0009-0001-2570-5686](https://orcid.org/0009-0001-2570-5686)).
