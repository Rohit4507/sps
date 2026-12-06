# Problem A — Reconciler

## Run the matcher

Requirements: Linux/POSIX and Python 3.8+. **Inference uses only the Python standard library, runs offline, and does not require downloading a model or installing ML packages.** The portable model is included as `matcher.json`.

```sh
cd problem_a
./run.sh data/register_a.csv data/register_b.csv matches.csv
python3 check_format.py matches.csv
```

The full supplied inputs (50,000 records per register) completed in **85.6 seconds** on the development machine using one process/core. The run emitted 28,883 pairs; the format checker confirmed 28,883 unique pairs. Runtime varies by CPU, so the measured run is not a guarantee on slower hardware.

## Reproduce validation / retrain

The provided labels fit the pair model. Optional development dependencies are NumPy and scikit-learn; these are not needed for inference:

```sh
python3 -m pip install numpy scikit-learn
python3 evaluate_sample.py
```

Retraining reports grouped five-fold out-of-fold metrics by A record, selects the operating threshold from those predictions, and writes a model trained on all labeled sample rows. `claims.json` records that estimate. Pooled threshold selection can be mildly optimistic; hidden-test performance may differ.

## Matching design

1. **Candidate generation:** standard-library inverted indexes use informative name tokens, five-character name prefixes, exact normalized addresses, shared address-number tokens, and exact incorporation dates. Each candidate retains a bitmask identifying which routes retrieved it.
2. **Shortlisting and reranking:** a cheap token/address score reduces the block to 40 candidates. IDF-weighted word and character-trigram cosine similarities rerank that shortlist, alongside address-token similarity and exact-address agreement.
3. **Within-query evidence:** the classifier receives the word- and character-similarity ranks and gaps within the shortlist, overall candidate rank/gap, and the number of independent retrieval routes that found the pair. Other pair features cover name/address overlap, address numbers, jurisdiction, city, dates, and missing values.
4. **Pair classification:** a compact histogram-gradient-boosted model scores the best 10 candidates per A record. Its trees are exported to portable JSON and evaluated with pure Python.
5. **Decision:** a sample-validated probability threshold of 0.45 is applied. Multiple B matches per A are permitted; there is **no one-to-one constraint** and no target-ownership decoding.

The grouped five-fold out-of-fold estimate is precision 0.9729, recall 0.8708, F1 0.9190 (1,476 predicted pairs, 1,436 true positives, 1,649 labeled pairs). This is a sample-specific estimate, not a hidden-test guarantee.
