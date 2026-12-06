# Problem A — Reconciler

## Run the matcher

Requirements: Linux/POSIX and Python 3.8+. **Inference has no third-party dependencies and needs no internet.** The exported `matcher.json` is included.

```sh
chmod +x run.sh                 # only if the executable bit was lost
./run.sh register_a.csv register_b.csv matches.csv
python3 check_format.py matches.csv
```

The supplied data and checker are included in `data/` and this directory. The output is UTF-8 CSV with exactly two columns per row and no header. The full supplied 50k-by-50k inputs ran in about 76 seconds on the development machine; runtime varies by CPU.

## Reproduce validation / retrain

The provided labels are used to fit the pair model. `train_model.py` reports grouped 5-fold out-of-fold metrics by A record, selects the score threshold from those predictions, then writes a new `matcher.json` trained on all labeled sample rows. To rerun it, install these optional development packages on a machine with package access:

```sh
python3 -m pip install numpy scikit-learn
python3 evaluate_sample.py
```

This retraining step is not needed to run `run.sh`; inference remains standard-library-only and offline. `claims.json` reports the grouped out-of-fold estimate, not the optimistic score from predicting the same labeled records used for fitting.

## Approach and trade-offs

The matcher uses blocking with informative name tokens, short token prefixes, exact addresses, address numbers, and exact incorporation dates. It first shortlists 40 blocked candidates, reranks them with IDF-weighted word and character-trigram name similarity, address-token similarity, and exact-address agreement, then classifies the best 12. Pair features also include normalized name similarity, token/name overlap, address and number agreement, jurisdiction/city/date agreement, missingness, and candidate rank. A small histogram-gradient-boosted classifier is exported as portable JSON and evaluated with pure Python at inference. It can predict multiple B matches for one A record; no one-to-one constraint is imposed.

Blocking and the candidate cap keep the one-core run inside the 90-second limit, but reduce recall for pairs with substantially changed names and little corroborating metadata. The expected score is measured on the provided labeled sample and is not a guarantee for the hidden test distribution.
