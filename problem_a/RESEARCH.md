# Related Kaggle work and what was adapted

The closest public match found is the **Amazon ML Challenge 2026 — Business Entity Resolution** page on Kaggle. It links a three-source business-matching task with noisy names, addresses, countries, and record-to-record links. Its reported evaluation metric is per-entity macro F0.5, not the pairwise F1 used in this exercise.

A public solution repository links a Kaggle notebook and reports a public-leaderboard score of **0.96 macro F0.5 (rank 341/9,000+)**. Those results are the repository author's report; they were not independently verified here. The notebook description indicates a two-stage design: block/rank candidate pairs, then classify them using multiple name/address similarities and metadata, with the decision threshold tuned on validation. It uses a much larger labeled competition dataset and more permissive compute/dependency assumptions than this 50k-by-50k offline task.

Relevant links:

- [Kaggle challenge dataset page](https://www.kaggle.com/datasets/raghavdharwal/amazon-ml-challenge-2026)
- [Reported solution and methodology](https://github.com/Tanweer076/Amazon-Business-Entity-Resolution)
- [Linked Kaggle notebook](https://www.kaggle.com/code/tanweerahmad04/notebook02e3b90c22/notebook)

This implementation adapts the transferable ideas rather than importing that notebook or claiming its score: it generates candidates with standard-library inverted indexes, shortlists 40, reranks them with IDF-weighted word and character-trigram name similarities plus address similarities, then classifies the best 12. Pair features combine names, addresses, numbers, location, dates, missingness, and candidate rank. The classifier threshold is selected using A-record-grouped out-of-fold predictions from `sample_key.csv`. The final inference path is still offline and standard-library-only. Its **0.9141 F1** estimate is specific to the provided sample and is not directly comparable to the Kaggle macro-F0.5 leaderboard score.
