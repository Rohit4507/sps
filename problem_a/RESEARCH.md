# Reference review and design choices

The resources below were compared against Problem A's actual requirements: two 50k-row registers, offline inference, one CPU core, a 90-second limit, and pairwise F1. Their reported metrics use different datasets and often different objectives, so scores are not comparable to our sample-key estimate.

## What the references do

### ING Bank EntityMatchingModel (EMM)

Sources: [repository](https://github.com/ing-bank/EntityMatchingModel), notebooks [`01` Pandas](https://github.com/ing-bank/EntityMatchingModel/blob/main/notebooks/01-entity-matching-pandas-version.ipynb), [`02` Polars](https://github.com/ing-bank/EntityMatchingModel/blob/main/notebooks/02-entity-matching-polars-version.ipynb), [`03` supervised training](https://github.com/ing-bank/EntityMatchingModel/blob/main/notebooks/03-entity-matching-training-pandas-version.ipynb), [`04` aggregation](https://github.com/ing-bank/EntityMatchingModel/blob/main/notebooks/04-entity-matching-aggregation-pandas-version.ipynb), and the corresponding `emm/indexing`, `emm/features`, and `emm/supervised_model` implementations.

- EMM preprocesses company names (including abbreviation merging), then combines configurable candidate indexers: word TF-IDF cosine, character n-gram TF-IDF cosine, Sorted Neighbourhood Indexing (SNI), and optional blocking functions. Cosine indexers return bounded top-N candidates above a score floor; SNI contributes nearby sorted names. The tutorials demonstrate both unsupervised cosine ranking and a supervised second stage.
- Its supervised examples use automatically created positive/noisy and negative name pairs, pair features, and within-query candidate rank/distance features. The notebook separately plots score/threshold tradeoffs and selects operating points against a target metric. The aggregation tutorial is for combining multiple observed names belonging to one account.
- The implementation uses Pandas/SciPy/scikit-learn and `sparse_dot_topn` for sparse top-N matrix multiplication. Polars and Spark are alternative execution backends, not a standard-library-only inference path.

**Adopted:** independent blocking evidence, IDF-weighted word and character similarities, bounded candidate ranking, within-query similarity ranks/gaps, a supervised pair classifier, and validation-based thresholding. The final runtime remains standard-library-only; it uses sparse inverted indexes and portable exported trees instead of EMM's dependency-heavy sparse-matrix runtime. SNI was evaluated as an extra route; on the labeled sample its union with the existing blocker rescued fewer than 10 gold pairs. A separate character-trigram top-N retrieval experiment rescued at most 12 of 1,649 gold pairs (0.7%) at the tested setting and added substantial per-query work, so character TF-IDF is retained for reranking rather than expanded into a second large retrieval index.

### Business-entity-resolution LightGBM write-up

The name in the supplied reference appears to combine a Kaggle notebook and model artifact: the accessible code is [`sanjayrohith/business-entity-resolution`](https://github.com/sanjayrohith/business-entity-resolution), its notebook is titled [business-entity-resolution-writeup](https://www.kaggle.com/code/sanjayrohith/business-entity-resolution-writeup), and the related model card is [`rohithonchain/business-entity-resolution-lightgbm`](https://huggingface.co/rohithonchain/business-entity-resolution-lightgbm). The repository's README, V2 sparse-retrieval modules, pair-feature builder, and inference/validation documentation were reviewed.

- Retrieval merges multiple independent channels: hashed word/character TF-IDF for names and addresses, joint name-address retrieval, exact/suffix/address-key lookups, and targeted rescue routes. Its large-scale implementation partitions sparse products rather than forming dense all-pairs matrices.
- Pair features include several name/address string comparisons, numeric and postal agreement/conflict, missingness, candidate route/rank/score evidence, and frequency/context. A base pair model is followed by a query-level score-context model using rank, score gap, counts over thresholds, and cross-source evidence.
- Its task reports macro F0.5 and its final pipeline has target ownership/exclusivity decoding. Those choices are specific to its multi-source labels and metric. The write-up reports 1.7M queries, 77.7M scored pairs, and a multi-hour distributed/laptop inference path; that is not evidence of meeting this task's 90-second limit.

**Adopted:** compact route evidence and within-query rank/gap context. The current matcher exposes route identity to a route-count feature and adds per-query word/character ranks and score gaps. It deliberately does **not** use target ownership/exclusivity: sample labels contain legitimate many-to-many links.

### Foursquare Location Matching

Sources reviewed: the [Kaggle competition and write-ups](https://www.kaggle.com/competitions/foursquare-location-matching/writeups), including the [8th-place solution](https://www.kaggle.com/competitions/foursquare-location-matching/writeups/kita-kyushu-lovers-8th-place-solution-sbert-lightg) and [1st-place solution](https://www.kaggle.com/competitions/foursquare-location-matching/writeups/re-waiwai-1st-place-solution), plus the published [Foursquare solution summary](https://foursquare.com/resources/blog/developer/finding-the-right-poi-match/).

- These systems separate candidate creation, pair classification, and post-processing. CPU-compatible pieces include distance/text candidate routes, character/name TF-IDF, engineered pairwise similarities and metadata, LightGBM candidate filtering, and validation-based threshold choices.
- Top solutions also use fine-tuned SentenceBERT/transformer embeddings, GPU nearest-neighbor search, ensembling, and graph/post-processing. Their metric is per-entry mean IoU over POI clusters, not this task's pairwise F1.

**Adopted:** the staged retrieval → rerank → pair-score pipeline and cheap text/metadata features. Neural embeddings, GPU components, graph clustering, and POI-specific geographic inference are not suitable here.

### Shopee Price Match Guarantee

Sources reviewed: the [competition discussion of the 1st-place approach](https://www.kaggle.com/competitions/shopee-product-matching/discussion/238136), the [competition metric/data description](https://www.kaggle.com/c/shopee-product-matching), and a [public solution repository](https://github.com/smartdolphin/shopee).

- The competition maximizes mean F1 across product listings, with image/text candidate neighborhoods, unioned match sets, and extensive threshold tuning. Leading approaches blend image and text embeddings and iteratively refine neighborhoods; the competition also guarantees a bounded cluster size and self-match behavior.
- Those assumptions are not present in Problem A, which is a two-register pair-output task with no supplied cluster-size bound and valid multi-links.

**Adopted:** validate the actual F1 operating point rather than optimizing accuracy alone. Image embeddings, neighborhood blending, cluster-size rules, and transitive product grouping are not transferred.

### SIGMOD 2020 Entity Resolution contest

Source reviewed: [Nikoletos-K/Entity-resolution-SIGMOD-2020](https://github.com/Nikoletos-K/Entity-resolution-SIGMOD-2020), including its system report and C implementation/README.

- This is a product-specification task over camera listings. Its C system uses indexed vocabulary/data structures, sparse/bit-array representations, labeled positive/negative pairs, mini-batch logistic regression, and clique/disjoint-set structures; its README describes parallel phases and transitive clique resolution.
- It is a useful CPU/sparse-data reference, but the task-specific clustering and multi-threaded runtime are not direct matches for this single-core company-pair task.

**Adopted:** sparse/indexed candidate generation and caching/tokenization once per input record. Transitive cliques, negative-correlation logic, and multi-threaded execution are not used.

## Final Problem A implementation

`reconcile.py` implements two-stage candidate selection and matching with standard-library inverted indexes. The 40-candidate shortlist is reranked using IDF-weighted word and character-trigram name cosine, address-token cosine, and exact-address agreement. The model receives name/address/jurisdiction/city/date/missingness features, overall rank and gap, word/character per-query ranks and gaps, and a count of independent retrieval routes. The top 10 candidates per A record are scored by a portable 80-tree histogram-gradient-boosted classifier at threshold 0.45. It can emit multiple B links per A and applies no one-to-one or target-exclusive post-processing.

The latest grouped five-fold out-of-fold sample estimate is precision **0.9729**, recall **0.8708**, and F1 **0.9190** (1,476 predicted, 1,436 true positives, 1,649 labeled pairs). Full-data execution used one core, completed in **85.6 seconds**, emitted 28,883 pairs, and passed the output-format checker. Threshold selection on pooled out-of-fold scores can be mildly optimistic; the sample and hidden-test distributions may differ.
