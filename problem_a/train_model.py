#!/usr/bin/env python3
"""Train/export the CPU-only pair classifier from sample_key.csv.

Optional development dependencies: numpy and scikit-learn. Inference via run.sh
uses the exported matcher.json and the Python standard library only.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

import reconcile


def make_training_data(a_path: str, b_path: str, key_path: str, top_k: int, prefilter_top_k: int):
    a_rows, b_rows = reconcile.read_rows(a_path), reconcile.read_rows(b_path)
    keys = reconcile.read_rows(key_path)
    labeled_a = {row["a_record_id"] for row in keys}
    gold = {(row["a_record_id"], row["b_record_id"])
            for row in keys if row.get("b_record_id")}
    a_index = {row["record_id"]: i for i, row in enumerate(a_rows)}

    prepared_a = [reconcile.prepare(row) for row in a_rows]
    prepared_b = [reconcile.prepare(row) for row in b_rows]
    candidate_index = reconcile.build_candidate_index(b_rows)
    profile = reconcile.build_tfidf_profile(prepared_a, prepared_b)
    features, labels, groups, pair_ids = [], [], [], []

    for a_id in sorted(labeled_a):
        i = a_index[a_id]
        ranked = reconcile.rank_candidates(
            a_rows[i], prepared_a[i], prepared_b, candidate_index, profile,
            prefilter_top_k, top_k,
        )
        for j, quick, rank, gap, similarities, context, route_mask in ranked:
            b_id = b_rows[j]["record_id"]
            features.append(reconcile.pair_features(
                prepared_a[i], prepared_b[j], quick, rank, gap,
                similarities, context, route_mask
            ))
            labels.append(int((a_id, b_id) in gold))
            groups.append(a_id)
            pair_ids.append((a_id, b_id))

    return (np.asarray(features, dtype=np.float32), np.asarray(labels, dtype=np.int8),
            np.asarray(groups), pair_ids, gold, len(labeled_a))


def metrics_at_threshold(probabilities, labels, pair_ids, gold, threshold):
    predicted = {pair for pair, probability in zip(pair_ids, probabilities)
                 if probability >= threshold}
    true_positive = len(predicted & gold)
    precision = true_positive / len(predicted) if predicted else 0.0
    recall = true_positive / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": threshold,
        "predicted_pairs": len(predicted),
        "true_positive": true_positive,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def export_model(classifier, threshold, top_k, prefilter_top_k, path, cv_metrics, row_count):
    trees = []
    for predictor_group in classifier._predictors:
        nodes = predictor_group[0].nodes
        trees.append([
            {
                "leaf": bool(node["is_leaf"]),
                "feature": int(node["feature_idx"]),
                "threshold": float(node["num_threshold"]),
                "left": int(node["left"]),
                "right": int(node["right"]),
                "value": float(node["value"]),
            }
            for node in nodes
        ])
    output = {
        "model": "HistGradientBoostingClassifier",
        "feature_count": int(classifier.n_features_in_),
        "top_k": top_k,
        "prefilter_top_k": prefilter_top_k,
        "threshold": threshold,
        "base_score": float(classifier._baseline_prediction[0, 0]),
        "trees": trees,
        "validation": cv_metrics,
        "training_candidate_pairs": row_count,
    }
    Path(path).write_text(json.dumps(output, separators=(",", ":")), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", default="data/register_a.csv")
    parser.add_argument("--b", default="data/register_b.csv")
    parser.add_argument("--key", default="data/sample_key.csv")
    parser.add_argument("--model", default="matcher.json")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--prefilter-top-k", type=int, default=40)
    args = parser.parse_args()

    X, y, groups, pair_ids, gold, labeled_count = make_training_data(
        args.a, args.b, args.key, args.top_k, args.prefilter_top_k
    )
    oof = np.zeros(len(y), dtype=np.float64)
    cv = GroupKFold(n_splits=5)
    for train_idx, valid_idx in cv.split(X, y, groups):
        model = HistGradientBoostingClassifier(
            max_iter=80, max_leaf_nodes=7, learning_rate=0.1,
            l2_regularization=3.0, random_state=42,
        )
        model.fit(X[train_idx], y[train_idx])
        oof[valid_idx] = model.predict_proba(X[valid_idx])[:, 1]

    # Tune the operating point from grouped out-of-fold predictions, not the
    # final in-sample fit. On ties, this naturally favors the first threshold.
    thresholds = [i / 100 for i in range(15, 81)]
    cv_metrics = max(
        (metrics_at_threshold(oof, y, pair_ids, gold, t) for t in thresholds),
        key=lambda m: (m["f1"], m["precision"]),
    )
    print(f"Grouped 5-fold OOF on {labeled_count:,} A rows / {len(X):,} candidate pairs:")
    print("  " + json.dumps(cv_metrics, sort_keys=True))

    final_model = HistGradientBoostingClassifier(
        max_iter=80, max_leaf_nodes=7, learning_rate=0.1,
        l2_regularization=3.0, random_state=42,
    )
    final_model.fit(X, y)
    export_model(final_model, cv_metrics["threshold"], args.top_k, args.prefilter_top_k,
                 args.model, cv_metrics, len(X))
    exported = json.loads(Path(args.model).read_text(encoding="utf-8"))
    portable = np.asarray([
        reconcile.predict_probability(row.tolist(), exported) for row in X[: min(256, len(X))]
    ])
    reference = final_model.predict_proba(X[: len(portable)])[:, 1]
    max_error = float(np.max(np.abs(portable - reference)))
    if max_error > 1e-10:
        raise RuntimeError(f"Portable model export mismatch: max probability error={max_error}")
    print(f"Exported {len(final_model._predictors)} trees to {args.model}; "
          f"portable inference max error={max_error:.2e}")


if __name__ == "__main__":
    main()
