"""Fit the calibration artifact on labeled data.

Usage:
    uv run python -m scripts.fit_calibration --dataset both --limit 1200

Writes app/artifacts/calibration_<version>.json containing scaler + logistic
weights, band thresholds (AI threshold tuned to a target FPR on the human dev
split), a confidence-interval error table, held-out metrics, and provenance.
"""

import argparse
from datetime import UTC, datetime

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from app.calibration import CalibrationArtifact
from app.config import Settings
from app.ensemble import FEATURE_NAMES
from scripts.dataset_utils import extract_features_cached, is_test_row, load_rows

CI_LENGTH_BUCKETS = [150, 400]
CI_PROB_BUCKETS = [0.2, 0.4, 0.6, 0.8]


def feature_matrix(features: list[dict]) -> np.ndarray:
    X = np.array([[f[name] for name in FEATURE_NAMES] for f in features], dtype=float)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def tune_ai_threshold(p_human: np.ndarray, target_fpr: float) -> float:
    """Threshold for the likely_ai band: never below the 0.8 contract default,
    raised further if needed to keep FPR on the human dev split <= target."""
    threshold = float(np.quantile(p_human, 1 - target_fpr))
    return max(0.8, min(0.99, threshold))


def ci_error_table(p: np.ndarray, y: np.ndarray, word_counts: np.ndarray):
    """Empirical mean |p - y| per (length bucket x probability bucket)."""
    global_error = float(np.mean(np.abs(p - y)))
    table = []
    length_edges = [*CI_LENGTH_BUCKETS, float("inf")]
    prob_edges = [*CI_PROB_BUCKETS, float("inf")]
    lo_len = 0.0
    for hi_len in length_edges:
        row = []
        lo_p = 0.0
        for hi_p in prob_edges:
            mask = (
                (word_counts > lo_len)
                & (word_counts <= hi_len)
                & (p > lo_p)
                & (p <= hi_p)
            )
            row.append(
                float(np.mean(np.abs(p[mask] - y[mask]))) if mask.sum() >= 20 else global_error
            )
            lo_p = hi_p
        table.append(row)
        lo_len = hi_len
    return table, global_error


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["hc3", "raid", "both"], default="both")
    parser.add_argument("--limit", type=int, default=1200, help="rows per dataset")
    parser.add_argument("--version", default="v1")
    parser.add_argument("--target-fpr", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    settings = Settings()
    profile = settings.binoculars_profile.value

    rows = load_rows(args.dataset, args.limit, args.seed)
    train_rows = [r for r in rows if not is_test_row(r)]
    test_rows = [r for r in rows if is_test_row(r)]
    print(
        f"{len(rows)} rows ({args.dataset}): {len(train_rows)} train / {len(test_rows)} test; "
        f"AI fraction {np.mean([r['label'] for r in rows]):.2f}"
    )

    from app.detectors.binoculars import BinocularsDetector
    from app.detectors.classifier import ClassifierDetector

    binoculars = BinocularsDetector.load(settings)
    classifier = ClassifierDetector.load(settings)

    features = extract_features_cached(rows, binoculars, classifier, profile)
    X = feature_matrix(features)
    y = np.array([r["label"] for r in rows], dtype=float)
    word_counts = np.array([len(r["text"].split()) for r in rows], dtype=float)
    train_mask = np.array([not is_test_row(r) for r in rows])

    scaler = StandardScaler().fit(X[train_mask])
    model = LogisticRegression(max_iter=1000).fit(scaler.transform(X[train_mask]), y[train_mask])

    p_train = model.predict_proba(scaler.transform(X[train_mask]))[:, 1]
    p_test = model.predict_proba(scaler.transform(X[~train_mask]))[:, 1]
    y_train, y_test = y[train_mask], y[~train_mask]

    threshold_ai = tune_ai_threshold(p_train[y_train == 0], args.target_fpr)
    table, global_error = ci_error_table(p_train, y_train, word_counts[train_mask])

    test_fpr = float(np.mean(p_test[y_test == 0] > threshold_ai))
    test_tpr = float(np.mean(p_test[y_test == 1] > threshold_ai))
    metrics = {
        "train_auroc": float(roc_auc_score(y_train, p_train)),
        "test_auroc": float(roc_auc_score(y_test, p_test)),
        "test_brier": float(brier_score_loss(y_test, p_test)),
        "threshold_ai": threshold_ai,
        "test_fpr_at_threshold": test_fpr,
        "test_tpr_at_threshold": test_tpr,
        "n_train": int(train_mask.sum()),
        "n_test": int((~train_mask).sum()),
    }

    artifact = CalibrationArtifact(
        version=f"calibration_{args.version}",
        binoculars_profile=profile,
        classifier_model=f"{settings.classifier_model}@{settings.classifier_revision or 'main'}",
        feature_names=FEATURE_NAMES,
        scaler_mean=scaler.mean_.tolist(),
        scaler_scale=scaler.scale_.tolist(),
        coef=model.coef_[0].tolist(),
        intercept=float(model.intercept_[0]),
        threshold_human=0.25,
        threshold_ai=threshold_ai,
        ci_length_buckets=CI_LENGTH_BUCKETS,
        ci_prob_buckets=CI_PROB_BUCKETS,
        ci_errors=table,
        global_error=global_error,
        metrics=metrics,
        provenance={
            "datasets": args.dataset,
            "limit_per_dataset": args.limit,
            "seed": args.seed,
            "fitted_at": datetime.now(UTC).isoformat(),
            "target_fpr": args.target_fpr,
        },
    )
    path = f"app/artifacts/calibration_{args.version}.json"
    artifact.save(path)

    print(f"\nSaved {path}")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    print("\nFeature weights (scaled):")
    for name, w in zip(FEATURE_NAMES, model.coef_[0], strict=True):
        print(f"  {name:20} {w:+.3f}")


if __name__ == "__main__":
    main()
