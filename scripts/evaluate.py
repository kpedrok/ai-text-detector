"""Evaluate the calibrated ensemble on held-out labeled data.

Usage:
    uv run python -m scripts.evaluate --dataset both --limit 1200

Reports AUROC (overall + per generator), FPR at the likely_ai threshold,
TPR at fixed FPR, Brier score, a 10-bin reliability table, and a
length-bucket breakdown. Writes eval_report.json.
"""

import argparse
import json

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve

from app.calibration import CalibrationArtifact
from app.config import Settings
from scripts.dataset_utils import extract_features_cached, is_test_row, load_rows
from scripts.fit_calibration import feature_matrix


def tpr_at_fpr(y: np.ndarray, p: np.ndarray, target: float) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.interp(target, fpr, tpr))


def reliability_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict]:
    rows = []
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        mask = (p >= lo) & (p < hi) if i < bins - 1 else (p >= lo) & (p <= hi)
        rows.append(
            {
                "bin": f"{lo:.1f}-{hi:.1f}",
                "n": int(mask.sum()),
                "mean_predicted": float(p[mask].mean()) if mask.any() else None,
                "fraction_ai": float(y[mask].mean()) if mask.any() else None,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["hc3", "raid", "both"], default="both")
    parser.add_argument("--limit", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--artifact", default=None)
    parser.add_argument("--report", default="eval_report.json")
    parser.add_argument(
        "--all", action="store_true", help="evaluate on all rows, not just the held-out split"
    )
    args = parser.parse_args()

    settings = Settings()
    artifact = CalibrationArtifact.load(args.artifact or settings.calibration_path)
    profile = settings.binoculars_profile.value

    rows = load_rows(args.dataset, args.limit, args.seed)
    if not args.all:
        rows = [r for r in rows if is_test_row(r)]
    print(f"Evaluating on {len(rows)} rows ({'all' if args.all else 'held-out split'})")

    from app.detectors.binoculars import BinocularsDetector
    from app.detectors.classifier import ClassifierDetector

    binoculars = BinocularsDetector.load(settings)
    classifier = ClassifierDetector.load(settings)
    features = extract_features_cached(rows, binoculars, classifier, profile)

    X = feature_matrix(features)
    y = np.array([r["label"] for r in rows], dtype=float)
    p = np.array(
        [artifact.predict_proba(dict(zip(artifact.feature_names, x, strict=True))) for x in X]
    )
    word_counts = np.array([len(r["text"].split()) for r in rows])

    human, ai = p[y == 0], p[y == 1]
    report = {
        "artifact": artifact.version,
        "profile": profile,
        "dataset": args.dataset,
        "n": len(rows),
        "n_human": int((y == 0).sum()),
        "n_ai": int((y == 1).sum()),
        "auroc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "threshold_ai": artifact.threshold_ai,
        "fpr_at_threshold": float((human > artifact.threshold_ai).mean()),
        "tpr_at_threshold": float((ai > artifact.threshold_ai).mean()),
        "tpr_at_fpr_1pct": tpr_at_fpr(y, p, 0.01),
        "tpr_at_fpr_5pct": tpr_at_fpr(y, p, 0.05),
        "reliability": reliability_table(y, p),
        "by_generator": {},
        "by_length": {},
    }

    generators = sorted({r["generator"] for r in rows})
    for gen in generators:
        mask = np.array([r["generator"] == gen for r in rows])
        if gen == "human" or mask.sum() < 10:
            continue
        # AUROC of this generator's docs vs all human docs.
        sub = mask | (y == 0)
        report["by_generator"][gen] = {
            "n": int(mask.sum()),
            "auroc": float(roc_auc_score(y[sub], p[sub])),
            "tpr_at_threshold": float((p[mask] > artifact.threshold_ai).mean()),
        }

    for name, lo, hi in [("<150", 0, 150), ("150-400", 150, 400), (">400", 400, 10**9)]:
        mask = (word_counts > lo) & (word_counts <= hi)
        if mask.sum() < 20 or len(set(y[mask])) < 2:
            continue
        report["by_length"][name] = {
            "n": int(mask.sum()),
            "auroc": float(roc_auc_score(y[mask], p[mask])),
            "fpr_at_threshold": float((p[mask & (y == 0)] > artifact.threshold_ai).mean()),
        }

    with open(args.report, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n=== {artifact.version} on {args.dataset} (profile={profile}) ===")
    print(f"AUROC:               {report['auroc']:.4f}")
    print(f"Brier:               {report['brier']:.4f}")
    print(
        f"FPR @ likely_ai:     {report['fpr_at_threshold']:.4f}"
        f"  (threshold {artifact.threshold_ai:.3f})"
    )
    print(f"TPR @ likely_ai:     {report['tpr_at_threshold']:.4f}")
    print(f"TPR @ 1% FPR:        {report['tpr_at_fpr_1pct']:.4f}")
    print(f"TPR @ 5% FPR:        {report['tpr_at_fpr_5pct']:.4f}")
    print("\nReliability (predicted vs actual):")
    for row in report["reliability"]:
        if row["n"]:
            print(
                f"  {row['bin']}: n={row['n']:4d}  predicted={row['mean_predicted']:.2f}  "
                f"actual={row['fraction_ai']:.2f}"
            )
    if report["by_generator"]:
        print("\nBy generator:")
        for gen, m in report["by_generator"].items():
            print(
                f"  {gen:15} n={m['n']:4d}  auroc={m['auroc']:.3f}  "
                f"tpr={m['tpr_at_threshold']:.3f}"
            )
    if report["by_length"]:
        print("\nBy length (words):")
        for bucket, m in report["by_length"].items():
            print(
                f"  {bucket:8} n={m['n']:4d}  auroc={m['auroc']:.3f}  "
                f"fpr={m['fpr_at_threshold']:.3f}"
            )
    print(f"\nReport written to {args.report}")


if __name__ == "__main__":
    main()
