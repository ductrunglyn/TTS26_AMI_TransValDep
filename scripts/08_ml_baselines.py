#!/usr/bin/env python
"""Classic ML comparison baselines under the exact leakage-free protocol.

Re-implements the standard non-deep depression-detection baselines — **SVM
(RBF)**, **Random Forest**, **XGBoost**, and **Logistic Regression** — on the
same per-participant ``[mean || std]`` pooled features, the same participant-level
leakage-free CV (pooled or LOCO), the same train-fold calibration + inner-Youden
threshold, and the same participant bootstrap CI. No numbers are borrowed from
prior work; every baseline is trained and evaluated here.

Usage:
    python scripts/08_ml_baselines.py --clf svm --modalities text_strong \
        --cache_dir data/interim/text_strong_cache --exp_name ml_svm_text
    python scripts/08_ml_baselines.py --clf rf  --modalities audio,acoustic,text,visual \
        --exp_name ml_rf_fusion
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.calibration.calibrators import choose_threshold  # noqa: E402
from src.data.features import FeatureCache  # noqa: E402
from src.data.pooling import infer_dims, modality_vectors  # noqa: E402
from src.data.splitter import LeakageFreeSplitter, add_corpus_id  # noqa: E402
from src.eval.metrics import compute_all_metrics  # noqa: E402
from src.eval.stats import aggregate_seeds, bootstrap_ci  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402

logger = get_logger("ml_baselines")


def make_clf(name: str, seed: int, pos_weight: float):
    """Construct one of the classic comparison classifiers."""
    if name == "logreg":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)
    if name == "svm":
        from sklearn.svm import SVC
        # RBF SVM; probabilities come from the outer calibration wrapper.
        return SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
                   probability=False, random_state=seed)
    if name == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=400, max_depth=None,
                                      class_weight="balanced_subsample",
                                      n_jobs=-1, random_state=seed)
    if name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8,
                             scale_pos_weight=pos_weight, eval_metric="logloss",
                             tree_method="hist", random_state=seed, n_jobs=-1)
    raise ValueError(f"Unknown clf '{name}'")


def fit_predict(Xtr, ytr, Xte, clf_name, pca, calibrate, seed):
    """Standardise -> (PCA) -> classifier (-> sigmoid calibration); return probs."""
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)
    if pca and 0 < pca < min(Xtr_s.shape):
        from sklearn.decomposition import PCA
        red = PCA(n_components=pca, random_state=seed).fit(Xtr_s)
        Xtr_s, Xte_s = red.transform(Xtr_s), red.transform(Xte_s)

    pos = float((ytr == 0).sum()) / max(float((ytr == 1).sum()), 1.0)
    base = make_clf(clf_name, seed, pos)
    if calibrate and len(ytr) >= 12 and len(np.unique(ytr)) == 2:
        from sklearn.calibration import CalibratedClassifierCV
        clf = CalibratedClassifierCV(base, method="sigmoid", cv=3)
        clf.fit(Xtr_s, ytr)
    else:
        clf = base.fit(Xtr_s, ytr)
    return clf.predict_proba(Xte_s)[:, 1]


def inner_threshold(Xtr, ytr, clf_name, pca, calibrate, seed):
    """Youden threshold from a 3-fold inner CV on the training fold (no leakage)."""
    from sklearn.model_selection import StratifiedKFold
    if len(np.unique(ytr)) < 2 or len(ytr) < 9:
        return 0.5
    inner = StratifiedKFold(3, shuffle=True, random_state=seed)
    oof = np.zeros(len(ytr))
    for itr, iva in inner.split(Xtr, ytr):
        oof[iva] = fit_predict(Xtr[itr], ytr[itr], Xtr[iva], clf_name, pca, calibrate, seed)
    return choose_threshold(ytr, oof, "youden_inner")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clf", required=True, choices=["logreg", "svm", "rf", "xgboost"])
    ap.add_argument("--manifest", default="data/manifests/all.csv")
    ap.add_argument("--segments", default="data/manifests/segments.csv")
    ap.add_argument("--cache_dir", default="data/interim/features")
    ap.add_argument("--modalities", default="text_strong")
    ap.add_argument("--pca", type=int, default=0, help="PCA components (0=off; recommend 0 for RF/XGB).")
    ap.add_argument("--calibrate", action="store_true", default=True)
    ap.add_argument("--no_calibrate", dest="calibrate", action="store_false")
    ap.add_argument("--threshold", default="youden_inner", choices=["fixed", "youden_inner"])
    ap.add_argument("--mode", default="pooled", choices=["pooled", "loco"])
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--exp_name", required=True)
    args = ap.parse_args()

    modalities = [m.strip() for m in args.modalities.split(",")]
    manifest = pd.read_csv(args.manifest)
    if "corpus_id" not in manifest.columns:
        manifest = add_corpus_id(manifest)
    segments = pd.read_csv(args.segments)
    cache = FeatureCache(args.cache_dir)

    dims = infer_dims(segments, cache, modalities)
    logger.info("clf=%s modalities=%s dims=%s pca=%d mode=%s calib=%s",
                args.clf, modalities, dims, args.pca, args.mode, args.calibrate)

    segs_by_pid = {pid: g["seg_id"].tolist() for pid, g in segments.groupby("participant_id")}
    pids = [p for p in manifest["participant_id"] if p in segs_by_pid]
    logger.info("Pooling %d participants...", len(pids))

    feats = [np.concatenate([modality_vectors(segs_by_pid[p], cache, dims, modalities)[m]
                             for m in modalities]) for p in pids]
    X = np.stack(feats)
    label_by_pid = dict(zip(manifest["participant_id"], manifest["label"]))
    y = np.array([int(label_by_pid[p]) for p in pids])
    pid_index = {p: i for i, p in enumerate(pids)}
    man_used = manifest[manifest["participant_id"].isin(pids)].reset_index(drop=True)

    seeds = [int(s) for s in args.seeds.split(",")]
    per_run: List[Dict[str, float]] = []
    all_pred = {"participant_id": [], "label": [], "prob": [], "fold": [], "seed": []}

    for seed in seeds:
        set_seed(seed)
        splitter = LeakageFreeSplitter(man_used, n_folds=args.n_folds, seed=seed, mode=args.mode)
        for fold, (tr, te) in enumerate(splitter.folds()):
            tri = [pid_index[p] for p in tr if p in pid_index]
            tei = [pid_index[p] for p in te if p in pid_index]
            prob = fit_predict(X[tri], y[tri], X[tei], args.clf, args.pca, args.calibrate, seed)
            thr = (inner_threshold(X[tri], y[tri], args.clf, args.pca, args.calibrate, seed)
                   if args.threshold == "youden_inner" else 0.5)
            rm = compute_all_metrics(y[tei], prob, threshold=thr)
            rm["threshold"] = float(thr)
            per_run.append(rm)
            for j, p in enumerate([pids[i] for i in tei]):
                all_pred["participant_id"].append(p)
                all_pred["label"].append(int(y[tei][j]))
                all_pred["prob"].append(float(prob[j]))
                all_pred["fold"].append(fold)
                all_pred["seed"].append(seed)

    pred_df = pd.DataFrame(all_pred)
    pooled = pred_df.groupby("participant_id").agg(
        label=("label", "first"), prob=("prob", "mean")).reset_index()
    auc_mean, (lo, hi) = bootstrap_ci(pooled["label"].to_numpy(), pooled["prob"].to_numpy())

    agg = aggregate_seeds(per_run)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "experiment": args.exp_name, "classifier": args.clf, "n_participants": len(pooled),
        "modalities": modalities, "mode": args.mode, "pca": args.pca, "calibrate": args.calibrate,
        "feature_dim": int(X.shape[1]), "aggregate": agg,
        "auc_bootstrap": {"mean": auc_mean, "ci95": [lo, hi]},
    }
    with open(out_dir / f"{args.exp_name}_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=float)
    pred_df.to_csv(out_dir / f"{args.exp_name}_preds.csv", index=False)
    logger.info("=== %s (%s) === AUC(run) %.3f±%.3f | boot %.3f [%.3f,%.3f] | F1 %.3f ECE %.3f",
                args.exp_name, args.clf, agg["auc"]["mean"], agg["auc"]["std"],
                auc_mean, lo, hi, agg["f1"]["mean"], agg["ece"]["mean"])


if __name__ == "__main__":
    main()
