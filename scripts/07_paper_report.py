#!/usr/bin/env python
"""Assemble the paper-ready comparison table, plots and confound report.

Consumes the ``*_summary.json`` and ``*_preds.csv`` (or ``preds/<exp>/``) files
produced by the baseline (04) and deep-CV (02) runs and emits:

* ``outputs/paper/comparison.{md,csv}`` — one row per experiment with AUC
  (per-run mean/std + participant-bootstrap CI), F1/Sens/Spec at the reported
  threshold, and ECE/Brier.
* ``outputs/paper/reliability_<exp>.png`` — calibration reliability diagram.
* ``outputs/paper/risk_coverage_<exp>.png`` — selective-prediction curve.
* ``outputs/paper/confound_<exp>.json`` — residualised AUC, per-gender AUC and
  the specificity-gap (depression vs general-distress proxy).
* ``outputs/paper/tost.md`` — paired t-test + TOST equivalence for the
  requested comparisons.

Usage:
    python scripts/07_paper_report.py \
        --exps b_text_strong,b_text,b_acoustic_yj,b_audio_yj,b_visual_yj,b_all_late_strong,daic_all \
        --plot b_text_strong --tost b_text_strong:b_acoustic_yj,b_text_strong:b_all_late_strong
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.confound_eval import ConfoundEvaluator  # noqa: E402
from src.eval.metrics import (  # noqa: E402
    brier_score,
    expected_calibration_error,
    roc_auc,
)
from src.eval.stats import bootstrap_ci, tost_equivalence  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402

logger = get_logger("paper_report")


def _load_preds(exp: str, out_dir: Path) -> pd.DataFrame:
    single = out_dir / f"{exp}_preds.csv"
    if single.exists():
        return pd.read_csv(single)
    pred_dir = out_dir / "preds" / exp
    frames: List[pd.DataFrame] = []
    if pred_dir.is_dir():
        for f in sorted(pred_dir.glob("*.parquet")):
            frames.append(pd.read_parquet(f))
        for f in sorted(pred_dir.glob("*.csv")):
            frames.append(pd.read_csv(f))
    if not frames:
        raise FileNotFoundError(f"No predictions for '{exp}'")
    return pd.concat(frames, ignore_index=True)


def _load_summary(exp: str, out_dir: Path) -> Optional[dict]:
    p = out_dir / f"{exp}_summary.json"
    return json.load(open(p)) if p.exists() else None


def _pooled(preds: pd.DataFrame) -> pd.DataFrame:
    """Average per-participant probabilities across seeds (leakage-free pooling)."""
    agg = {"label": ("label", "first"), "prob": ("prob", "mean")}
    if "logit" in preds.columns:
        agg["logit"] = ("logit", "mean")
    return preds.groupby("participant_id").agg(**agg).reset_index()


def _pseudo_logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _per_run_auc(preds: pd.DataFrame) -> Dict[Tuple[int, int], float]:
    out = {}
    for (fold, seed), g in preds.groupby(["fold", "seed"]):
        out[(int(fold), int(seed))] = roc_auc(g["label"].to_numpy(), g["prob"].to_numpy())
    return out


def build_row(exp: str, out_dir: Path) -> Dict[str, object]:
    preds = _load_preds(exp, out_dir)
    summ = _load_summary(exp, out_dir)
    pooled = _pooled(preds)
    y = pooled["label"].to_numpy()
    p = pooled["prob"].to_numpy()
    auc_boot, (lo, hi) = bootstrap_ci(y, p)
    row: Dict[str, object] = {
        "experiment": exp,
        "n": int(len(pooled)),
        "auc_boot": auc_boot,
        "auc_ci_lo": lo,
        "auc_ci_hi": hi,
        "ece": expected_calibration_error(y, p),
        "brier": brier_score(y, p),
    }
    if summ and "aggregate" in summ:
        a = summ["aggregate"]
        row["auc_run_mean"] = a.get("auc", {}).get("mean", float("nan"))
        row["auc_run_std"] = a.get("auc", {}).get("std", float("nan"))
        for k in ("f1", "sensitivity", "specificity"):
            row[k] = a.get(k, {}).get("mean", float("nan"))
        row["threshold"] = a.get("threshold", {}).get("mean", float("nan"))
    else:
        run = _per_run_auc(preds)
        vals = np.array([v for v in run.values() if not np.isnan(v)])
        row["auc_run_mean"] = float(vals.mean()) if len(vals) else float("nan")
        row["auc_run_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        for k in ("f1", "sensitivity", "specificity", "threshold"):
            row[k] = float("nan")
    return row


def confound_report(exp: str, out_dir: Path, manifest: pd.DataFrame) -> Dict[str, object]:
    preds = _load_preds(exp, out_dir)
    pooled = _pooled(preds)
    merged = pooled.merge(manifest, on="participant_id", how="left", suffixes=("", "_m"))
    y = merged["label"].to_numpy()
    p = merged["prob"].to_numpy()
    logit = merged["logit"].to_numpy() if "logit" in merged.columns else _pseudo_logit(p)

    conf = ConfoundEvaluator()
    # Confound matrix: gender + z-scored severity (proxy for interview signal).
    C_cols = []
    if "gender" in merged:
        C_cols.append(merged["gender"].fillna(0).astype(float).to_numpy())
    C = np.stack(C_cols, axis=1) if C_cols else np.zeros((len(y), 0))

    report: Dict[str, object] = {
        "experiment": exp,
        "auc": roc_auc(y, p),
        "residualized_auc_gender": conf.residualized_auc(y, logit, C),
    }
    if "gender" in merged:
        report["auc_by_gender"] = conf.partial_auc_by_group(
            y, p, merged["gender"].fillna(0).astype(int).to_numpy())
    # Specificity gap: depression vs a general-distress proxy (elevated PHQ-8
    # severity). If the score tracks depression specifically, the gap is > 0.
    if "severity" in merged and merged["severity"].notna().any():
        sev = merged["severity"].fillna(merged["severity"].median()).to_numpy()
        y_distress = (sev >= np.median(sev)).astype(int)
        report["specificity_gap_vs_distress"] = conf.specificity_gap(y, y_distress, p)
        report["auc_distress_proxy"] = roc_auc(y_distress, p)
    return report


def plot_reliability(exp: str, out_dir: Path, paper_dir: Path, n_bins: int = 10) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pooled = _pooled(_load_preds(exp, out_dir))
    y, p = pooled["label"].to_numpy(), pooled["prob"].to_numpy()
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.digitize(p, bins[1:-1])
    xs, ys, ws = [], [], []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            xs.append(p[m].mean()); ys.append(y[m].mean()); ws.append(m.sum())
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1, label="perfect")
    ax.plot(xs, ys, "o-", color="#2563eb", label=exp)
    ax.set_xlabel("Predicted probability"); ax.set_ylabel("Empirical frequency")
    ax.set_title(f"Reliability — {exp}\nECE={expected_calibration_error(y, p):.3f}")
    ax.legend(loc="upper left", fontsize=8); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.tight_layout(); fig.savefig(paper_dir / f"reliability_{exp}.png", dpi=150)
    plt.close(fig)


def plot_risk_coverage(exp: str, out_dir: Path, paper_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import f1_score

    pooled = _pooled(_load_preds(exp, out_dir))
    y, p = pooled["label"].to_numpy(), pooled["prob"].to_numpy()
    # Confidence = distance from 0.5; keep the most confident first.
    conf = np.abs(p - 0.5)
    order = np.argsort(-conf)
    thr = 0.5
    cov, risk = [], []
    for k in range(5, len(order) + 1):
        idx = order[:k]
        yhat = (p[idx] >= thr).astype(int)
        cov.append(k / len(order))
        risk.append(1 - f1_score(y[idx], yhat, zero_division=0))
    aurc = float(np.trapz(risk, cov))
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot(cov, risk, "-", color="#dc2626", label=f"AURC={aurc:.3f}")
    ax.set_xlabel("Coverage"); ax.set_ylabel("Risk (1 - F1)")
    ax.set_title(f"Risk–coverage — {exp}")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout(); fig.savefig(paper_dir / f"risk_coverage_{exp}.png", dpi=150)
    plt.close(fig)


def tost_pair(a: str, b: str, out_dir: Path, eps: float) -> Dict[str, object]:
    from scipy.stats import ttest_rel

    ra, rb = _per_run_auc(_load_preds(a, out_dir)), _per_run_auc(_load_preds(b, out_dir))
    keys = sorted(set(ra) & set(rb))
    diffs = np.array([ra[k] - rb[k] for k in keys if not (np.isnan(ra[k]) or np.isnan(rb[k]))])
    if len(diffs) < 2:
        return {"a": a, "b": b, "n": len(diffs), "note": "insufficient paired runs"}
    t_p = ttest_rel([ra[k] for k in keys], [rb[k] for k in keys]).pvalue
    tost_p = tost_equivalence(diffs, eps)
    verdict = ("A>B" if (t_p < 0.05 and diffs.mean() > 0) else
               "B>A" if (t_p < 0.05 and diffs.mean() < 0) else
               "equivalent" if (not np.isnan(tost_p) and tost_p < 0.05) else "inconclusive")
    return {"a": a, "b": b, "n": int(len(diffs)), "mean_diff": float(diffs.mean()),
            "ttest_p": float(t_p), "tost_p": float(tost_p), "eps": eps, "verdict": verdict}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exps", required=True, help="Comma-separated experiment names.")
    ap.add_argument("--manifest", default="data/manifests/all.csv")
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--plot", default="", help="Comma-separated exps to plot + confound.")
    ap.add_argument("--tost", default="", help="Comma-separated a:b pairs for TOST.")
    ap.add_argument("--eps", type=float, default=0.03)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    paper_dir = out_dir / "paper"
    paper_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(args.manifest)

    exps = [e.strip() for e in args.exps.split(",") if e.strip()]
    rows = []
    for e in exps:
        try:
            rows.append(build_row(e, out_dir))
        except FileNotFoundError as exc:
            logger.warning("Skipping %s: %s", e, exc)
    df = pd.DataFrame(rows).sort_values("auc_boot", ascending=False)
    df.to_csv(paper_dir / "comparison.csv", index=False)

    # Markdown table.
    cols = ["experiment", "n", "auc_run_mean", "auc_run_std", "auc_boot",
            "auc_ci_lo", "auc_ci_hi", "f1", "sensitivity", "specificity", "ece", "brier"]
    lines = ["# Model comparison (pooled DAIC, leakage-free 5x5 CV)", "",
             "| Experiment | N | AUC (run) | AUC (boot) | 95% CI | F1 | Sens | Spec | ECE | Brier |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        lines.append(
            f"| {r['experiment']} | {int(r['n'])} | "
            f"{r['auc_run_mean']:.3f}±{r['auc_run_std']:.3f} | {r['auc_boot']:.3f} | "
            f"[{r['auc_ci_lo']:.3f}, {r['auc_ci_hi']:.3f}] | "
            f"{r.get('f1', float('nan')):.3f} | {r.get('sensitivity', float('nan')):.3f} | "
            f"{r.get('specificity', float('nan')):.3f} | {r['ece']:.3f} | {r['brier']:.3f} |")
    (paper_dir / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote comparison table (%d experiments) to %s", len(df), paper_dir / "comparison.md")

    # Plots + confound reports.
    plot_exps = [e.strip() for e in args.plot.split(",") if e.strip()]
    for e in plot_exps:
        try:
            plot_reliability(e, out_dir, paper_dir)
            plot_risk_coverage(e, out_dir, paper_dir)
            cr = confound_report(e, out_dir, manifest)
            json.dump(cr, open(paper_dir / f"confound_{e}.json", "w"), indent=2, default=float)
            logger.info("Confound[%s]: resid-AUC(gender)=%.3f spec-gap=%.3f",
                        e, cr.get("residualized_auc_gender", float("nan")),
                        cr.get("specificity_gap_vs_distress", float("nan")))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Plot/confound failed for %s: %s", e, exc)

    # TOST comparisons.
    if args.tost:
        tlines = ["# Paired comparisons (per fold×seed AUC): t-test + TOST", ""]
        for pair in args.tost.split(","):
            if ":" not in pair:
                continue
            a, b = pair.split(":", 1)
            res = tost_pair(a.strip(), b.strip(), out_dir, args.eps)
            tlines.append(f"- **{res['a']} vs {res['b']}** (n={res.get('n')}): "
                          f"mean Δ={res.get('mean_diff', float('nan')):+.3f}, "
                          f"t-p={res.get('ttest_p', float('nan')):.4f}, "
                          f"TOST-p={res.get('tost_p', float('nan')):.4f} → **{res.get('verdict')}**")
        (paper_dir / "tost.md").write_text("\n".join(tlines) + "\n", encoding="utf-8")
        logger.info("Wrote TOST comparisons to %s", paper_dir / "tost.md")


if __name__ == "__main__":
    main()
