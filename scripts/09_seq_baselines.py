#!/usr/bin/env python
"""Deep sequence comparison baselines (BiLSTM / GRU over utterances).

Re-implements the standard recurrent depression-detection baselines: a
**BiLSTM** or **GRU** applied to the *sequence of per-segment (utterance)
feature vectors* of a participant, with masked attention pooling and a linear
head. This is deliberately a plain, published-style recurrent classifier — no
MIL bag attention, no domain adversary, no Group-DRO — so it is a genuine
external competitor to the proposed model rather than an ablation of it.

Same protocol as every other experiment: participant-level leakage-free CV
(pooled or LOCO), train-fold isotonic calibration + inner-Youden threshold,
multi-seed participant bootstrap CI. Trained and evaluated here — no borrowed
numbers.

Usage:
    python scripts/09_seq_baselines.py --rnn bilstm --modality text_strong \
        --manifest data/manifests/daic_only.csv \
        --cache_dir data/interim/text_strong_cache --exp_name seq_bilstm_text_daic
    python scripts/09_seq_baselines.py --rnn gru --modality audio \
        --manifest data/manifests/daic_only.csv --exp_name seq_gru_audio_daic
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.calibration.calibrators import ProbabilityCalibrator, choose_threshold  # noqa: E402
from src.data.features import FeatureCache  # noqa: E402
from src.data.pooling import infer_dims, segment_sequences  # noqa: E402
from src.data.splitter import LeakageFreeSplitter, add_corpus_id  # noqa: E402
from src.eval.metrics import compute_all_metrics, roc_auc  # noqa: E402
from src.eval.stats import aggregate_seeds, bootstrap_ci  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402

logger = get_logger("seq_baselines")


class SeqClassifier(nn.Module):
    """BiLSTM/GRU over an utterance sequence + masked attention pooling + head."""

    def __init__(self, in_dim: int, d: int = 128, rnn: str = "bilstm", dropout: float = 0.3) -> None:
        super().__init__()
        bidir = rnn == "bilstm"
        cell = nn.LSTM if rnn in ("bilstm", "lstm") else nn.GRU
        self.rnn = cell(in_dim, d, batch_first=True, bidirectional=bidir)
        out = d * (2 if bidir else 1)
        self.attn = nn.Linear(out, 1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(out, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h, _ = self.rnn(x)                                   # (B, T, out)
        a = self.attn(h).squeeze(-1).masked_fill(~mask, -1e4)
        w = torch.softmax(a, dim=1).unsqueeze(-1)            # (B, T, 1)
        z = (w * h).sum(1)                                   # (B, out)
        return self.fc(self.drop(z)).squeeze(-1)             # (B,)


def build_participant_seqs(pids, segs_by_pid, cache, dims, modality) -> Dict[str, np.ndarray]:
    return {p: segment_sequences(segs_by_pid[p], cache, dims, modality) for p in pids}


def collate(seqs: List[np.ndarray], device: str) -> Tuple[torch.Tensor, torch.Tensor]:
    lengths = [s.shape[0] for s in seqs]
    tmax = max(lengths)
    dim = seqs[0].shape[1]
    x = torch.zeros(len(seqs), tmax, dim)
    mask = torch.zeros(len(seqs), tmax, dtype=torch.bool)
    for i, s in enumerate(seqs):
        x[i, : s.shape[0]] = torch.as_tensor(s, dtype=torch.float32)
        mask[i, : s.shape[0]] = True
    return x.to(device), mask.to(device)


def train_fold(Xtr, ytr, Xva, yva, in_dim, args, device) -> SeqClassifier:
    model = SeqClassifier(in_dim, d=args.d, rnn=args.rnn, dropout=args.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    pw = torch.tensor(max((np.array(ytr) == 0).sum() / max((np.array(ytr) == 1).sum(), 1), 1.0),
                      device=device)
    best_auc, best_state, no_imp = -np.inf, copy.deepcopy(model.state_dict()), 0
    idx = np.arange(len(Xtr))
    for epoch in range(args.epochs):
        model.train()
        np.random.shuffle(idx)
        for b in range(0, len(idx), args.batch):
            bi = idx[b : b + args.batch]
            x, m = collate([Xtr[i] for i in bi], device)
            yb = torch.tensor([ytr[i] for i in bi], dtype=torch.float32, device=device)
            logit = model(x, m)
            loss = F.binary_cross_entropy_with_logits(logit, yb, pos_weight=pw)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        # early stop on inner-val AUC
        p = predict(model, Xva, device)
        auc = roc_auc(np.array(yva), p)
        auc = auc if not math.isnan(auc) else -np.inf
        if auc > best_auc + 1e-5:
            best_auc, best_state, no_imp = auc, copy.deepcopy(model.state_dict()), 0
        else:
            no_imp += 1
            if no_imp >= args.patience:
                break
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict(model, seqs, device, batch=32) -> np.ndarray:
    model.eval()
    out = []
    for b in range(0, len(seqs), batch):
        x, m = collate(seqs[b : b + batch], device)
        out.append(torch.sigmoid(model(x, m)).cpu().numpy())
    return np.concatenate(out) if out else np.array([])


@torch.no_grad()
def logits(model, seqs, device, batch=32) -> np.ndarray:
    model.eval()
    out = []
    for b in range(0, len(seqs), batch):
        x, m = collate(seqs[b : b + batch], device)
        out.append(model(x, m).cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rnn", default="bilstm", choices=["bilstm", "lstm", "gru"])
    ap.add_argument("--modality", default="text_strong")
    ap.add_argument("--manifest", default="data/manifests/daic_only.csv")
    ap.add_argument("--segments", default="data/manifests/segments.csv")
    ap.add_argument("--cache_dir", default="data/interim/features")
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--mode", default="pooled", choices=["pooled", "loco"])
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--inner_val_frac", type=float, default=0.2)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--exp_name", required=True)
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    manifest = pd.read_csv(args.manifest)
    if "corpus_id" not in manifest.columns:
        manifest = add_corpus_id(manifest)
    segments = pd.read_csv(args.segments)
    cache = FeatureCache(args.cache_dir)
    dims = infer_dims(segments, cache, [args.modality])
    in_dim = dims[args.modality]
    logger.info("rnn=%s modality=%s in_dim=%d mode=%s device=%s",
                args.rnn, args.modality, in_dim, args.mode, device)

    segs_by_pid = {pid: g["seg_id"].tolist() for pid, g in segments.groupby("participant_id")}
    pids = [p for p in manifest["participant_id"] if p in segs_by_pid]
    logger.info("Building %d participant sequences...", len(pids))
    seqs = build_participant_seqs(pids, segs_by_pid, cache, dims, args.modality)
    label_by_pid = dict(zip(manifest["participant_id"], manifest["label"]))
    y_by_pid = {p: int(label_by_pid[p]) for p in pids}
    man_used = manifest[manifest["participant_id"].isin(pids)].reset_index(drop=True)

    from sklearn.model_selection import train_test_split

    per_run: List[Dict[str, float]] = []
    all_pred = {"participant_id": [], "label": [], "prob": [], "fold": [], "seed": []}
    for seed in [int(s) for s in args.seeds.split(",")]:
        set_seed(seed)
        splitter = LeakageFreeSplitter(man_used, n_folds=args.n_folds, seed=seed, mode=args.mode)
        for fold, (tr, te) in enumerate(splitter.folds()):
            ytr_all = [y_by_pid[p] for p in tr]
            strat = ytr_all if len(set(ytr_all)) > 1 else None
            itr, iva = train_test_split(tr, test_size=args.inner_val_frac,
                                        random_state=seed, stratify=strat)
            Xtr = [seqs[p] for p in itr]; ytr = [y_by_pid[p] for p in itr]
            Xva = [seqs[p] for p in iva]; yva = [y_by_pid[p] for p in iva]
            Xte = [seqs[p] for p in te]; yte = np.array([y_by_pid[p] for p in te])

            model = train_fold(Xtr, ytr, Xva, yva, in_dim, args, device)
            # calibrate + threshold on inner-val (train-fold only)
            va_logit = logits(model, Xva, device)
            cal = ProbabilityCalibrator("isotonic").fit(va_logit, np.array(yva))
            thr = choose_threshold(np.array(yva), cal.transform(va_logit), "youden_inner")
            te_logit = logits(model, Xte, device)
            prob = np.asarray(cal.transform(te_logit))

            rm = compute_all_metrics(yte, prob, threshold=thr); rm["threshold"] = float(thr)
            per_run.append(rm)
            for j, p in enumerate(te):
                all_pred["participant_id"].append(p); all_pred["label"].append(int(yte[j]))
                all_pred["prob"].append(float(prob[j])); all_pred["fold"].append(fold)
                all_pred["seed"].append(seed)
        logger.info("  seed %d done", seed)

    pred_df = pd.DataFrame(all_pred)
    pooled = pred_df.groupby("participant_id").agg(
        label=("label", "first"), prob=("prob", "mean")).reset_index()
    auc_mean, (lo, hi) = bootstrap_ci(pooled["label"].to_numpy(), pooled["prob"].to_numpy())
    agg = aggregate_seeds(per_run)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    json.dump({"experiment": args.exp_name, "rnn": args.rnn, "modality": args.modality,
               "n_participants": len(pooled), "mode": args.mode, "in_dim": in_dim,
               "aggregate": agg, "auc_bootstrap": {"mean": auc_mean, "ci95": [lo, hi]}},
              open(out_dir / f"{args.exp_name}_summary.json", "w"), indent=2, default=float)
    pred_df.to_csv(out_dir / f"{args.exp_name}_preds.csv", index=False)
    logger.info("=== %s (%s/%s) === AUC(run) %.3f±%.3f | boot %.3f [%.3f,%.3f] | F1 %.3f ECE %.3f",
                args.exp_name, args.rnn, args.modality, agg["auc"]["mean"], agg["auc"]["std"],
                auc_mean, lo, hi, agg["f1"]["mean"], agg["ece"]["mean"])


if __name__ == "__main__":
    main()
