"""Participant-level feature pooling shared by the linear/ML/sequence baselines.

Each modality is pooled to a per-participant ``[mean || std]`` vector over its
segments (after mean-over-time per segment). Kept in one place so every baseline
(``04_simple_baseline``, ``08_ml_baselines``, ``09_seq_baselines``) reads the
exact same features under the exact same leakage-free protocol.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from .features import FeatureCache


def pool_segment(arr: np.ndarray) -> np.ndarray:
    """Mean over time for a ``(T, F)`` segment (pass-through for ``(F,)``)."""
    a = np.asarray(arr, dtype=np.float64)
    return a.mean(axis=0) if a.ndim == 2 else a


def fit_dim(vec: np.ndarray, d: int) -> np.ndarray:
    """Pad/truncate a 1-D vector to length ``d`` (handles varying cache widths)."""
    vec = np.asarray(vec, dtype=np.float64).reshape(-1)
    if vec.shape[0] == d:
        return vec
    if vec.shape[0] < d:
        return np.concatenate([vec, np.zeros(d - vec.shape[0])])
    return vec[:d]


def modality_vectors(
    seg_ids: List[str], cache: FeatureCache, dims: Dict[str, int], modalities: List[str]
) -> Dict[str, np.ndarray]:
    """Per-modality ``[mean || std]`` participant vector (zeros if absent)."""
    per_mod: Dict[str, List[np.ndarray]] = {m: [] for m in modalities}
    for sid in seg_ids:
        feat = cache.load(sid)
        for m in modalities:
            val = feat.get(m)
            if val is not None:
                per_mod[m].append(fit_dim(pool_segment(val), dims[m]))
    out: Dict[str, np.ndarray] = {}
    for m in modalities:
        d = dims[m]
        if per_mod[m]:
            stack = np.stack(per_mod[m], axis=0)
            out[m] = np.concatenate([stack.mean(0), stack.std(0)])
        else:
            out[m] = np.zeros(2 * d)
    return out


def infer_dims(segments: pd.DataFrame, cache: FeatureCache, modalities: List[str]) -> Dict[str, int]:
    """Global per-modality pooled dim = max over one segment per participant."""
    dims: Dict[str, int] = {}
    seen: set = set()
    for _, r in segments.iterrows():
        pid = r["participant_id"]
        if pid in seen:
            continue
        seen.add(pid)
        try:
            feat = cache.load(r["seg_id"])
        except Exception:
            continue
        for m in modalities:
            v = feat.get(m)
            if v is not None:
                dims[m] = max(dims.get(m, 0), int(pool_segment(v).shape[-1]))
    for m in modalities:
        dims.setdefault(m, 1)
    return dims


def segment_sequences(
    seg_ids: List[str], cache: FeatureCache, dims: Dict[str, int], modality: str
) -> np.ndarray:
    """Return an ``(n_seg, dim)`` sequence of per-segment pooled vectors.

    Used by the sequence baselines (BiLSTM/GRU over utterances). Segments where
    the modality is absent are skipped; an empty result yields a single zero row.
    """
    rows: List[np.ndarray] = []
    for sid in seg_ids:
        feat = cache.load(sid)
        val = feat.get(modality)
        if val is not None:
            rows.append(fit_dim(pool_segment(val), dims[modality]))
    if not rows:
        return np.zeros((1, dims[modality]), dtype=np.float64)
    return np.stack(rows, axis=0)
