#!/usr/bin/env python
"""Ingest the EATD-Corpus (Chinese) as a second corpus for LOCO transfer tests.

EATD-Corpus layout (after unzipping the OneDrive/Baidu archive):

    <eatd_root>/
      Data/            # training split (83 volunteers)
        1/  2/  ...    # one numbered folder per volunteer
          positive.txt  neutral.txt  negative.txt     # Chinese responses
          positive_out.wav  neutral_out.wav  negative_out.wav
          new_label.txt                               # standard SDS score
      ValidationData/  # validation split (79 volunteers)
        1/  2/  ...

Each volunteer becomes one participant with three segments (the three emotional
topics). Depression label = ``SDS >= threshold`` (default 53). This script:

1. builds participant + segment rows and *appends* them to the existing DAIC
   manifests (``data/manifests/all.csv`` / ``segments.csv``), and
2. extracts the strong (multilingual) text embedding for each segment — and,
   optionally, audio (XLS-R) + eGeMAPS acoustic — into the shared feature cache,
   using the same keys as the DAIC pipeline so LOCO can pool the two corpora.

The EATD ``.txt`` responses are Chinese; the multilingual sentence encoder
embeds them in the same space as the English DAIC responses, which is exactly
what makes a leave-one-corpus-out (cross-lingual) transfer test meaningful.

Usage:
    # after downloading EATD (see README) to data/raw/eatd/
    python scripts/ingest_eatd.py --eatd_root data/raw/eatd --device cuda \
        --extract_audio          # audio/acoustic optional; text is always done
    # then re-run pooled + LOCO:
    python scripts/04_simple_baseline.py --modalities text_strong --C auto \
        --pca 30 --calibrate --threshold youden_inner --exp_name pooled_text_strong
    python scripts/02_run_cv.py --experiment configs/experiments/LOCO_best.yaml \
        --modalities audio,acoustic,text,visual --text_key text_strong
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.features import (  # noqa: E402
    AudioFeatureExtractor,
    FeatureCache,
    OpenSmileAcousticExtractor,
    StrongTextFeatureExtractor,
    load_full_audio,
)
from src.data.splitter import add_corpus_id  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402

logger = get_logger("ingest_eatd")

TOPICS = ["positive", "neutral", "negative"]
SPLIT_DIRS = {"Data": "t", "ValidationData": "v"}  # dir -> id prefix


def _read_label(folder: Path) -> Optional[float]:
    for name in ("new_label.txt", "label.txt"):
        f = folder / name
        if f.exists():
            try:
                return float(f.read_text(encoding="utf-8", errors="ignore").strip().split()[0])
            except (ValueError, IndexError):
                continue
    return None


def _read_text(folder: Path, topic: str) -> str:
    f = folder / f"{topic}.txt"
    if f.exists():
        return f.read_text(encoding="utf-8", errors="ignore").strip()
    return ""


def _audio_path(folder: Path, topic: str) -> Optional[Path]:
    for name in (f"{topic}_out.wav", f"{topic}.wav"):
        p = folder / name
        if p.exists():
            return p
    return None


def discover(eatd_root: Path) -> List[Tuple[str, Path, float]]:
    """Return ``(participant_id, folder, sds)`` for every volunteer found."""
    found: List[Tuple[str, Path, float]] = []
    for split_dir, prefix in SPLIT_DIRS.items():
        base = eatd_root / split_dir
        if not base.is_dir():
            logger.warning("EATD split dir missing: %s", base)
            continue
        for folder in sorted(base.iterdir(), key=lambda p: p.name):
            if not folder.is_dir():
                continue
            sds = _read_label(folder)
            if sds is None:
                logger.warning("No SDS label in %s (skipping)", folder)
                continue
            found.append((f"eatd_{prefix}{folder.name}", folder, sds))
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eatd_root", default="data/raw/eatd")
    ap.add_argument("--manifest", default="data/manifests/all.csv")
    ap.add_argument("--segments", default="data/manifests/segments.csv")
    ap.add_argument("--cache_dir", default="data/interim/features")
    ap.add_argument("--threshold", type=float, default=53.0, help="SDS depression cutoff.")
    ap.add_argument("--text_model",
                    default="sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
    ap.add_argument("--text_key", default="text_strong")
    ap.add_argument("--extract_audio", action="store_true")
    ap.add_argument("--acoustic_backend", default="opensmile", choices=["none", "opensmile"])
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    eatd_root = Path(args.eatd_root)
    if not eatd_root.is_dir():
        logger.error("EATD root '%s' not found. Download the corpus first "
                     "(see this script's docstring / repo README) and unzip so "
                     "that %s/Data and %s/ValidationData exist.",
                     eatd_root, eatd_root, eatd_root)
        sys.exit(1)

    if args.device:
        device = args.device
    else:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"

    volunteers = discover(eatd_root)
    if not volunteers:
        logger.error("No EATD volunteers discovered under %s.", eatd_root)
        sys.exit(1)
    logger.info("Discovered %d EATD volunteers on device=%s.", len(volunteers), device)

    cache = FeatureCache(args.cache_dir)
    text_fx = StrongTextFeatureExtractor(model_name=args.text_model, device=device)
    audio_fx = AudioFeatureExtractor(device=device) if args.extract_audio else None
    smile = OpenSmileAcousticExtractor() if args.acoustic_backend == "opensmile" else None

    man_rows: List[Dict[str, object]] = []
    seg_rows: List[Dict[str, object]] = []

    for pid, folder, sds in volunteers:
        label = int(sds >= args.threshold)
        texts = {t: _read_text(folder, t) for t in TOPICS}
        embs = text_fx.extract_batch([texts[t] for t in TOPICS])
        n_seg = 0
        for i, topic in enumerate(TOPICS):
            seg_id = f"{pid}_seg{i:04d}"
            audio_arr = acoustic_arr = None
            wav = None
            apath = _audio_path(folder, topic)
            if apath is not None and (audio_fx is not None or smile is not None):
                try:
                    wav = load_full_audio(apath)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Audio load failed %s: %s", apath, exc)
            if audio_fx is not None and wav is not None:
                try:
                    audio_arr = audio_fx.extract(wav)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Audio feat failed %s: %s", seg_id, exc)
            if smile is not None and wav is not None:
                try:
                    acoustic_arr = smile.extract(wav)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Acoustic feat failed %s: %s", seg_id, exc)
            feat = {
                "audio": audio_arr,
                "acoustic": acoustic_arr,
                "text": None,
                args.text_key: embs[i].astype("float32"),
                "visual": None,
                "qtype": 9,  # "unknown" question-type id (see segmentation.QTYPES)
                "meta": {"participant_id": pid, "seg_id": seg_id,
                         "corpus": "eatd", "gender": 0, "language": "zh"},
            }
            cache.save(seg_id, feat)
            seg_rows.append({"participant_id": pid, "seg_id": seg_id, "qtype": 9,
                             "start_s": 0.0, "end_s": 0.0})
            n_seg += 1
        man_rows.append({
            "participant_id": pid, "corpus": "eatd", "language": "zh",
            "label": label, "severity": float(sds), "gender": 0, "age": float("nan"),
            "interview_len_s": float("nan"), "comorbidity_ptsd": 0, "n_segments": n_seg,
        })

    # Merge into the existing manifests (replace any prior eatd rows to stay idempotent).
    man = pd.read_csv(args.manifest)
    man = man[man["corpus"] != "eatd"] if "corpus" in man.columns else man
    new_man = pd.concat([man, pd.DataFrame(man_rows)], ignore_index=True)
    new_man = add_corpus_id(new_man.drop(columns=[c for c in ["corpus_id"] if c in new_man.columns]))
    new_man.to_csv(args.manifest, index=False)

    segs = pd.read_csv(args.segments)
    segs = segs[~segs["participant_id"].astype(str).str.startswith("eatd_")]
    new_segs = pd.concat([segs, pd.DataFrame(seg_rows)], ignore_index=True)
    new_segs.to_csv(args.segments, index=False)

    pos = sum(int(r["label"]) for r in man_rows)
    logger.info("Ingested %d EATD participants (%d positive) + %d segments.",
                len(man_rows), pos, len(seg_rows))
    logger.info("Manifests now cover corpora: %s",
                sorted(new_man["corpus"].unique()))
    logger.info("Next: re-run pooled + LOCO (see this script's docstring).")


if __name__ == "__main__":
    main()
