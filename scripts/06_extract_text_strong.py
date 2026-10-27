#!/usr/bin/env python
"""Overlay a *strong* text embedding onto the existing feature cache.

The default ``text`` feature is the ``[CLS]`` vector of a raw XLM-R, which is a
weak sentence representation. This script re-segments each participant (cheap,
transcript-only), re-embeds every segment's text with a strong mean-pooled
sentence encoder (multilingual mpnet by default) and writes it back into each
cached ``<seg_id>.pt`` under a new key (default ``text_strong``), leaving the
original ``text`` untouched for reproducibility.

Downstream:
    * ``04_simple_baseline.py --text_key text_strong`` uses it for the baseline.
    * ``02_run_cv.py --text_key text_strong`` uses it for the deep model.

Usage:
    python scripts/06_extract_text_strong.py \
        --model sentence-transformers/paraphrase-multilingual-mpnet-base-v2 \
        --out_key text_strong --device cuda
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.features import FeatureCache, StrongTextFeatureExtractor  # noqa: E402
from src.data.segmentation import segment_participant  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402

logger = get_logger("extract_text_strong")


def _load_prompt_map(path: str = "configs/prompt2qtype.yaml") -> Dict[str, str]:
    cfg = load_config(path)
    mapping = cfg.get("mapping", {})
    return {k: v for k, v in (mapping.to_dict() if hasattr(mapping, "to_dict") else mapping).items()}


def _resolve(template: str, pid_local: str) -> str:
    return template.replace("{pid}", pid_local)


def _seg_texts_for_participant(row: pd.Series, spec, prompt_map) -> Dict[str, str]:
    """Re-segment a participant and return ``{seg_id: text}`` (deterministic ids)."""
    pid = row["participant_id"]
    pid_local = pid.split("_", 1)[1] if "_" in pid else pid
    transcript_path = spec.get("transcript")
    transcript_df = None
    if transcript_path:
        tp = Path(_resolve(str(transcript_path), pid_local))
        if tp.exists():
            sep = spec.get("transcript_sep", "\t" if tp.suffix == ".csv" else ",")
            transcript_df = pd.read_csv(tp, sep=sep)
    audio_path = _resolve(str(spec.get("audio_dir", "")), pid_local) or None
    try:
        segs = segment_participant(
            participant_id=pid,
            audio_path=audio_path if (audio_path and Path(audio_path).exists()) else None,
            transcript_df=transcript_df,
            prompt_map=prompt_map,
            prompts_speaker=spec.get("prompts_speaker"),
        )
    except Exception as exc:  # pragma: no cover - depends on external data
        logger.warning("Segmentation failed for %s: %s", pid, exc)
        return {}
    return {s.seg_id: s.text for s in segs}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default="data/manifests/all.csv")
    ap.add_argument("--segments", default="data/manifests/segments.csv")
    ap.add_argument("--corpora", default="configs/corpora.yaml")
    ap.add_argument("--cache_dir", default="data/interim/features")
    ap.add_argument("--model", default="sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
    ap.add_argument("--out_key", default="text_strong")
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--overwrite", action="store_true",
                    help="Recompute even if out_key already present in a segment.")
    args = ap.parse_args()

    if args.device:
        device = args.device
    else:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Strong text model=%s device=%s out_key=%s", args.model, device, args.out_key)

    manifest = pd.read_csv(args.manifest)
    segments = pd.read_csv(args.segments)
    corpora = load_config(args.corpora)
    prompt_map = _load_prompt_map()
    cache = FeatureCache(args.cache_dir)
    fx = StrongTextFeatureExtractor(model_name=args.model, device=device, batch_size=args.batch_size)

    spec_by_corpus = {spec.get("corpus", name): spec for name, spec in corpora.items()}
    valid_seg_ids = set(segments["seg_id"].astype(str))

    n_done = 0
    n_seg = 0
    for _, row in manifest.iterrows():
        spec = spec_by_corpus.get(row["corpus"])
        if spec is None:
            continue
        seg_texts = _seg_texts_for_participant(row, spec, prompt_map)
        # Keep only seg_ids that are actually in the cached segments manifest.
        items = [(sid, txt) for sid, txt in seg_texts.items() if sid in valid_seg_ids]
        if not items:
            continue
        # Skip already-done (unless overwrite): check the first segment as a proxy.
        if not args.overwrite:
            todo = []
            for sid, txt in items:
                if not cache.exists(sid):
                    continue
                feat = cache.load(sid)
                if feat.get(args.out_key) is None:
                    todo.append((sid, txt, feat))
            if not todo:
                n_done += 1
                continue
            embs = fx.extract_batch([t for _, t, _ in todo])
            for (sid, _txt, feat), emb in zip(todo, embs):
                feat[args.out_key] = emb
                cache.save(sid, feat)
                n_seg += 1
        else:
            embs = fx.extract_batch([t for _, t in items])
            for (sid, _txt), emb in zip(items, embs):
                if not cache.exists(sid):
                    continue
                feat = cache.load(sid)
                feat[args.out_key] = emb
                cache.save(sid, feat)
                n_seg += 1
        n_done += 1
        if n_done % 25 == 0:
            logger.info("  processed %d participants, %d segments embedded", n_done, n_seg)

    logger.info("Done: %d participants, %d segments embedded into key '%s'",
                n_done, n_seg, args.out_key)


if __name__ == "__main__":
    main()
