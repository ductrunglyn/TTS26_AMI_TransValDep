#!/usr/bin/env python
"""Ingest the Androids-Corpus (Italian) as a second corpus for LOCO transfer.

Androids-Corpus provides *audio only* (no transcripts), so we run Whisper ASR on
the Interview-Task speech to recover Italian text, then embed it into the same
multilingual sentence space as DAIC — enabling a genuine cross-lingual
leave-one-corpus-out (LOCO) transfer test of the *linguistic* signal.

Corpus layout (after unzipping ``Androids-Corpus.zip``):

    <root>/Interview-Task/
        audio/       nn_XGmm_t.wav                  # 116 full interviews
        audio_clip/  <speaker>/ *.wav               # 874 turn clips / 116 speakers
        ...
    interview_timedata.csv, fold-list.csv, Androids.conf

Filename convention ``nn_XGmm_t.wav``: ``nn`` speaker id (unique within group),
``X`` = P(atient, depressed) / C(ontrol, healthy), ``G`` = M/F gender, ``mm`` age,
``t`` education level. A participant is uniquely ``nn_X``. We label
``P -> 1`` (depression), ``C -> 0`` (control).

Each participant becomes an MIL bag; each transcribed clip becomes a segment.
Text is embedded with the strong multilingual encoder; audio (XLS-R) and eGeMAPS
acoustic are optional. Rows are appended to the shared DAIC manifests.

Usage:
    python scripts/ingest_androids.py --root data/raw/androids --device cuda \
        --whisper openai/whisper-large-v3-turbo --extract_audio
"""

from __future__ import annotations

import argparse
import re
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

logger = get_logger("ingest_androids")

# nn_XGmm_t : id, condition(P/C), gender(M/F), age, education. Some fields may be 'X'.
NAME_RE = re.compile(r"^(?P<nn>\d+)_(?P<cond>[PC])(?P<gender>[MFX])(?P<age>\d*)_?(?P<edu>\d*)", re.IGNORECASE)


class WhisperTranscriber:
    """Batched Whisper ASR (Italian) via transformers."""

    def __init__(self, model_name: str, device: str, language: str = "italian") -> None:
        self.model_name = model_name
        self.device = device
        self.language = language
        self._proc = None
        self._model = None

    def _lazy(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self._proc = WhisperProcessor.from_pretrained(self.model_name)
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self._model = WhisperForConditionalGeneration.from_pretrained(
            self.model_name, torch_dtype=dtype
        ).to(self.device)
        self._model.eval()
        self._dtype = dtype

    def transcribe(self, wav: np.ndarray, sr: int = 16000) -> str:
        import torch
        self._lazy()
        if wav is None or len(wav) < sr // 5:  # < 0.2s -> nothing
            return ""
        feats = self._proc(wav, sampling_rate=sr, return_tensors="pt").input_features
        feats = feats.to(self.device, self._dtype)
        with torch.no_grad():
            ids = self._model.generate(
                feats, language=self.language, task="transcribe", max_new_tokens=200
            )
        return self._proc.batch_decode(ids, skip_special_tokens=True)[0].strip()


def parse_name(stem: str) -> Optional[Dict[str, object]]:
    m = NAME_RE.match(stem)
    if not m:
        return None
    cond = m.group("cond").upper()
    g = m.group("gender").upper()
    return {
        "pid": f"androids_{m.group('nn')}_{cond}",
        "label": 1 if cond == "P" else 0,
        "gender": 0 if g == "M" else (1 if g == "F" else 0),
        "age": float(m.group("age")) if m.group("age") else float("nan"),
    }


def discover_clips(root: Path) -> Dict[str, Dict[str, object]]:
    """Map participant_id -> {meta, clips:[wavpaths]} from Interview-Task/audio_clip.

    Falls back to the full Interview-Task/audio files (one segment/participant)
    if audio_clip is absent.
    """
    inter = root / "Interview-Task"
    clip_root = inter / "audio_clip"
    parts: Dict[str, Dict[str, object]] = {}

    if clip_root.is_dir():
        for spk_dir in sorted(clip_root.iterdir()):
            if not spk_dir.is_dir():
                continue
            meta = parse_name(spk_dir.name)
            if meta is None:
                # Some datasets name the clip dir by the full stem; try first clip.
                wavs = sorted(spk_dir.glob("*.wav"))
                if not wavs:
                    continue
                meta = parse_name(wavs[0].stem)
                if meta is None:
                    logger.warning("Cannot parse speaker from %s", spk_dir.name)
                    continue
            wavs = sorted(spk_dir.glob("*.wav"))
            if wavs:
                parts.setdefault(meta["pid"], {"meta": meta, "clips": []})["clips"].extend(wavs)

    if not parts:  # fallback: full interview audio, one segment each
        audio_dir = inter / "audio"
        if audio_dir.is_dir():
            for wav in sorted(audio_dir.glob("*.wav")):
                meta = parse_name(wav.stem)
                if meta is None:
                    continue
                parts.setdefault(meta["pid"], {"meta": meta, "clips": []})["clips"].append(wav)
    return parts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="data/raw/androids")
    ap.add_argument("--manifest", default="data/manifests/all.csv")
    ap.add_argument("--segments", default="data/manifests/segments.csv")
    ap.add_argument("--cache_dir", default="data/interim/features")
    ap.add_argument("--whisper", default="openai/whisper-large-v3-turbo")
    ap.add_argument("--text_model",
                    default="sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
    ap.add_argument("--text_key", default="text_strong")
    ap.add_argument("--extract_audio", action="store_true")
    ap.add_argument("--acoustic_backend", default="opensmile", choices=["none", "opensmile"])
    ap.add_argument("--max_clips", type=int, default=0, help="Cap clips/speaker (0=all).")
    ap.add_argument("--device", default=None)
    ap.add_argument("--transcripts_out", default="data/manifests/androids_transcripts.csv")
    args = ap.parse_args()

    root = Path(args.root)
    if not root.is_dir():
        logger.error("Androids root '%s' not found. Download+unzip first.", root)
        sys.exit(1)
    device = args.device or ("cuda" if __import__("torch").cuda.is_available() else "cpu")

    parts = discover_clips(root)
    if not parts:
        logger.error("No Androids participants discovered under %s.", root)
        sys.exit(1)
    n_clips = sum(len(v["clips"]) for v in parts.values())
    logger.info("Discovered %d participants, %d clips (device=%s).", len(parts), n_clips, device)

    cache = FeatureCache(args.cache_dir)
    asr = WhisperTranscriber(args.whisper, device)
    text_fx = StrongTextFeatureExtractor(model_name=args.text_model, device=device)
    audio_fx = AudioFeatureExtractor(device=device) if args.extract_audio else None
    smile = OpenSmileAcousticExtractor() if args.acoustic_backend == "opensmile" else None

    man_rows: List[Dict[str, object]] = []
    seg_rows: List[Dict[str, object]] = []
    tr_rows: List[Dict[str, object]] = []

    for pi, (pid, info) in enumerate(sorted(parts.items())):
        meta = info["meta"]
        clips = info["clips"]
        if args.max_clips > 0:
            clips = clips[: args.max_clips]
        texts, waves = [], []
        for wav_path in clips:
            try:
                wav = load_full_audio(wav_path)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Load fail %s: %s", wav_path, exc)
                wav = None
            waves.append(wav)
            texts.append(asr.transcribe(wav) if wav is not None else "")
        embs = text_fx.extract_batch(texts) if texts else np.zeros((0, 768), np.float32)

        n_seg = 0
        for i, (wav_path, wav, txt) in enumerate(zip(clips, waves, texts)):
            seg_id = f"{pid}_seg{i:04d}"
            audio_arr = acoustic_arr = None
            if audio_fx is not None and wav is not None:
                try:
                    audio_arr = audio_fx.extract(wav)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("audio feat fail %s: %s", seg_id, exc)
            if smile is not None and wav is not None:
                try:
                    acoustic_arr = smile.extract(wav)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("acoustic feat fail %s: %s", seg_id, exc)
            feat = {
                "audio": audio_arr, "acoustic": acoustic_arr, "text": None,
                args.text_key: embs[i].astype("float32") if i < len(embs) else None,
                "visual": None, "qtype": 9,
                "meta": {"participant_id": pid, "seg_id": seg_id,
                         "corpus": "androids", "gender": int(meta["gender"]), "language": "it"},
            }
            cache.save(seg_id, feat)
            seg_rows.append({"participant_id": pid, "seg_id": seg_id, "qtype": 9,
                             "start_s": 0.0, "end_s": 0.0})
            tr_rows.append({"participant_id": pid, "seg_id": seg_id,
                            "file": str(wav_path), "text": txt})
            n_seg += 1
        man_rows.append({
            "participant_id": pid, "corpus": "androids", "language": "it",
            "label": int(meta["label"]), "severity": float("nan"),
            "gender": int(meta["gender"]), "age": meta["age"],
            "interview_len_s": float("nan"), "comorbidity_ptsd": 0, "n_segments": n_seg,
        })
        if (pi + 1) % 10 == 0:
            logger.info("  %d/%d participants transcribed+embedded", pi + 1, len(parts))

    # Persist transcripts (for inspection / reproducibility).
    pd.DataFrame(tr_rows).to_csv(args.transcripts_out, index=False)

    # Merge (idempotent: drop prior androids rows).
    man = pd.read_csv(args.manifest)
    man = man[man["corpus"] != "androids"] if "corpus" in man.columns else man
    new_man = pd.concat([man, pd.DataFrame(man_rows)], ignore_index=True)
    new_man = add_corpus_id(new_man.drop(columns=[c for c in ["corpus_id"] if c in new_man.columns]))
    new_man.to_csv(args.manifest, index=False)

    segs = pd.read_csv(args.segments)
    segs = segs[~segs["participant_id"].astype(str).str.startswith("androids_")]
    new_segs = pd.concat([segs, pd.DataFrame(seg_rows)], ignore_index=True)
    new_segs.to_csv(args.segments, index=False)

    pos = sum(int(r["label"]) for r in man_rows)
    logger.info("Ingested %d Androids participants (%d depressed) + %d segments.",
                len(man_rows), pos, len(seg_rows))
    logger.info("Corpora now: %s | transcripts -> %s",
                sorted(new_man["corpus"].unique()), args.transcripts_out)


if __name__ == "__main__":
    main()
