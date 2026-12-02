"""Metadata parsers for IEMOCAP (main dataset) and RAVDESS (pipeline smoke test).

Both parsers return a ``pandas.DataFrame`` with one row per utterance and the same
columns, so the feature extractors and the experiments do not need to know which
dataset they are working with:

    utt_id, dataset, speaker, gender, session, context, label_raw, label,
    start, end, audio_path, video_path, ...

Paths are stored *relative to the dataset root* (POSIX style) so that the metadata
CSV works on every team member's computer, including Windows.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# IEMOCAP
# ---------------------------------------------------------------------------
# Expected layout of the official release (to be checked when the data arrives):
#   IEMOCAP_full_release/Session1/dialog/EmoEvaluation/Ses01F_impro01.txt
#   IEMOCAP_full_release/Session1/sentences/wav/Ses01F_impro01/Ses01F_impro01_F000.wav
#   IEMOCAP_full_release/Session1/dialog/avi/DivX/Ses01F_impro01.avi

IEMOCAP_CODE_TO_4 = {"neu": "neutral", "hap": "happy", "exc": "happy", "sad": "sad", "ang": "angry"}

# Full names used by the individual annotators ("C-E1:  Neutral;") -> 3-letter codes.
IEMOCAP_NAME_TO_CODE = {
    "neutral": "neu", "happiness": "hap", "excited": "exc", "sadness": "sad",
    "anger": "ang", "frustration": "fru", "fear": "fea", "surprise": "sur",
    "disgust": "dis", "other": "oth",
}

_TURN_RE = re.compile(
    r"^\[(?P<start>\d+\.\d+)\s*-\s*(?P<end>\d+\.\d+)\]\s+(?P<utt>\S+)\s+(?P<emo>\S+)\s+"
    r"\[(?P<vad>[^\]]*)\]"
)
_EVAL_RE = re.compile(r"^C-(?P<who>[EF]\d+):\s*(?P<labels>[^(]*)")


def _parse_emo_evaluation(path: Path) -> list[dict]:
    """Parse one ``EmoEvaluation/*.txt`` file.

    Each turn starts with a summary line ``[start - end] utt_id emotion [V, A, D]``
    followed by the individual categorical annotations (``C-E1:``, ``C-E2:``...).
    We keep the consensus label and, as a measure of human uncertainty, the
    fraction of external evaluators (``C-E*``) whose first label matches it.
    """
    rows: list[dict] = []
    current: dict | None = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        match = _TURN_RE.match(line)
        if match:
            if current is not None:
                rows.append(current)
            vad = [float(v) for v in match["vad"].split(",") if v.strip()]
            vad += [np.nan] * (3 - len(vad))
            current = {
                "utt_id": match["utt"],
                "start": float(match["start"]),
                "end": float(match["end"]),
                "label_raw": match["emo"],
                "valence": vad[0],
                "arousal": vad[1],
                "dominance": vad[2],
                "_evaluator_codes": [],
            }
            continue
        ev = _EVAL_RE.match(line)
        if ev and current is not None and ev["who"].startswith("E"):
            first = ev["labels"].split(";")[0].strip().lower()
            current["_evaluator_codes"].append(IEMOCAP_NAME_TO_CODE.get(first, first))
    if current is not None:
        rows.append(current)
    return rows


def load_iemocap_metadata(root: Path) -> pd.DataFrame:
    """Build the utterance table of IEMOCAP from the ``EmoEvaluation`` files.

    Parameters
    ----------
    root : path to ``IEMOCAP_full_release``.
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(
            f"IEMOCAP not found in {root}. Unzip the official release there "
            "(see README, section 'Datos')."
        )

    records: list[dict] = []
    for session_dir in sorted(root.glob("Session[1-5]")):
        session = int(session_dir.name[-1])
        eval_dir = session_dir / "dialog" / "EmoEvaluation"
        for txt in sorted(eval_dir.glob("Ses*.txt")):
            dialog = txt.stem
            for row in _parse_emo_evaluation(txt):
                utt = row["utt_id"]
                gender = utt.split("_")[-1][0]           # "...F000" -> "F"
                codes = row.pop("_evaluator_codes")
                n_eval = len(codes)
                agree = (
                    sum(c == row["label_raw"] for c in codes) / n_eval if n_eval else np.nan
                )
                records.append({
                    **row,
                    "dataset": "iemocap",
                    "session": session,
                    "dialog": dialog,
                    "speaker": f"Ses{session:02d}_{gender}",
                    "gender": gender,
                    # Letter after the session id = actor wearing the motion-capture markers.
                    "mocap_speaker": dialog[5] == gender,
                    "context": "improvised" if "_impro" in dialog else "scripted",
                    "label": IEMOCAP_CODE_TO_4.get(row["label_raw"]),
                    "n_evaluators": n_eval,
                    "annotator_agreement": agree,
                    "audio_path": f"{session_dir.name}/sentences/wav/{dialog}/{utt}.wav",
                    "video_path": f"{session_dir.name}/dialog/avi/DivX/{dialog}.avi",
                })

    df = pd.DataFrame.from_records(records)
    if df.empty:
        raise RuntimeError(f"No EmoEvaluation files were parsed under {root}.")
    df["duration"] = df["end"] - df["start"]
    return df.sort_values("utt_id").reset_index(drop=True)


# ---------------------------------------------------------------------------
# RAVDESS
# ---------------------------------------------------------------------------
# File name: Modality-VocalChannel-Emotion-Intensity-Statement-Repetition-Actor.mp4
#   modality 01 = audio-video, 02 = video only, 03 = audio only
#   vocal channel 01 = speech, 02 = song
RAVDESS_EMOTIONS = {
    "01": "neutral", "02": "calm", "03": "happy", "04": "sad",
    "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised",
}
RAVDESS_TO_4 = {"neutral": "neutral", "happy": "happy", "sad": "sad", "angry": "angry"}


def parse_ravdess_name(stem: str) -> dict:
    """Decode a RAVDESS file name such as ``01-01-03-02-01-01-12``."""
    parts = stem.split("-")
    if len(parts) != 7:
        raise ValueError(f"Not a RAVDESS file name: {stem}")
    modality, channel, emo, intensity, statement, repetition, actor = parts
    actor_id = int(actor)
    label_raw = RAVDESS_EMOTIONS[emo]
    return {
        "utt_id": stem,
        "modality": {"01": "audio-video", "02": "video", "03": "audio"}[modality],
        "vocal_channel": {"01": "speech", "02": "song"}[channel],
        "label_raw": label_raw,
        "label": RAVDESS_TO_4.get(label_raw),
        # Intensity plays the role of "context" in the smoke test.
        "context": {"01": "normal", "02": "strong"}[intensity],
        "statement": int(statement),
        "repetition": int(repetition),
        "speaker": f"Actor_{actor_id:02d}",
        "gender": "M" if actor_id % 2 else "F",
    }


def load_ravdess_metadata(root: Path, speech_only: bool = True) -> pd.DataFrame:
    """Build the clip table of RAVDESS (only audio-video ``.mp4`` clips are kept)."""
    root = Path(root)
    files = sorted(p for p in root.rglob("*.mp4") if not p.name.startswith("."))
    if not files:
        raise FileNotFoundError(
            f"No RAVDESS .mp4 files found under {root}. Download e.g. "
            "'Video_Speech_Actor_01.zip' from Zenodo and unzip it there."
        )
    records = []
    for path in files:
        info = parse_ravdess_name(path.stem)
        if info["modality"] != "audio-video":
            continue                      # video-only clips have no sound
        if speech_only and info["vocal_channel"] != "speech":
            continue
        rel = path.relative_to(root).as_posix()
        records.append({
            **info,
            "dataset": "ravdess",
            "session": int(info["speaker"].split("_")[1]),
            "start": 0.0,
            "end": np.nan,                # whole clip
            "audio_path": rel,            # the audio track is read from the mp4
            "video_path": rel,
        })
    df = pd.DataFrame.from_records(records)
    return df.sort_values("utt_id").reset_index(drop=True)


def describe_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Utterances per speaker and label (useful to see the class imbalance)."""
    return (
        df.assign(label=df["label"].fillna("(descartada)"))
        .pivot_table(index="speaker", columns="label", values="utt_id",
                     aggfunc="count", fill_value=0)
    )


def label_counts(df: pd.DataFrame) -> Counter:
    return Counter(df["label"].dropna())
