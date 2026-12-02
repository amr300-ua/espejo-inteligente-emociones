"""Small helpers to save extracted features and reuse them in later runs.

Feature extraction is the slowest step (HuBERT on CPU), so each table is saved
together with the list of utterances that failed. A later run reuses the file
only if it covers every requested utterance (or that utterance failed before).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


def _failures_path(path: Path) -> Path:
    return Path(path).with_suffix(".failures.json")


def save_failures(path: Path, failures: list[tuple[str, str]]) -> None:
    _failures_path(path).write_text(
        json.dumps([{"utt_id": u, "error": e} for u, e in failures], indent=2), encoding="utf-8")


def load_failures(path: Path) -> list[dict]:
    fp = _failures_path(path)
    return json.loads(fp.read_text(encoding="utf-8")) if fp.exists() else []


def _covers(cached_ids: Iterable[str], path: Path, wanted: Iterable[str]) -> bool:
    known = set(cached_ids) | {f["utt_id"] for f in load_failures(path)}
    return set(wanted) <= known


# -- tables (eGeMAPS, blendshapes) -------------------------------------------
def save_table(path: Path, df: pd.DataFrame, failures: list[tuple[str, str]]) -> None:
    df.to_csv(path, index=True, index_label="utt_id", encoding="utf-8")
    save_failures(path, failures)


def load_table_if_complete(path: Path, wanted_ids: Iterable[str], force: bool = False):
    """Cached DataFrame restricted to ``wanted_ids``, or ``None`` if it must be recomputed."""
    path = Path(path)
    if force or not path.exists():
        return None
    df = pd.read_csv(path, index_col="utt_id", encoding="utf-8")
    wanted = list(wanted_ids)
    if not _covers(df.index, path, wanted):
        return None
    return df.loc[[u for u in wanted if u in df.index]]


# -- arrays (SSL embeddings) ---------------------------------------------------
def save_array(path: Path, utt_ids: list[str], array: np.ndarray,
               failures: list[tuple[str, str]], **info) -> None:
    np.savez_compressed(path, utt_ids=np.array(utt_ids), X=array,
                        info=json.dumps(info))
    save_failures(path, failures)


def load_array_if_complete(path: Path, wanted_ids: Iterable[str], force: bool = False):
    """Cached ``(utt_ids, X)`` restricted to ``wanted_ids``, or ``None``."""
    path = Path(path)
    if force or not path.exists():
        return None
    data = np.load(path)
    ids = [str(u) for u in data["utt_ids"]]
    wanted = list(wanted_ids)
    if not _covers(ids, path, wanted):
        return None
    pos = {u: i for i, u in enumerate(ids)}
    keep = [u for u in wanted if u in pos]
    return keep, data["X"][[pos[u] for u in keep]]
