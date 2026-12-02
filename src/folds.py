"""Speaker-independent cross-validation folds for IEMOCAP.

Protocol (following Antoniou et al., ICASSP 2023, the usage guideline sent by the
IEMOCAP authors): 10-fold leave-one-speaker-out. In every fold

* **test**  = one speaker,
* **val**   = the other speaker of the *same session* (dialogue partner),
* **train** = the 8 speakers of the other four sessions.

Using the partner as validation speaker means the training data never contains
the test session at all (same room, same scripts, same recording day), so neither
the speaker nor the session can leak into the model. The validation speaker is
used for model selection, temperature scaling (calibration) and choosing the
abstention threshold; the test speaker is only used for the final metrics.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def partner_of(speaker: str) -> str:
    """``Ses01_F`` -> ``Ses01_M`` (each IEMOCAP session has one actress and one actor)."""
    prefix, gender = speaker.rsplit("_", 1)
    return f"{prefix}_{'M' if gender == 'F' else 'F'}"


def make_speaker_folds(meta: pd.DataFrame) -> list[dict]:
    """One fold per speaker, ordered by session and gender (F before M)."""
    speakers = sorted(meta["speaker"].unique())
    folds = []
    for i, test_spk in enumerate(speakers, start=1):
        val_spk = partner_of(test_spk)
        if val_spk not in speakers:
            raise ValueError(f"The partner of {test_spk} ({val_spk}) has no utterances.")
        session = test_spk.split("_")[0]
        train = [s for s in speakers if not s.startswith(session)]
        folds.append({"fold": i, "test_speaker": test_spk, "val_speaker": val_spk,
                      "train_speakers": train})
    return folds


def split_masks(meta: pd.DataFrame, fold: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Boolean masks (train, val, test) over the rows of ``meta`` for one fold."""
    spk = meta["speaker"].to_numpy()
    return (np.isin(spk, fold["train_speakers"]),
            spk == fold["val_speaker"],
            spk == fold["test_speaker"])


def check_folds(meta: pd.DataFrame, folds: list[dict]) -> pd.DataFrame:
    """Verify the protocol and return a per-fold summary table.

    Raises ``AssertionError`` if any speaker or session appears in two splits of
    the same fold, or if some utterance is never tested exactly once.
    """
    rows, tested = [], np.zeros(len(meta), dtype=int)
    for f in folds:
        tr, va, te = split_masks(meta, f)
        assert not (tr & va).any() and not (tr & te).any() and not (va & te).any()
        sessions = {name: set(meta.loc[m, "session"]) for name, m in
                    (("train", tr), ("val", va), ("test", te))}
        assert not sessions["train"] & (sessions["val"] | sessions["test"]), \
            f"Fold {f['fold']}: the test/val session is also in train"
        assert (tr | va | te).all(), f"Fold {f['fold']}: some utterances are in no split"
        tested += te
        rows.append({"fold": f["fold"], "test_speaker": f["test_speaker"],
                     "val_speaker": f["val_speaker"], "n_train": int(tr.sum()),
                     "n_val": int(va.sum()), "n_test": int(te.sum())})
    assert (tested == 1).all(), "Every utterance must be in the test split exactly once"
    return pd.DataFrame(rows).set_index("fold")


def save_folds(path: Path, folds: list[dict], **info) -> None:
    Path(path).write_text(json.dumps({"protocol": info, "folds": folds}, indent=2,
                                     ensure_ascii=False), encoding="utf-8")


def load_folds(path: Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["folds"]
