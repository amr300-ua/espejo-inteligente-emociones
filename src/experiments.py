"""Experiment helpers for notebook 02 (and 03): data loading, normalisation,
model selection on the validation speaker, metrics and fusion.

Every model follows the same protocol (see ``src/folds.py``):

* the **test** speaker is only used to compute the final metrics;
* every choice (hyper-parameters, HuBERT layer, normalisation, fusion weight)
  is made on the **validation** speaker of the same fold;
* the classifier is always a multinomial logistic regression with balanced
  class weights, so differences between models come from the features.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support)

from .config import EMOTIONS_4, SEED
from .folds import split_masks

LABELS = EMOTIONS_4                      # fixed class order: neutral, happy, sad, angry
FACE_MIN = 0.5                           # min. fraction of frames with a face to trust the video


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@dataclass
class Dataset:
    meta: pd.DataFrame                   # one row per utterance (same order as the arrays)
    y: np.ndarray                        # integer labels (index in LABELS)
    egemaps: np.ndarray                  # (N, 88)
    hubert: np.ndarray                   # (N, 13, 768) float16
    video: np.ndarray                    # (N, 104) blendshape mean/std, NaN if no face
    face_ratio: np.ndarray               # (N,)
    folds: list[dict]
    egemaps_names: list[str] = field(default_factory=list)
    video_names: list[str] = field(default_factory=list)


def load_dataset(features_dir: Path, folds_path: Path) -> Dataset:
    """Load metadata, the three feature sets and the folds, aligned by ``utt_id``."""
    features_dir = Path(features_dir)
    meta = pd.read_csv(features_dir / "metadata_4class.csv")
    ids = meta["utt_id"].tolist()

    ege = pd.read_csv(features_dir / "egemaps.csv", index_col="utt_id").loc[ids]
    vid = pd.read_csv(features_dir / "blendshapes.csv", index_col="utt_id").loc[ids]
    npz = np.load(features_dir / "hubert.npz")
    pos = {str(u): i for i, u in enumerate(npz["utt_ids"])}
    hub = npz["X"][[pos[u] for u in ids]]

    video_cols = [c for c in vid.columns if c != "face_ratio"]
    folds = json.loads(Path(folds_path).read_text(encoding="utf-8"))["folds"]
    y = meta["label"].map({c: i for i, c in enumerate(LABELS)}).to_numpy()
    return Dataset(meta=meta, y=y, egemaps=ege.to_numpy(np.float32), hubert=hub,
                   video=vid[video_cols].to_numpy(np.float32),
                   face_ratio=vid["face_ratio"].to_numpy(np.float32), folds=folds,
                   egemaps_names=list(ege.columns), video_names=video_cols)


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------
def normalize(X: np.ndarray, speakers: np.ndarray, train_mask: np.ndarray, mode: str) -> np.ndarray:
    """Standardise features; missing values (NaN) become 0 = the mean.

    * ``"global"``: mean/std estimated on the training speakers only.
    * ``"speaker"``: every speaker is standardised with his/her own mean/std,
      computed on all of his/her utterances **without labels**. For the test
      speaker this mimics a short unsupervised calibration of the mirror with
      the user's own voice/face; it removes speaker-specific offsets such as a
      naturally high pitch.
    """
    X = X.astype(np.float32, copy=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN columns/speakers
        if mode == "global":
            mu = np.nanmean(X[train_mask], axis=0)
            sd = np.nanstd(X[train_mask], axis=0)
            X = (X - mu) / np.where(sd > 1e-8, sd, 1.0)
        elif mode == "speaker":
            for spk in np.unique(speakers):
                rows = speakers == spk
                mu = np.nanmean(X[rows], axis=0)
                sd = np.nanstd(X[rows], axis=0)
                X[rows] = (X[rows] - np.nan_to_num(mu)) / np.where(np.nan_to_num(sd) > 1e-8, sd, 1.0)
        else:
            raise ValueError(mode)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """UA and macro-F1 (main metrics), weighted F1 and accuracy (WA)."""
    return {
        "UA": balanced_accuracy_score(y_true, y_pred),
        "macro_F1": f1_score(y_true, y_pred, average="macro", labels=range(len(LABELS)), zero_division=0),
        "weighted_F1": f1_score(y_true, y_pred, average="weighted", labels=range(len(LABELS)), zero_division=0),
        "WA": accuracy_score(y_true, y_pred),
    }


def per_class(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    p, r, f, n = precision_recall_fscore_support(y_true, y_pred, labels=range(len(LABELS)), zero_division=0)
    return pd.DataFrame({"precision": p, "recall": r, "F1": f, "n": n}, index=LABELS)


def confusion(y_true: np.ndarray, y_pred: np.ndarray, normalize_rows: bool = True) -> np.ndarray:
    cm = confusion_matrix(y_true, y_pred, labels=range(len(LABELS))).astype(float)
    if normalize_rows:
        cm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    return cm


# ---------------------------------------------------------------------------
# Classifier and model selection
# ---------------------------------------------------------------------------
def fit_logreg(X: np.ndarray, y: np.ndarray, C: float) -> LogisticRegression:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return LogisticRegression(C=C, max_iter=3000, class_weight="balanced",
                                  random_state=SEED).fit(X, y)


@dataclass
class FoldResult:
    fold: int
    params: dict
    val_idx: np.ndarray
    test_idx: np.ndarray
    p_val: np.ndarray
    p_test: np.ndarray
    val_UA: float
    val_scores: list = field(default_factory=list)     # (params, val UA) of every candidate


def select_and_fit(candidates: list[dict], build: Callable[[dict, np.ndarray], np.ndarray],
                   y: np.ndarray, masks: tuple[np.ndarray, np.ndarray, np.ndarray],
                   fit_mask: np.ndarray | None = None, fold: int = 0,
                   refine_C: list[float] | None = None) -> FoldResult:
    """Try every candidate configuration, keep the best on the validation speaker.

    ``build(params, train_mask)`` returns the full feature matrix (all rows) for
    that configuration; ``fit_mask`` optionally restricts the training rows
    (e.g. only utterances where the face is visible). If ``refine_C`` is given,
    a second stage tries those values of C with the best feature configuration
    (cheaper than a full grid when there are many feature options, e.g. the 13
    HuBERT layers).
    """
    tr, va, te = masks
    fit_rows = tr if fit_mask is None else (tr & fit_mask)
    best, scores = None, []
    cache: dict = {}

    def evaluate(params):
        nonlocal best, cache
        feat_key = tuple(sorted((k, v) for k, v in params.items() if k != "C"))
        if feat_key not in cache:
            cache = {feat_key: build(params, tr)}          # keep only one matrix in memory
        X = cache[feat_key]
        clf = fit_logreg(X[fit_rows], y[fit_rows], params["C"])
        p_val = clf.predict_proba(X[va])
        ua = balanced_accuracy_score(y[va], p_val.argmax(1))
        scores.append((params, ua))
        if best is None or ua > best[0] + 1e-9:
            best = (ua, params, clf.predict_proba(X[te]), p_val)

    for params in candidates:
        evaluate(params)
    if refine_C:
        stage1 = best[1]
        for C in refine_C:
            if C != stage1["C"]:
                evaluate({**stage1, "C": C})
    ua, params, p_test, p_val = best
    return FoldResult(fold, params, np.where(va)[0], np.where(te)[0], p_val, p_test, ua, scores)


def run_cv(ds: Dataset, candidates: list[dict] | Callable[[dict], list[dict]], build: Callable,
           fit_mask: np.ndarray | None = None, refine_C: list[float] | None = None,
           n_jobs: int = -1) -> list[FoldResult]:
    """Same model-selection procedure in each of the 10 folds (folds run in parallel).

    ``candidates`` may be a function ``fold -> list`` when the options depend on
    the fold (e.g. early fusion reuses the HuBERT layer chosen in that fold).
    """
    jobs = (delayed(select_and_fit)(candidates(f) if callable(candidates) else candidates,
                                    build, ds.y, split_masks(ds.meta, f), fit_mask, f["fold"], refine_C)
            for f in ds.folds)
    return list(Parallel(n_jobs=n_jobs)(jobs))


# ---------------------------------------------------------------------------
# Feature builders
# ---------------------------------------------------------------------------
def make_builders(ds: Dataset) -> dict[str, Callable]:
    spk = ds.meta["speaker"].to_numpy()

    def egemaps(p, tr):
        return normalize(ds.egemaps, spk, tr, p["norm"])

    def hubert(p, tr):
        return normalize(ds.hubert[:, p["layer"]].astype(np.float32), spk, tr, p["norm"])

    def video(p, tr):
        return normalize(ds.video, spk, tr, p["norm"])

    def early(p, tr):
        # Same audio input as the late fusion (HuBERT), so both fusions are comparable.
        return np.hstack([normalize(ds.hubert[:, p["layer"]].astype(np.float32), spk, tr, p["norm"]),
                          normalize(ds.video, spk, tr, p["norm"])])

    return {"egemaps": egemaps, "hubert": hubert, "video": video, "early": early}


def grid(**axes) -> list[dict]:
    """Cartesian product of parameter lists, e.g. ``grid(norm=[...], C=[...])``."""
    out = [{}]
    for k, values in axes.items():
        out = [{**o, k: v} for o in out for v in values]
    return out


# ---------------------------------------------------------------------------
# Majority-class baseline
# ---------------------------------------------------------------------------
def run_majority(ds: Dataset) -> list[FoldResult]:
    res = []
    for f in ds.folds:
        tr, va, te = split_masks(ds.meta, f)
        majority = np.bincount(ds.y[tr], minlength=len(LABELS)).argmax()
        onehot = np.eye(len(LABELS))[majority]
        p_val, p_test = np.tile(onehot, (va.sum(), 1)), np.tile(onehot, (te.sum(), 1))
        res.append(FoldResult(f["fold"], {"class": LABELS[majority]}, np.where(va)[0], np.where(te)[0],
                              p_val, p_test, balanced_accuracy_score(ds.y[va], p_val.argmax(1))))
    return res


# ---------------------------------------------------------------------------
# Late fusion
# ---------------------------------------------------------------------------
def face_gate(face_ratio: np.ndarray, face_min: float = FACE_MIN) -> np.ndarray:
    """Trust in the video, from 0 (no face) to 1 (face in >= ``face_min`` of the frames)."""
    return np.clip(face_ratio / face_min, 0.0, 1.0)


def late_fusion_probs(p_audio: np.ndarray, p_video: np.ndarray, gate: np.ndarray, alpha: float) -> np.ndarray:
    """Weighted average of probabilities; the video weight is ``alpha * gate``.

    Without a visible face (gate = 0) the decision is made by the audio alone.
    """
    w = (alpha * gate)[:, None]
    return (1 - w) * p_audio + w * p_video


def run_late_fusion(ds: Dataset, audio: list[FoldResult], video: list[FoldResult],
                    alphas=np.round(np.arange(0, 1.01, 0.1), 2)) -> list[FoldResult]:
    """Choose ``alpha`` on the validation speaker of each fold, apply it to test."""
    gate = face_gate(ds.face_ratio)
    res = []
    for ra, rv in zip(audio, video):
        assert ra.fold == rv.fold and (ra.val_idx == rv.val_idx).all() and (ra.test_idx == rv.test_idx).all()
        best = max(alphas, key=lambda a: (balanced_accuracy_score(
            ds.y[ra.val_idx], late_fusion_probs(ra.p_val, rv.p_val, gate[ra.val_idx], a).argmax(1)), -a))
        p_val = late_fusion_probs(ra.p_val, rv.p_val, gate[ra.val_idx], best)
        p_test = late_fusion_probs(ra.p_test, rv.p_test, gate[ra.test_idx], best)
        res.append(FoldResult(ra.fold, {"alpha": float(best)}, ra.val_idx, ra.test_idx, p_val, p_test,
                              balanced_accuracy_score(ds.y[ra.val_idx], p_val.argmax(1))))
    return res


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------
def oof_predictions(ds: Dataset, results: list[FoldResult]) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold test probabilities (N, 4) and the fold of each utterance."""
    P = np.zeros((len(ds.y), len(LABELS)))
    fold_of = np.zeros(len(ds.y), dtype=int)
    for r in results:
        P[r.test_idx] = r.p_test
        fold_of[r.test_idx] = r.fold
    return P, fold_of


def fold_metrics(ds: Dataset, results: list[FoldResult]) -> pd.DataFrame:
    rows = []
    for r in results:
        m = compute_metrics(ds.y[r.test_idx], r.p_test.argmax(1))
        rows.append({"fold": r.fold, "test_speaker": ds.meta.loc[r.test_idx[0], "speaker"], **m,
                     "val_UA": r.val_UA, **{f"param_{k}": v for k, v in r.params.items()}})
    return pd.DataFrame(rows).set_index("fold")


def summarize(fm: pd.DataFrame, metrics=("UA", "macro_F1", "weighted_F1", "WA")) -> dict:
    return {m: {"mean": float(fm[m].mean()), "std": float(fm[m].std(ddof=1))} for m in metrics}


def subgroup_metrics(ds: Dataset, P: np.ndarray, groups: pd.Series) -> pd.DataFrame:
    """Metrics of pooled out-of-fold predictions inside each subgroup."""
    rows = []
    pred = P.argmax(1)
    for g, idx in groups.groupby(groups).groups.items():
        idx = np.asarray([ds.meta.index.get_loc(i) for i in idx])
        rows.append({"grupo": g, "n": len(idx), **compute_metrics(ds.y[idx], pred[idx])})
    return pd.DataFrame(rows).set_index("grupo")
