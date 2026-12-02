"""Uncertainty helpers for notebook 03: calibration, confidence measures,
abstention and the temporal-persistence decision rule of the smart mirror.

All the "learned" quantities (temperature, abstention threshold) are fitted on
the **validation** speaker of each fold and applied to its **test** speaker,
exactly like the hyper-parameters in notebook 02.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from .config import EMOTIONS_4

LABELS = EMOTIONS_4
PROB_COLS = [f"p_{c}" for c in LABELS]
EPS = 1e-12


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_predictions(path, meta: pd.DataFrame, face_ratio: pd.Series) -> pd.DataFrame:
    """Predictions of notebook 02 (val + test, every fold) joined with metadata."""
    pr = pd.read_csv(path)
    pr["y"] = pr["label"].map({c: i for i, c in enumerate(LABELS)})
    cols = ["speaker", "dialog", "start", "context", "mocap_speaker", "duration", "annotator_agreement"]
    pr = pr.join(meta.set_index("utt_id")[cols], on="utt_id")
    pr["face_ratio"] = pr["utt_id"].map(face_ratio)
    return pr


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------
def nll(P: np.ndarray, y: np.ndarray) -> float:
    """Negative log-likelihood (log-loss) of the true class."""
    return float(-np.log(np.clip(P[np.arange(len(y)), y], EPS, 1)).mean())


def brier(P: np.ndarray, y: np.ndarray) -> float:
    """Multi-class Brier score: mean squared error between probabilities and one-hot labels."""
    return float(((P - np.eye(P.shape[1])[y]) ** 2).sum(1).mean())


def ece(P: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error of the top-label confidence (equal-width bins)."""
    conf, correct = P.max(1), P.argmax(1) == y
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def reliability_bins(P: np.ndarray, y: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    conf, correct = P.max(1), P.argmax(1) == y
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        rows.append({"lo": lo, "hi": hi, "n": int(m.sum()),
                     "confidence": conf[m].mean() if m.any() else np.nan,
                     "accuracy": correct[m].mean() if m.any() else np.nan})
    return pd.DataFrame(rows)


def apply_temperature(P: np.ndarray, T: float) -> np.ndarray:
    """Soften (T > 1) or sharpen (T < 1) the probabilities; the predicted class never changes."""
    logits = np.log(np.clip(P, EPS, 1)) / T
    logits -= logits.max(1, keepdims=True)
    E = np.exp(logits)
    return E / E.sum(1, keepdims=True)


def fit_temperature(P_val: np.ndarray, y_val: np.ndarray) -> float:
    """Temperature that minimises the NLL on the validation speaker (Guo et al., 2017)."""
    res = minimize_scalar(lambda lt: nll(apply_temperature(P_val, np.exp(lt)), y_val),
                          bounds=(-3, 3), method="bounded")
    return float(np.exp(res.x))


def calibrate(pr: pd.DataFrame, models: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Temperature scaling per model and fold.

    Returns the predictions with calibrated probabilities (``q_*`` columns,
    confidence, entropy, correctness) and a table with the temperature of each fold.
    """
    out, temps = [], []
    for model in models:
        for fold, g in pr[pr["model"] == model].groupby("fold"):
            val = g[g["split"] == "val"]
            T = fit_temperature(val[PROB_COLS].to_numpy(), val["y"].to_numpy())
            temps.append({"model": model, "fold": fold, "T": T})
            g = g.copy()
            Q = apply_temperature(g[PROB_COLS].to_numpy(), T)
            for i, c in enumerate(LABELS):
                g[f"q_{c}"] = Q[:, i]
            out.append(g)
    cal = pd.concat(out, ignore_index=True)
    Q = cal[[f"q_{c}" for c in LABELS]].to_numpy()
    cal["pred"] = Q.argmax(1)
    cal["conf"] = Q.max(1)
    cal["entropy"] = -(Q * np.log(np.clip(Q, EPS, 1))).sum(1) / np.log(len(LABELS))   # normalised to [0, 1]
    cal["correct"] = cal["pred"] == cal["y"]
    return cal, pd.DataFrame(temps)


# ---------------------------------------------------------------------------
# Confidence as an error detector
# ---------------------------------------------------------------------------
def error_detection_auroc(correct: np.ndarray, score: np.ndarray) -> float:
    """AUROC of ``score`` for separating correct from wrong predictions (0.5 = useless)."""
    return float(roc_auc_score(correct, score))


# ---------------------------------------------------------------------------
# Abstention
# ---------------------------------------------------------------------------
def coverage_curve(y: np.ndarray, pred: np.ndarray, conf: np.ndarray,
                   coverages=np.linspace(0.1, 1.0, 19)) -> pd.DataFrame:
    """Accuracy and UA on the most confident fraction of the utterances."""
    order = np.argsort(-conf, kind="stable")
    rows = []
    for c in coverages:
        idx = order[: max(1, int(round(c * len(y))))]
        rows.append({"coverage": c, "accuracy": (pred[idx] == y[idx]).mean(),
                     "UA": balanced_accuracy_score(y[idx], pred[idx]), "threshold": conf[idx].min()})
    return pd.DataFrame(rows)


def threshold_for_accuracy(conf: np.ndarray, correct: np.ndarray, target: float, min_kept: int = 20) -> float:
    """Lowest confidence threshold whose accepted predictions reach ``target`` accuracy.

    Fitted on the validation speaker; if no threshold reaches the target the
    service always abstains (threshold = 1).
    """
    order = np.argsort(-conf, kind="stable")
    cum_acc = np.cumsum(correct[order]) / np.arange(1, len(order) + 1)
    ok = np.where(cum_acc >= target)[0]
    ok = ok[ok >= min_kept - 1]
    return float(conf[order][ok.max()]) if len(ok) else 1.0


def abstention_per_fold(cal: pd.DataFrame, model: str, target: float) -> pd.DataFrame:
    rows = []
    for fold, g in cal[cal["model"] == model].groupby("fold"):
        val, test = g[g["split"] == "val"], g[g["split"] == "test"]
        tau = threshold_for_accuracy(val["conf"].to_numpy(), val["correct"].to_numpy(), target)
        keep = test["conf"] >= tau
        kept = test[keep]
        rows.append({"fold": fold, "test_speaker": test["speaker"].iloc[0], "threshold": tau,
                     "coverage": keep.mean(),
                     "accuracy_accepted": kept["correct"].mean() if len(kept) else np.nan,
                     "UA_accepted": balanced_accuracy_score(kept["y"], kept["pred"]) if len(kept) else np.nan,
                     "accuracy_all": test["correct"].mean()})
    return pd.DataFrame(rows).set_index("fold")


# ---------------------------------------------------------------------------
# Temporal persistence (decision logic of the mirror)
# ---------------------------------------------------------------------------
def add_history(test: pd.DataFrame, k_max: int = 3) -> pd.DataFrame:
    """Previous predictions of the *same speaker* in the *same dialogue* (chronological)."""
    t = test.sort_values(["dialog", "speaker", "start"]).copy()
    g = t.groupby(["dialog", "speaker"], sort=False)
    for k in range(1, k_max):
        t[f"pred_m{k}"] = g["pred"].shift(k)
        t[f"sure_m{k}"] = g["sure"].shift(k).astype("boolean").fillna(False).astype(bool)
    t["y_m1"] = g["y"].shift(1)
    return t


def persistent_action(t: pd.DataFrame, action_classes: set[int], k: int) -> pd.Series:
    """Act on turn *t* only if the last ``k`` turns of that speaker share the same
    confident prediction and it is one of ``action_classes``."""
    act = t["pred"].isin(action_classes) & t["sure"]
    for j in range(1, k):
        act &= t[f"sure_m{j}"] & (t[f"pred_m{j}"] == t["pred"])
    return act
