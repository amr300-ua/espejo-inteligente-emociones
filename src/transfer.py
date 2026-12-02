"""Apply the IEMOCAP models of notebook 02 to clips of another dataset (notebook 04).

The model we evaluated in notebook 02 is not one classifier but **ten**: one per
fold, each trained on 8 speakers with the hyper-parameters (normalisation,
HuBERT layer, C, fusion weight) chosen on its validation speaker. To apply
"the same model" to new data without choosing anything again, we rebuild those
ten classifiers with the parameters stored in ``results/02_resultados.json``,
calibrate each one with its own temperature (fitted on its validation speaker,
as in notebook 03) and **average their probabilities** (a cross-validation
ensemble). Nothing is tuned on the new dataset.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .experiments import FACE_MIN, LABELS, Dataset, face_gate, fit_logreg, late_fusion_probs, normalize
from .folds import split_masks
from .uncertainty import apply_temperature, fit_temperature

# Feature blocks of each model (late fusion is built from HuBERT + video).
MODEL_BLOCKS = {
    "eGeMAPS + LR (base)": ["egemaps"],
    "HuBERT + LR": ["hubert"],
    "Blendshapes + LR": ["video"],
    "Fusión temprana": ["hubert", "video"],
}


@dataclass
class NewData:
    """Features of the clips of the new dataset (same layout as ``Dataset``)."""
    meta: pd.DataFrame
    y: np.ndarray
    egemaps: np.ndarray
    hubert: np.ndarray
    video: np.ndarray
    face_ratio: np.ndarray


def load_new_data(features_dir: Path, video_table, ref: Dataset) -> NewData:
    """Metadata, audio features and one blendshape table (one degradation level).

    ``video_table``: path of a blendshape CSV or a DataFrame indexed by ``utt_id``.
    """
    features_dir = Path(features_dir)
    meta = pd.read_csv(features_dir / "metadata.csv")
    meta = meta[meta["label"].isin(LABELS)].reset_index(drop=True)
    ids = meta["utt_id"].tolist()
    ege = pd.read_csv(features_dir / "egemaps.csv", index_col="utt_id").loc[ids, ref.egemaps_names]
    npz = np.load(features_dir / "hubert.npz")
    pos = {str(u): i for i, u in enumerate(npz["utt_ids"])}
    hub = npz["X"][[pos[u] for u in ids]]
    vid = video_table if isinstance(video_table, pd.DataFrame) else pd.read_csv(video_table, index_col="utt_id")
    vid = vid.loc[ids]
    y = meta["label"].map({c: i for i, c in enumerate(LABELS)}).to_numpy()
    return NewData(meta, y, ege.to_numpy(np.float32), hub,
                   vid[ref.video_names].to_numpy(np.float32), vid["face_ratio"].to_numpy(np.float32))


def _block(data, name: str, params: dict) -> np.ndarray:
    if name == "hubert":
        return data.hubert[:, params["layer"]].astype(np.float32)
    return getattr(data, name).astype(np.float32)


@dataclass
class FoldModel:
    fold: int
    params: dict
    blocks: list[str]
    clf: object
    stats: dict = field(default_factory=dict)    # block -> (mean, std) of the training speakers
    T: float = 1.0                               # temperature fitted on the validation speaker

    def features(self, data, speakers: np.ndarray, norm: str | None = None) -> np.ndarray:
        """Normalised features of ``data``.

        ``"global"``: with the mean/std of the 8 IEMOCAP training speakers.
        ``"speaker"``: each new speaker with his/her own mean/std (no labels).
        """
        norm = norm or self.params["norm"]
        mats = []
        for b in self.blocks:
            X = _block(data, b, self.params)
            if norm == "global":
                mu, sd = self.stats[b]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    X = (X - mu) / np.where(sd > 1e-8, sd, 1.0)
                X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
            else:
                X = normalize(X, speakers, np.ones(len(X), bool), "speaker")
            mats.append(X)
        return np.hstack(mats)

    def predict(self, data, speakers, calibrated: bool = True, norm: str | None = None) -> np.ndarray:
        P = self.clf.predict_proba(self.features(data, speakers, norm))
        return apply_temperature(P, self.T) if calibrated else P


def fold_params(results_02: dict, model: str) -> list[dict]:
    """Hyper-parameters chosen in each fold (``param_*`` columns of notebook 02)."""
    out = []
    for pf in results_02["models"][model]["per_fold"]:
        p = {k[len("param_"):]: v for k, v in pf.items() if k.startswith("param_")}
        if "layer" in p:
            p["layer"] = int(p["layer"])
        out.append({"fold": pf["fold"], **p})
    return out


def rebuild_fold_models(ds: Dataset, results_02: dict, model: str,
                        norm_override: str | None = None) -> list[FoldModel]:
    """Train again the 10 classifiers of ``model`` exactly as in notebook 02.

    ``norm_override="global"`` forces the global normalisation (ablation).
    """
    blocks = MODEL_BLOCKS[model]
    spk = ds.meta["speaker"].to_numpy()
    folds = {f["fold"]: f for f in ds.folds}
    has_face = ds.face_ratio >= FACE_MIN
    models = []
    for p in fold_params(results_02, model):
        p = dict(p)
        if norm_override:
            p["norm"] = norm_override
        tr, va, te = split_masks(ds.meta, folds[p["fold"]])
        stats, mats = {}, []
        for b in blocks:
            X = _block(ds, b, p)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                stats[b] = (np.nanmean(X[tr], axis=0), np.nanstd(X[tr], axis=0))
            mats.append(normalize(X, spk, tr, p["norm"]))
        X = np.hstack(mats)
        fit_rows = tr & has_face if blocks == ["video"] else tr
        clf = fit_logreg(X[fit_rows], ds.y[fit_rows], p["C"])
        fm = FoldModel(p["fold"], p, blocks, clf, stats)
        fm.T = fit_temperature(clf.predict_proba(X[va]), ds.y[va])
        fm.val_idx, fm.test_idx = np.where(va)[0], np.where(te)[0]
        fm.p_val_raw, fm.p_test_raw = clf.predict_proba(X[va]), clf.predict_proba(X[te])
        models.append(fm)
    return models


@dataclass
class LateFold:
    """Late fusion of one fold: its HuBERT and video models, weight alpha and temperature."""
    fold: int
    audio: FoldModel
    video: FoldModel
    alpha: float
    T: float

    def predict(self, data, speakers, calibrated: bool = True, norm: str | None = None) -> np.ndarray:
        P = late_fusion_probs(self.audio.predict(data, speakers, False, norm),
                              self.video.predict(data, speakers, False, norm),
                              face_gate(data.face_ratio), self.alpha)
        return apply_temperature(P, self.T) if calibrated else P


def rebuild_late_fusion(ds: Dataset, results_02: dict, audio: list[FoldModel],
                        video: list[FoldModel]) -> list[LateFold]:
    gate = face_gate(ds.face_ratio)
    out = []
    for p, a, v in zip(fold_params(results_02, "Fusión tardía"), audio, video):
        assert p["fold"] == a.fold == v.fold
        p_val = late_fusion_probs(a.p_val_raw, v.p_val_raw, gate[a.val_idx], p["alpha"])
        T = fit_temperature(p_val, ds.y[a.val_idx])
        lf = LateFold(p["fold"], a, v, float(p["alpha"]), T)
        lf.p_test_raw = late_fusion_probs(a.p_test_raw, v.p_test_raw, gate[a.test_idx], p["alpha"])
        lf.test_idx = a.test_idx
        out.append(lf)
    return out


def ensemble_predict(models, data, calibrated: bool = True, norm: str | None = None) -> np.ndarray:
    """Average of the (calibrated) probabilities of the 10 fold models."""
    spk = data.meta["speaker"].to_numpy()
    return np.mean([m.predict(data, spk, calibrated, norm) for m in models], axis=0)


# ---------------------------------------------------------------------------
# Small-sample statistics
# ---------------------------------------------------------------------------
def wilson_interval(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a proportion (better than p ± 1.96 SE when n is small)."""
    from scipy.stats import norm as normal

    if n == 0:
        return (np.nan, np.nan)
    z = normal.ppf(0.5 + conf / 2)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(centre - half), float(centre + half)


def bootstrap_ua(y: np.ndarray, pred: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    """95 % interval of the UA, resampling clips **within each class** (stratified)."""
    from sklearn.metrics import balanced_accuracy_score

    rng = np.random.default_rng(seed)
    idx_by_class = [np.where(y == c)[0] for c in np.unique(y)]
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in idx_by_class])
        vals.append(balanced_accuracy_score(y[idx], pred[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
