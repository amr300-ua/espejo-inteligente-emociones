"""Controlled degradation of the video for the RAVDESS case study (notebook 04).

RAVDESS has frontal 720p video where the face fills ~18 % of the image and is
~400 px wide. In IEMOCAP each speaker's panel is ~360 x 240 px and the face is
only ~43 px wide (~2 % of the panel). To find out whether the *image* is what
limits the video model, we take the **same** RAVDESS clips and make them look
more and more like IEMOCAP, changing one factor at a time:

* ``D0`` original.
* ``D1`` **resolution**: the frame is shrunk until the face has IEMOCAP's size in
  pixels and enlarged back; the framing is unchanged, only detail is lost.
* ``D2`` **framing**: the frame is placed in the middle of a larger canvas (plain
  background), so the face covers the same fraction of the image as in IEMOCAP;
  the face keeps all its pixels.
* ``D3`` **IEMOCAP-like**: D1 + D2 + strong JPEG compression (similar artefacts to
  the 2012 DivX videos). The face ends up with IEMOCAP's size in pixels and as a
  fraction of the image.

Only the image changes: same clips, same audio, same labels, same extractor.
Frames are transformed in memory; nothing is written to disk.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class Degradation:
    name: str
    description: str
    res_scale: float = 1.0           # < 1: fewer pixels on the face
    keep_small: bool = False          # True: do not enlarge back after shrinking (D3)
    canvas_scale: float = 1.0        # > 1: frame pasted in a canvas this many times larger
    jpeg_quality: int | None = None   # None: no compression


def _fill_color(rgb: np.ndarray) -> np.ndarray:
    """Median colour of the image border (the wall behind the actor)."""
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    return np.median(border, axis=0).astype(np.uint8)


def apply(rgb: np.ndarray, d: Degradation) -> np.ndarray:
    """Return a degraded copy of an RGB frame."""
    import cv2

    out = rgb
    h, w = out.shape[:2]
    if d.res_scale < 1.0:
        small = cv2.resize(out, (max(8, round(w * d.res_scale)), max(8, round(h * d.res_scale))),
                           interpolation=cv2.INTER_AREA)
        out = small if d.keep_small else cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if d.canvas_scale > 1.0:
        hh, ww = out.shape[:2]
        H, W = round(hh * d.canvas_scale), round(ww * d.canvas_scale)
        canvas = np.empty((H, W, 3), dtype=np.uint8)
        canvas[:] = _fill_color(out)
        y0, x0 = (H - hh) // 2, (W - ww) // 2
        canvas[y0:y0 + hh, x0:x0 + ww] = out
        out = canvas
    if d.jpeg_quality is not None:
        bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(d.jpeg_quality)])
        out = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(out)


def transform(d: Degradation) -> Callable[[np.ndarray], np.ndarray]:
    return lambda rgb: apply(rgb, d)


def make_levels(face_px_src: float, face_frac_src: float, face_px_ref: float, face_frac_ref: float,
                jpeg_quality: int = 20) -> list[Degradation]:
    """The four levels, from the face size measured in RAVDESS (src) and IEMOCAP (ref).

    ``face_px``: face width in pixels; ``face_frac``: face area / image area.
    """
    s = min(1.0, face_px_ref / face_px_src)                 # pixels on the face
    c = max(1.0, float(np.sqrt(face_frac_src / face_frac_ref)))   # framing (linear factor)
    return [
        Degradation("D0", "original"),
        Degradation("D1", "menos resolución", res_scale=s),
        Degradation("D2", "encuadre lejano", canvas_scale=c),
        Degradation("D3", "tipo IEMOCAP (resolución + encuadre + compresión)",
                    res_scale=s, keep_small=True, canvas_scale=c, jpeg_quality=jpeg_quality),
    ]


# ---------------------------------------------------------------------------
# Face size measurement (OpenCV Haar cascade: fast, no extra model)
# ---------------------------------------------------------------------------
def largest_face(gray: np.ndarray, cascade) -> tuple[float, float] | None:
    """Width and height (px) of the largest frontal face, or ``None``.

    Small images are enlarged x3 first so faces of ~40 px are found too.
    Only used to *measure* sizes; the features still come from MediaPipe.
    """
    import cv2

    up = 3 if gray.shape[0] < 400 else 1
    g = cv2.resize(gray, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC) if up > 1 else gray
    faces = cascade.detectMultiScale(g, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24))
    if len(faces) == 0:
        return None
    x, y, fw, fh = max(faces, key=lambda r: r[2] * r[3])
    return fw / up, fh / up


def measure_faces(frames: list[tuple[str, np.ndarray]]) -> "pd.DataFrame":
    """Face width and fraction of the image for a list of ``(tag, RGB frame)``."""
    import cv2
    import pandas as pd

    cascade = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"))
    rows = []
    for tag, rgb in frames:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        r = largest_face(gray, cascade)
        h, w = gray.shape
        rows.append({"tag": tag, "img_w": w, "img_h": h,
                     "face_px": np.nan if r is None else r[0],
                     "face_frac": np.nan if r is None else r[0] * r[1] / (w * h)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Frames to measure (a few per video; nothing is written to disk)
# ---------------------------------------------------------------------------
def _read_at(cap, k: float):
    """RGB frame at fraction ``k`` of the video, or ``None``."""
    import cv2

    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(k * max(n - 1, 0)))
    ok, frame = cap.read()
    return frame if ok else None


def sample_iemocap_frames(iemocap_root: Path, n_videos: int = 25, per_video: int = 5,
                          seed: int = 0) -> list[tuple[str, np.ndarray]]:
    """Left and right halves of a few frames of ``n_videos`` random IEMOCAP dialogues.

    Tags are ``"iemocap-L"`` / ``"iemocap-R"``. Black letterbox bands are removed
    first, as in the feature extractor.
    """
    import random

    import cv2

    from .features_video import open_video, trim_black_borders

    videos = sorted(p for p in Path(iemocap_root).glob("Session*/dialog/avi/DivX/*.avi")
                    if not p.name.startswith("._"))
    frames = []
    for v in random.Random(seed).sample(videos, min(n_videos, len(videos))):
        cap = open_video(v)
        try:
            for k in np.linspace(0.1, 0.9, per_video):
                frame = _read_at(cap, k)
                if frame is None:
                    continue
                frame = cv2.cvtColor(trim_black_borders(frame), cv2.COLOR_BGR2RGB)
                w = frame.shape[1]
                frames.append(("iemocap-L", frame[:, : w // 2]))
                frames.append(("iemocap-R", frame[:, w // 2:]))
        finally:
            cap.release()
    return frames


def sample_clip_frames(meta: "pd.DataFrame", root: Path, fractions=(0.3, 0.6),
                       tag: str = "ravdess") -> list[tuple[str, np.ndarray]]:
    """A few RGB frames of every clip of ``meta`` (one file per clip, e.g. RAVDESS)."""
    import cv2

    from .features_video import open_video

    frames = []
    for path in meta["video_path"].unique():
        cap = open_video(Path(root) / path)
        try:
            for k in fractions:
                frame = _read_at(cap, k)
                if frame is not None:
                    frames.append((tag, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        finally:
            cap.release()
    return frames


# ---------------------------------------------------------------------------
# Cached steps used by notebook 04 (they need the raw videos only the first time)
# ---------------------------------------------------------------------------
def face_sizes(cache: Path, iemocap_root: Path, ravdess_meta: "pd.DataFrame", ravdess_root: Path,
               force: bool = False) -> "pd.DataFrame":
    """Face width/fraction measured on IEMOCAP and RAVDESS frames (cached in ``cache``)."""
    import pandas as pd

    cache = Path(cache)
    if cache.exists() and not force:
        return pd.read_csv(cache)
    frames = sample_iemocap_frames(iemocap_root) + sample_clip_frames(ravdess_meta, ravdess_root)
    sizes = measure_faces(frames)
    cache.parent.mkdir(parents=True, exist_ok=True)
    sizes.to_csv(cache, index=False)
    return sizes


def reference_sizes(sizes: "pd.DataFrame") -> dict:
    """Median face size in RAVDESS (source) and in IEMOCAP (reference).

    The reference is the **left** half of IEMOCAP: the frontal Haar detector
    only measures well near-frontal faces, and on the right the speaker is
    often in profile and small faces of the crew in the background appear.
    """
    src = sizes[sizes["tag"] == "ravdess"].dropna()
    ref = sizes[sizes["tag"] == "iemocap-L"].dropna()
    return {"face_px_src": float(src["face_px"].median()), "face_frac_src": float(src["face_frac"].median()),
            "face_px_ref": float(ref["face_px"].median()), "face_frac_ref": float(ref["face_frac"].median())}


def _same_spec(old: dict | None, new: dict, tol: float = 1e-6) -> bool:
    """Level parameters are equal up to ``tol`` (floats differ in the last digits between OSes)."""
    if old is None or set(old) != set(new):
        return False
    for k, v in new.items():
        w = old[k]
        if isinstance(v, float) or isinstance(w, float):
            if w is None or v is None or abs(float(w) - float(v)) > tol:
                return False
        elif v != w:
            return False
    return True


def degraded_blendshapes(meta: "pd.DataFrame", root: Path, levels: list[Degradation], out_dir: Path,
                         extractor_factory: Callable[[], object], force: bool = False) -> dict:
    """Blendshape table of every degradation level (cached as CSV in ``out_dir``).

    A cached table is reused only if it was computed with the same level
    parameters (stored in ``levels.json``).
    """
    import json
    from dataclasses import asdict

    import pandas as pd

    from .features_video import extract_video_features

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec_path = out_dir / "levels.json"
    old = json.loads(spec_path.read_text(encoding="utf-8")) if spec_path.exists() else {}
    tables, failures = {}, {}
    for d in levels:
        path = out_dir / f"blendshapes_{d.name}.csv"
        same = _same_spec(old.get(d.name), asdict(d))
        if path.exists() and same and not force:
            tables[d.name] = pd.read_csv(path, index_col="utt_id")
            continue
        extractor = extractor_factory()
        try:
            df, fails = extract_video_features(meta, root, extractor, frame_transform=transform(d))
        finally:
            extractor.close()
        df.to_csv(path)
        tables[d.name], failures[d.name] = df, fails
        old[d.name] = asdict(d)
        spec_path.write_text(json.dumps(old, indent=2, ensure_ascii=False), encoding="utf-8")
    return tables
