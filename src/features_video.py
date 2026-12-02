"""Facial features for each utterance with MediaPipe Face Landmarker.

For every sampled frame MediaPipe returns 52 *blendshape* scores in [0, 1]
(``mouthSmileLeft``, ``browDownRight``, ``jawOpen``...). They describe facial
muscle activity, similar to Action Units, and - unlike raw images or the 478 3-D
landmarks - they do not allow reconstructing the face, which fits the privacy
requirements of the smart mirror.

Per utterance we store:
* ``mean`` and ``std`` of every blendshape over the frames where a face was found
  (52 x 2 = 104 features);
* ``face_ratio``: fraction of sampled frames with a detected face (quality control
  and an input to the uncertainty/abstention logic).
"""

from __future__ import annotations

import math
import urllib.request
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .config import FACE_LANDMARKER_PATH, FACE_LANDMARKER_URL, VIDEO_FPS_SAMPLED

# Order used by MediaPipe's face_blendshapes output (category index 0..51).
BLENDSHAPE_NAMES = [
    "_neutral", "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft",
    "browOuterUpRight", "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft",
    "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight",
    "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft",
    "eyeSquintRight", "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen",
    "jawRight", "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft",
    "mouthFrownRight", "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight", "mouthRollLower",
    "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthSmileLeft", "mouthSmileRight",
    "mouthStretchLeft", "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight",
    "noseSneerLeft", "noseSneerRight",
]
N_BLENDSHAPES = len(BLENDSHAPE_NAMES)  # 52


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def ensure_face_landmarker(path: Path = FACE_LANDMARKER_PATH, url: str = FACE_LANDMARKER_URL) -> Path:
    """Download the MediaPipe model (~4 MB) the first time it is needed."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Descargando el modelo de MediaPipe en {path} ...")
        urllib.request.urlretrieve(url, path)
    return path


class BlendshapeExtractor:
    """Wrapper around ``mediapipe.tasks.vision.FaceLandmarker`` (IMAGE mode)."""

    def __init__(self, model_path: Path = FACE_LANDMARKER_PATH, min_confidence: float = 0.5,
                 max_faces: int = 3, tiles: bool = False, tile_size: int = 384,
                 fine_tile_frac: float | None = 0.5, min_face_frac: float = 0.005):
        """``tiles=True``: look for the face in 3 overlapping square tiles of the
        image, each upscaled to ``tile_size`` px, instead of in the whole image.

        MediaPipe's face detector works on a downscaled square version of the
        input, so a small face in a wide or tall image (the case of IEMOCAP: each
        speaker fills ~1/8 of a 360x260 panel) is often missed. Square tiles
        keep the aspect ratio and make the face several times larger.

        ``fine_tile_frac``: only when the first search finds nothing, try again
        with a 2 x 4 grid of smaller tiles (side = this fraction of the image
        height), i.e. a stronger zoom for faces that are far from the camera.

        ``min_face_frac``: faces smaller than this fraction of the image are
        ignored (in IEMOCAP the speaker's face covers ~0.7-3 % of the panel,
        people in the background ~0.3 %).
        """
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        # The model is passed as bytes: on Windows MediaPipe can fail to open
        # paths with spaces or accents (our project folder has both).
        model_bytes = Path(model_path).read_bytes()
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=model_bytes),
            running_mode=vision.RunningMode.IMAGE,
            # Several faces are detected and the largest one is kept: in IEMOCAP the
            # crew sometimes appears in the background behind the speaker.
            num_faces=max_faces,
            min_face_detection_confidence=min_confidence,
            min_face_presence_confidence=min_confidence,
            output_face_blendshapes=True,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)
        self.tiles = tiles
        self.tile_size = tile_size
        self.fine_tile_frac = fine_tile_frac
        self.min_face_frac = min_face_frac

    def _detect(self, rgb: np.ndarray, scale_area: float):
        """All faces in ``rgb`` as ``(area in original pixels, blendshapes)``."""
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                               data=np.ascontiguousarray(rgb))
        result = self.landmarker.detect(image)
        faces = []
        for lm, bs in zip(result.face_landmarks, result.face_blendshapes):
            area = (max(p.x for p in lm) - min(p.x for p in lm)) * (max(p.y for p in lm) - min(p.y for p in lm))
            faces.append((area * scale_area, bs))
        return faces

    def _square_tiles(self, rgb: np.ndarray):
        """Up to 3 overlapping square tiles along the longer side, upscaled."""
        import cv2

        h, w = rgb.shape[:2]
        side = min(h, w)
        starts = np.unique(np.linspace(0, max(h, w) - side, 3).astype(int))
        for s in starts:
            tile = rgb[:, s:s + side] if w >= h else rgb[s:s + side, :]
            yield cv2.resize(tile, (self.tile_size, self.tile_size), interpolation=cv2.INTER_CUBIC), side * side

    def _fine_tiles(self, rgb: np.ndarray):
        """2 x 4 grid of overlapping square tiles of side ``fine_tile_frac * height``."""
        import cv2

        h, w = rgb.shape[:2]
        side = max(32, int(self.fine_tile_frac * min(h, w)))
        for y in np.unique(np.linspace(0, h - side, 2).astype(int)):
            for x in np.unique(np.linspace(0, w - side, 4).astype(int)):
                tile = rgb[y:y + side, x:x + side]
                yield cv2.resize(tile, (self.tile_size, self.tile_size), interpolation=cv2.INTER_CUBIC), side * side

    def __call__(self, rgb: np.ndarray) -> np.ndarray | None:
        """Blendshape scores ``(52,)`` of the largest face in an RGB frame, or ``None``."""
        min_area = self.min_face_frac * rgb.shape[0] * rgb.shape[1]
        if self.tiles:
            faces = [f for tile, area in self._square_tiles(rgb) for f in self._detect(tile, area)
                     if f[0] >= min_area]
            if not faces and self.fine_tile_frac:
                faces = [f for tile, area in self._fine_tiles(rgb) for f in self._detect(tile, area)
                         if f[0] >= min_area]
        else:
            faces = self._detect(rgb, rgb.shape[0] * rgb.shape[1])
        if not faces:
            return None
        # Largest face (in original pixels) = the speaker in the foreground, not the
        # crew in the background. Overlapping tiles may find the same face twice.
        _, blendshapes = max(faces, key=lambda f: f[0])
        scores = np.full(N_BLENDSHAPES, np.nan, dtype=np.float32)
        for cat in blendshapes:
            scores[cat.index] = cat.score
        return scores

    def close(self) -> None:
        self.landmarker.close()


# ---------------------------------------------------------------------------
# Frame sampling
# ---------------------------------------------------------------------------
def trim_black_borders(frame: np.ndarray, threshold: float = 12.0) -> np.ndarray:
    """Remove the black letterbox bands above and below the image (IEMOCAP has them)."""
    rows = np.where(frame.mean(axis=(1, 2)) > threshold)[0]
    if len(rows) == 0:
        return frame
    return frame[rows[0]: rows[-1] + 1]


def open_video(path: Path):
    """Open a video forcing OpenCV's FFmpeg backend.

    On Windows OpenCV may pick the Media Foundation backend, whose frame seeking
    is unreliable with old DivX ``.avi`` files such as IEMOCAP's.
    """
    import cv2

    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"OpenCV cannot open {path}")
    return cap


def iter_video_frames(path: Path, start: float | None = None, end: float | None = None,
                      fps_sampled: float = VIDEO_FPS_SAMPLED,
                      crop: tuple[float, float] | None = None,
                      trim_borders: bool = True) -> Iterator[np.ndarray]:
    """Yield RGB frames between ``start`` and ``end`` seconds at ~``fps_sampled`` Hz.

    ``crop=(x0, x1)`` keeps only that horizontal fraction of the frame (e.g.
    ``(0.5, 1.0)`` = right half), useful when two people share the same image.
    ``trim_borders`` removes black letterbox bands first.
    Frames are only kept in memory; nothing is written to disk.
    """
    import cv2

    cap = open_video(path)
    try:
        native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 10**9
        first = 0 if start is None or math.isnan(start) else int(round(start * native_fps))
        last = n_frames - 1 if end is None or math.isnan(end) else min(
            n_frames - 1, int(round(end * native_fps)))
        step = max(1, int(round(native_fps / fps_sampled)))
        if first > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        idx = first
        while idx <= last:
            ok, frame = cap.read()        # sequential reading is more reliable than seeking
            if not ok:
                break
            if (idx - first) % step == 0:
                if trim_borders:
                    frame = trim_black_borders(frame)
                if crop is not None:
                    w = frame.shape[1]
                    frame = frame[:, int(crop[0] * w): int(crop[1] * w)]
                yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            idx += 1
    finally:
        cap.release()


# ---------------------------------------------------------------------------
# Aggregation and batch extraction
# ---------------------------------------------------------------------------
def aggregate_blendshapes(frame_scores: list[np.ndarray | None]) -> np.ndarray:
    """Summarise the frames of one utterance: ``[mean(52), std(52), face_ratio]``."""
    n_total = len(frame_scores)
    detected = [s for s in frame_scores if s is not None]
    face_ratio = len(detected) / n_total if n_total else 0.0
    if not detected:
        return np.concatenate([np.full(2 * N_BLENDSHAPES, np.nan, dtype=np.float32),
                               [face_ratio]]).astype(np.float32)
    arr = np.vstack(detected)
    return np.concatenate([np.nanmean(arr, axis=0), np.nanstd(arr, axis=0),
                           [face_ratio]]).astype(np.float32)


def feature_columns() -> list[str]:
    return ([f"{n}_mean" for n in BLENDSHAPE_NAMES]
            + [f"{n}_std" for n in BLENDSHAPE_NAMES] + ["face_ratio"])


def iter_segment_frames(path: Path, segments: list[tuple[float, float, tuple | None]],
                        fps_sampled: float = VIDEO_FPS_SAMPLED,
                        trim_borders: bool = True) -> Iterator[tuple[int, np.ndarray]]:
    """Read a video **once, sequentially**, and yield ``(segment index, RGB frame)``.

    ``segments`` is a list of ``(start_s, end_s, crop)``; ``end_s = nan`` means
    "until the end". Frames are never sought (no ``cap.set``): seeking in old
    DivX files is unreliable on some platforms and returned wrong/corrupted
    frames on Windows. ``grab()`` skips the frames we do not need cheaply.
    Several segments may overlap in time (both people talking at once).
    """
    import cv2

    cap = open_video(path)
    try:
        native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 10**9
        step = max(1, int(round(native_fps / fps_sampled)))
        bounds = []
        for start, end, _ in segments:
            first = 0 if start is None or math.isnan(start) else int(round(start * native_fps))
            last = n_frames - 1 if end is None or math.isnan(end) else int(round(end * native_fps))
            bounds.append((first, min(last, n_frames - 1)))
        last_needed = max(b[1] for b in bounds)
        idx = 0
        while idx <= last_needed:
            if not cap.grab():
                break
            active = [i for i, (f, l) in enumerate(bounds) if f <= idx <= l and (idx - f) % step == 0]
            if active:
                ok, frame = cap.retrieve()
                if ok:
                    if trim_borders:
                        frame = trim_black_borders(frame)
                    for i in active:
                        crop = segments[i][2]
                        out = frame
                        if crop is not None:
                            w = frame.shape[1]
                            out = frame[:, int(crop[0] * w): int(crop[1] * w)]
                        yield i, cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
            idx += 1
    finally:
        cap.release()


def extract_video_features(meta: pd.DataFrame, dataset_root: Path,
                           extractor: Callable[[np.ndarray], np.ndarray | None],
                           crop_fn: Callable[[object], tuple[float, float] | None] | None = None,
                           fps_sampled: float = VIDEO_FPS_SAMPLED,
                           frame_transform: Callable[[np.ndarray], np.ndarray] | None = None):
    """Blendshape statistics for every utterance of ``meta``.

    Each video (one per IEMOCAP dialogue) is decoded once, sequentially, and
    its frames are assigned to the utterances it contains.
    ``crop_fn(row)`` may return the horizontal region where the *current speaker*
    is (needed for IEMOCAP, where both interlocutors share the frame).
    ``frame_transform(rgb)`` is applied to every frame before the extractor (used
    in notebook 04 to degrade the RAVDESS video in a controlled way).

    Returns ``(features_df indexed by utt_id, failures)``.
    """
    dataset_root = Path(dataset_root)
    results: dict[str, np.ndarray] = {}
    failures = []
    progress = tqdm(total=len(meta), desc="video")
    for video_path, group in meta.groupby("video_path", sort=False):
        rows = list(group.itertuples(index=False))
        try:
            segments = [(r.start, r.end, crop_fn(r) if crop_fn is not None else None) for r in rows]
            scores: list[list] = [[] for _ in rows]
            for i, frame in iter_segment_frames(dataset_root / video_path, segments, fps_sampled):
                if frame_transform is not None:
                    frame = frame_transform(frame)
                scores[i].append(extractor(frame))
        except Exception as exc:
            failures += [(r.utt_id, f"{type(exc).__name__}: {exc}") for r in rows]
            progress.update(len(rows))
            continue
        for r, sc in zip(rows, scores):
            if sc:
                results[r.utt_id] = aggregate_blendshapes(sc)
            else:
                failures.append((r.utt_id, "RuntimeError: no frames read"))
        progress.update(len(rows))
    progress.close()
    utt_ids = [u for u in meta["utt_id"] if u in results]
    df = pd.DataFrame(np.vstack([results[u] for u in utt_ids]) if utt_ids
                      else np.empty((0, len(feature_columns()))),
                      index=pd.Index(utt_ids, name="utt_id"), columns=feature_columns())
    return df, failures
