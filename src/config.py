"""Shared configuration for Practica 3 (T8: expressed emotion in multimodal conversations).

All paths are relative to the project root so the code runs on any team member's
computer. Notebooks live in the project root, so ``Path.cwd()`` is the root, as in
Practica 2.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(os.environ.get("P3_ROOT", Path.cwd())).resolve()
DATA = ROOT / "data"
RAW = DATA / "raw"              # original datasets (never redistributed, git-ignored)
FEATURES = DATA / "features"    # extracted features only (no raw audio/video)
MODELS = DATA / "models"        # pretrained model files downloaded at runtime
PREDICTIONS = DATA / "predictions"  # per-utterance model outputs (contain IEMOCAP labels: not shared)
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"

IEMOCAP_ROOT = RAW / "IEMOCAP_full_release"
RAVDESS_ROOT = RAW / "RAVDESS"


def ensure_dirs() -> None:
    """Create the output folders if they do not exist yet."""
    for folder in (DATA, RAW, FEATURES, MODELS, PREDICTIONS, FIGURES, RESULTS):
        folder.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Fix every random seed we use (same helper as in Practica 2)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# Signal processing
# ---------------------------------------------------------------------------
SAMPLE_RATE = 16_000        # both HuBERT/wav2vec2 and IEMOCAP wavs use 16 kHz
VIDEO_FPS_SAMPLED = 5       # frames per second analysed by MediaPipe (speed vs detail)
MAX_AUDIO_SECONDS = 20.0    # longer utterances are truncated for the SSL model (CPU budget)

# Self-supervised speech model. IMPORTANT: use a *base* checkpoint that was NOT
# fine-tuned for emotion. Checkpoints such as "superb/*-er" were trained on IEMOCAP
# and would leak the test sessions into the features.
SSL_MODEL_NAME = "facebook/hubert-base-ls960"

# MediaPipe Face Landmarker (returns 52 blendshape scores per face).
FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
FACE_LANDMARKER_PATH = MODELS / "face_landmarker.task"

# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------
# Four-class setup that is standard for IEMOCAP: "excited" is merged into "happy".
EMOTIONS_4 = ["neutral", "happy", "sad", "angry"]
