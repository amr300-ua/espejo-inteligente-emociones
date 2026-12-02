"""Acoustic features for each utterance.

Two complementary representations are extracted from the same waveform:

1. **eGeMAPS v02 functionals** (openSMILE): 88 hand-crafted, interpretable
   descriptors (pitch, loudness, jitter/shimmer, spectral balance...). They are the
   standard baseline in affective computing (Eyben et al., 2016).
2. **Self-supervised embeddings** (HuBERT/wav2vec2 base): the mean over time of
   every hidden layer of a frozen pretrained model. We keep all layers because the
   layers that carry most paralinguistic information are usually the middle ones,
   and choosing one is an experiment, not an extraction decision.

Only these numbers are stored; the waveform is never written to disk.
"""

from __future__ import annotations

import io
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
from tqdm.auto import tqdm

from .config import MAX_AUDIO_SECONDS, SAMPLE_RATE, SSL_MODEL_NAME


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _ffmpeg_exe() -> str:
    """ffmpeg binary shipped with ``imageio-ffmpeg`` (no system install needed on Windows)."""
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def load_audio(path: Path, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Return a mono float32 waveform at ``sr`` Hz.

    ``.wav``/``.flac`` files are read with soundfile; any other container (e.g. the
    ``.mp4`` clips of RAVDESS) is decoded in memory with ffmpeg, so no temporary
    audio file is created.
    """
    path = Path(path)
    if path.suffix.lower() in {".wav", ".flac"}:
        signal, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
        signal = signal.mean(axis=1)
        if file_sr != sr:
            gcd = np.gcd(int(file_sr), int(sr))
            signal = resample_poly(signal, sr // gcd, file_sr // gcd).astype(np.float32)
        return signal

    cmd = [_ffmpeg_exe(), "-v", "error", "-i", str(path), "-vn",
           "-ac", "1", "-ar", str(sr), "-f", "wav", "pipe:1"]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    signal, _ = sf.read(io.BytesIO(proc.stdout), dtype="float32")
    return signal


# ---------------------------------------------------------------------------
# eGeMAPS
# ---------------------------------------------------------------------------
class EGeMAPSExtractor:
    """88 eGeMAPS v02 functionals computed by openSMILE."""

    def __init__(self) -> None:
        import opensmile

        self.smile = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.Functionals,
        )
        self.feature_names: list[str] = list(self.smile.feature_names)

    def __call__(self, signal: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
        values = self.smile.process_signal(signal, sr).to_numpy(dtype=np.float32)
        return values.ravel()


# ---------------------------------------------------------------------------
# Self-supervised speech embeddings
# ---------------------------------------------------------------------------
class SSLEmbeddingExtractor:
    """Mean-pooled hidden states of a frozen self-supervised speech model.

    Output shape per utterance: ``(n_layers + 1, hidden_size)`` (layer 0 is the
    output of the convolutional front-end).
    """

    def __init__(self, model_name: str = SSL_MODEL_NAME, device: str | None = None,
                 max_seconds: float = MAX_AUDIO_SECONDS, model=None, feature_extractor=None):
        import torch
        from transformers import AutoFeatureExtractor, AutoModel

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.max_samples = int(max_seconds * SAMPLE_RATE)
        # ``model``/``feature_extractor`` can be injected (used in tests without internet).
        self.feature_extractor = feature_extractor or AutoFeatureExtractor.from_pretrained(model_name)
        self.model = (model or AutoModel.from_pretrained(model_name)).to(self.device).eval()

    def __call__(self, signal: np.ndarray) -> np.ndarray:
        torch = self.torch
        signal = signal[: self.max_samples]
        if len(signal) < SAMPLE_RATE // 10:          # < 100 ms: pad to get at least a few frames
            signal = np.pad(signal, (0, SAMPLE_RATE // 10 - len(signal)))
        inputs = self.feature_extractor(signal, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        with torch.inference_mode():
            out = self.model(inputs["input_values"].to(self.device), output_hidden_states=True)
        hidden = torch.stack(out.hidden_states, dim=0)      # (L+1, 1, T, D)
        pooled = hidden.mean(dim=2).squeeze(1)              # (L+1, D)
        return pooled.cpu().numpy().astype(np.float32)


# ---------------------------------------------------------------------------
# Batch extraction
# ---------------------------------------------------------------------------
def extract_audio_features(meta: pd.DataFrame, dataset_root: Path,
                           egemaps: EGeMAPSExtractor | None = None,
                           ssl: SSLEmbeddingExtractor | None = None):
    """Load each utterance once and compute the requested representations.

    Returns
    -------
    egemaps_df : DataFrame indexed by ``utt_id`` (88 columns) or ``None``
    ssl_emb    : float16 array ``(N, L+1, D)`` aligned with ``utt_ids`` or ``None``
    utt_ids    : list of the utterances that were processed successfully
    failures   : list of ``(utt_id, error message)``
    """
    dataset_root = Path(dataset_root)
    ege_rows, ssl_rows, utt_ids, failures = [], [], [], []
    for row in tqdm(meta.itertuples(index=False), total=len(meta), desc="audio"):
        try:
            signal = load_audio(dataset_root / row.audio_path)
            ege = egemaps(signal) if egemaps is not None else None
            emb = ssl(signal) if ssl is not None else None
        except Exception as exc:  # keep going, report at the end
            failures.append((row.utt_id, f"{type(exc).__name__}: {exc}"))
            continue
        utt_ids.append(row.utt_id)
        if ege is not None:
            ege_rows.append(ege)
        if emb is not None:
            ssl_rows.append(emb.astype(np.float16))

    egemaps_df = None
    if egemaps is not None and ege_rows:
        egemaps_df = pd.DataFrame(np.vstack(ege_rows), index=pd.Index(utt_ids, name="utt_id"),
                                  columns=egemaps.feature_names)
    ssl_emb = np.stack(ssl_rows) if ssl_rows else None
    return egemaps_df, ssl_emb, utt_ids, failures
