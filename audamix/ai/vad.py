"""Silero VAD speech probabilities. Imports Torch and silero-vad; loaded lazily through model_cache.

Silero needs exactly 512 samples per call at 16 kHz (32 ms). Each call returns the probability that
the frame contains speech.
"""

from __future__ import annotations

import numpy as np
import torch

from audamix.ai import model_cache

VAD_RATE = 16000
VAD_FRAME = 512  # samples at 16 kHz = 32 ms


def _model():
    def load():
        try:
            from silero_vad import load_silero_vad
        except ImportError as exc:
            raise RuntimeError(
                "Speech Gate needs the optional silero-vad package: pip install silero-vad"
            ) from exc
        return load_silero_vad()

    return model_cache.get("silero_vad", load)


def speech_probability(mono_16k: np.ndarray) -> np.ndarray:
    """Speech probability (0..1) for every 512-sample frame of a 16 kHz mono signal.

    The last frame is zero-padded. The model state is reset before each signal, so calls are
    independent of each other.
    """
    data = np.asarray(mono_16k, dtype=np.float32)
    frames = max(1, -(-data.shape[0] // VAD_FRAME))
    padded = np.zeros(frames * VAD_FRAME, dtype=np.float32)
    padded[: data.shape[0]] = data
    model = _model()
    model.reset_states()
    probability = np.empty(frames, dtype=np.float64)
    with torch.inference_mode():
        for index in range(frames):
            chunk = torch.from_numpy(padded[index * VAD_FRAME:(index + 1) * VAD_FRAME])
            probability[index] = float(model(chunk, VAD_RATE).reshape(-1)[0])
    return probability
