"""SGMSE+ speech dereverberation with the pretrained EARS-Reverb checkpoint.

This module imports Torch and the optional ``sgmse`` package at the top level. Nothing else imports
it at module level; the effect registry loads it lazily through ``model_cache``.

Setup (see OMISSIONS.md): install ``sgmse`` from the upstream source, then point
``AUDAMIX_DEREVERB_CKPT`` at the checkpoint file, or place it at the default path.
"""

from __future__ import annotations

import os
from math import gcd
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly

from .chunking import chunked

CHECKPOINT_ENV = "AUDAMIX_DEREVERB_CKPT"
DEFAULT_CHECKPOINT = Path.home() / ".cache" / "audamix" / "models" / "sgmse_ears_reverb.ckpt"
# Long inputs are processed in chunks; the diffusion model's memory grows with the chunk length.
CHUNK_SECONDS = 4.0
OVERLAP_SECONDS = 0.5


def checkpoint_path() -> Path:
    raw = os.environ.get(CHECKPOINT_ENV)
    return Path(raw).expanduser() if raw else DEFAULT_CHECKPOINT


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _resample(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate:
        return samples
    divisor = gcd(int(source_rate), int(target_rate))
    return resample_poly(samples, target_rate // divisor, source_rate // divisor)


def _fit_length(samples: np.ndarray, length: int) -> np.ndarray:
    if samples.shape[0] >= length:
        return samples[:length]
    return np.pad(samples, (0, length - samples.shape[0]))


class SgmseDereverb:
    """Dereverberation with the pretrained SGMSE+ model. Load once; call :meth:`enhance`."""

    def __init__(self, path: Path, device: str | None = None) -> None:
        try:
            from sgmse.data_module import SpecsDataModule
            from sgmse.model import ScoreModel
            from sgmse.util.other import pad_spec
        except ImportError as exc:
            raise RuntimeError(
                "AI Dereverb needs the optional sgmse package; install it from the upstream source "
                "(see OMISSIONS.md)."
            ) from exc
        if not path.is_file():
            raise RuntimeError(
                f"The dereverb checkpoint was not found at {path}. Download it as described in "
                f"OMISSIONS.md, or set {CHECKPOINT_ENV} to its location."
            )
        torch.serialization.add_safe_globals([SpecsDataModule])  # the one extra class the file needs
        self.device = device or default_device()
        self._pad_spec = pad_spec
        self.model = ScoreModel.load_from_checkpoint(str(path), map_location=self.device)
        self.model.t_eps = 0.03
        self.model.eval()
        if self.model.backbone == "ncsnpp_48k":
            self.target_rate, self._pad_mode = 48000, "reflection"
        elif self.model.backbone == "ncsnpp_v2":
            self.target_rate, self._pad_mode = 16000, "reflection"
        else:
            self.target_rate, self._pad_mode = 16000, "zero_pad"

    def enhance(self, samples: np.ndarray, rate: int, steps: int) -> np.ndarray:
        """Dereverberate mono or stereo samples; the output has the same shape and rate."""
        data = np.asarray(samples, dtype=np.float64)
        channels = data[:, None] if data.ndim == 1 else data
        outputs = [self._enhance_channel(channels[:, index], rate, steps) for index in range(channels.shape[1])]
        result = np.stack(outputs, axis=1)
        return result[:, 0] if data.ndim == 1 else result

    def _enhance_channel(self, samples: np.ndarray, rate: int, steps: int) -> np.ndarray:
        length = samples.shape[0]
        model_rate = _resample(samples, rate, self.target_rate)
        peak = max(float(np.max(np.abs(model_rate))), 1e-9)
        normalised = model_rate / peak  # one gain for the whole channel, as the upstream script does
        chunk = round(CHUNK_SECONDS * self.target_rate)
        overlap = round(OVERLAP_SECONDS * self.target_rate)
        enhanced = chunked(normalised, chunk, overlap, lambda part: self._run(part, steps))
        back = _resample(enhanced * peak, self.target_rate, rate)
        return _fit_length(back, length)

    def _run(self, part: np.ndarray, steps: int) -> np.ndarray:
        tensor = torch.tensor(part, dtype=torch.float32, device=self.device)[None, :]
        with torch.inference_mode():
            spec = torch.unsqueeze(self.model._forward_transform(self.model._stft(tensor)), 0)
            spec = self._pad_spec(spec, mode=self._pad_mode)
            sampler = self.model.get_pc_sampler(
                "reverse_diffusion", "ald", spec, N=steps, corrector_steps=1, snr=0.5)
            sample, _ = sampler()
            audio = self.model.to_audio(sample.squeeze(), tensor.shape[1])
        return audio.float().cpu().numpy()
