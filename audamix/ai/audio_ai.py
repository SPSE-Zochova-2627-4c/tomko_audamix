"""Optional, locally executed neural audio restoration backends.

The old implementation used randomly initialized PyTorch modules and called
them AI models. This module uses the released pretrained DeepFilterNet3 model
for denoising. Declipping is exposed through optional VoiceFixer weights; it
does not silently fall back to interpolation.
"""

from __future__ import annotations

import importlib
import sys
import types
from math import gcd
from typing import Any, Optional, Tuple

import numpy as np
import torch
from scipy.signal import resample_poly

from ..data.audio_data import AudioData


class AudioAI:
    """Run pretrained local restoration models on :class:`AudioData`."""

    def __init__(self, model_dir: Optional[str] = None, device: str = "cpu") -> None:
        self.device = torch.device(device)
        self.model_dir = model_dir
        self._df_model: Optional[torch.nn.Module] = None
        self._df_state: Any = None
        self._df_enhance: Any = None
        self._df_error: Optional[Exception] = None
        self._voicefixer: Any = None
        self._voicefixer_error: Optional[Exception] = None

    @staticmethod
    def _channels_first(samples: np.ndarray) -> Tuple[np.ndarray, bool]:
        array = np.asarray(samples, dtype=np.float32)
        if array.ndim == 1:
            return array[None, :], True
        if array.ndim == 2:
            return array.T, False
        raise ValueError("Audio samples must be a 1D mono or 2D (frames, channels) array")

    @staticmethod
    def _restore_shape(channels_first: np.ndarray, mono: bool) -> np.ndarray:
        return channels_first[0] if mono else channels_first.T

    @staticmethod
    def _resample(channels: np.ndarray, source_sr: int, target_sr: int) -> np.ndarray:
        if source_sr == target_sr:
            return channels
        factor = gcd(int(source_sr), int(target_sr))
        up, down = target_sr // factor, source_sr // factor
        return np.stack(
            [resample_poly(channel, up, down).astype(np.float32) for channel in channels], axis=0
        )

    @staticmethod
    def _install_torchaudio_metadata_compat() -> None:
        """Bridge DeepFilterNet 0.5.x's removed torchaudio type module.

        Audamix uses SoundFile for I/O, so this only supplies the annotation
        class expected while importing DeepFilterNet.
        """
        try:
            importlib.import_module("torchaudio.backend.common")
            return
        except (ImportError, ModuleNotFoundError):
            common = types.ModuleType("torchaudio.backend.common")

            class AudioMetaData:
                pass

            common.AudioMetaData = AudioMetaData
            backend = types.ModuleType("torchaudio.backend")
            backend.common = common
            sys.modules.setdefault("torchaudio.backend", backend)
            sys.modules.setdefault("torchaudio.backend.common", common)

    def _load_deepfilter(self) -> None:
        if self._df_model is not None:
            return
        if self._df_error is not None:
            raise RuntimeError(f"DeepFilterNet is unavailable: {self._df_error}") from self._df_error
        try:
            self._install_torchaudio_metadata_compat()
            from df import enhance, init_df
            from df.model import ModelParams

            self._df_model, self._df_state, _ = init_df(
                model_base_dir=self.model_dir,
                default_model="DeepFilterNet3",
                log_file=None,
                log_level="ERROR",
            )
            self._df_enhance = enhance
            self._df_sample_rate = int(ModelParams().sr)
        except Exception as exc:
            self._df_error = exc
            raise RuntimeError(
                "DeepFilterNet is unavailable. Install deepfilternet and its model weights."
            ) from exc

    def _denoise_deepfilter(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
        self._load_deepfilter()
        channels, mono = self._channels_first(samples)
        original_length = channels.shape[-1]
        model_input = self._resample(channels, sample_rate, self._df_sample_rate)
        tensor = torch.from_numpy(model_input).to(self.device)
        with torch.inference_mode():
            enhanced = self._df_enhance(self._df_model, self._df_state, tensor, pad=True)
        result = enhanced.detach().cpu().numpy().astype(np.float32)
        result = self._resample(result, self._df_sample_rate, sample_rate)
        result = result[..., :original_length]
        if result.shape[-1] < original_length:
            result = np.pad(result, ((0, 0), (0, original_length - result.shape[-1])))
        # Not clipped here: the frontend's clip mode decides what happens above full scale.
        return self._restore_shape(result, mono)

    def denoise_samples(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
        """DeepFilterNet3 output with the same shape as ``samples``, as float64, not clipped."""
        return np.asarray(self._denoise_deepfilter(samples, sample_rate), dtype=np.float64)

    def _load_voicefixer(self) -> Any:
        if self._voicefixer is not None:
            return self._voicefixer
        if self._voicefixer_error is not None:
            raise RuntimeError(f"VoiceFixer is unavailable: {self._voicefixer_error}") from self._voicefixer_error
        try:
            module = importlib.import_module("voicefixer")
            self._voicefixer = module.VoiceFixer()
            return self._voicefixer
        except Exception as exc:
            self._voicefixer_error = exc
            raise RuntimeError(
                "VoiceFixer is unavailable or its weights are not installed; declipping was not performed."
            ) from exc

    def denoise(self, audio: AudioData, strength: float = 100.0) -> Tuple[AudioData, str]:
        """Denoise with pretrained DeepFilterNet3.

        ``strength`` is a percentage: 0 returns the input unchanged without running the model,
        100 returns the model output, values in between mix the two (dry/wet).
        """
        if audio.samples is None:
            raise ValueError("No audio data to denoise")
        sample_rate = int(audio.metadata.get("sample_rate", 44100))
        dry = np.asarray(audio.samples, dtype=np.float64)
        share = min(max(float(strength), 0.0), 100.0) / 100.0
        if share <= 0.0:
            processed = dry.copy()
        else:
            wet = self.denoise_samples(dry, sample_rate)
            processed = (1.0 - share) * dry + share * wet
        result = AudioData()
        result.samples = processed
        result.metadata = audio.metadata.copy()
        result.metadata.update({"denoised": True, "ai_model": "DeepFilterNet3",
                                "denoise_strength": float(strength)})
        result.original_samples = np.asarray(audio.samples).copy()
        return result, "Denoising completed with pretrained DeepFilterNet3"

    def declip(self, audio: AudioData, confidence: float = 0.7) -> Tuple[AudioData, str]:
        """Restore clipped speech with optional pretrained VoiceFixer.

        VoiceFixer is speech-only and expects 44.1 kHz. No interpolation or
        randomly initialized model is used when its package/weights are absent.
        """
        del confidence
        if audio.samples is None:
            raise ValueError("No audio data to declip")
        channels, mono = self._channels_first(audio.samples)
        clipped = np.abs(channels) >= 0.999
        if not np.any(clipped):
            result = AudioData()
            result.samples = np.asarray(audio.samples).copy()
            result.metadata = audio.metadata.copy()
            result.metadata["declipped"] = False
            return result, "No hard clipping detected"

        fixer = self._load_voicefixer()
        sample_rate = int(audio.metadata.get("sample_rate", 44100))
        model_input = self._resample(channels, sample_rate, 44100)
        # VoiceFixer returns each channel as (1, frames); flatten so the stack is (channels, frames).
        restored = [np.asarray(fixer.restore_inmem(channel, cuda=self.device.type == "cuda"),
                               dtype=np.float32).reshape(-1) for channel in model_input]
        output = self._resample(np.stack(restored, axis=0), 44100, sample_rate)
        length = channels.shape[-1]
        output = output[..., :length]
        if output.shape[-1] < length:  # the model can return a few frames fewer than it was given
            output = np.pad(output, ((0, 0), (0, length - output.shape[-1])))
        result = AudioData()
        result.samples = self._restore_shape(np.clip(output, -1.0, 1.0), mono)
        result.metadata = audio.metadata.copy()
        result.metadata.update({"declipped": True, "ai_model": "VoiceFixer"})
        result.original_samples = np.asarray(audio.samples).copy()
        return result, "Declipping completed with pretrained VoiceFixer; result is an estimate"

    # Stem labels in the order the Audamix choice parameter uses (spec §3.4).
    ISOLATION_STEMS = ("Vocals", "Drums", "Bass", "Other")

    def _load_htdemucs(self) -> Any:
        from audamix.ai import model_cache

        def load() -> Any:
            try:
                from demucs.pretrained import get_model
            except ImportError as exc:
                raise RuntimeError(
                    "Source isolation needs the optional demucs package: pip install demucs"
                ) from exc
            model = get_model("htdemucs")  # downloads the weights on first use
            model.eval()
            return model

        return model_cache.get("htdemucs", load)

    def isolate_samples(self, samples: np.ndarray, sample_rate: int, source: int) -> np.ndarray:
        """Return one separated stem (``source`` indexes :attr:`ISOLATION_STEMS`), same shape as input.

        The stem is looked up by name in the model's own list, never by position.
        """
        if not 0 <= source < len(self.ISOLATION_STEMS):
            raise ValueError("Isolation source must be 0 (Vocals), 1 (Drums), 2 (Bass) or 3 (Other)")
        from demucs.apply import apply_model

        model = self._load_htdemucs()
        wanted = self.ISOLATION_STEMS[source].lower()
        if wanted not in model.sources:
            raise RuntimeError(f"The separation model has no '{wanted}' stem")
        channels, mono = self._channels_first(samples)  # (channels, frames)
        stereo = np.repeat(channels, 2, axis=0) if channels.shape[0] == 1 else channels
        model_input = self._resample(stereo, sample_rate, model.samplerate)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # separation is much faster on GPU
        model.to(device)
        mix = torch.from_numpy(np.ascontiguousarray(model_input, dtype=np.float32))[None].to(device)
        with torch.inference_mode():
            stems = apply_model(model, mix, device=device, progress=False)[0]  # (sources, 2, frames)
        stem = stems[model.sources.index(wanted)].cpu().numpy().astype(np.float32)
        stem = self._resample(stem, model.samplerate, sample_rate)
        length = channels.shape[-1]
        stem = stem[..., :length] if stem.shape[-1] >= length else np.pad(stem, ((0, 0), (0, length - stem.shape[-1])))
        if mono:
            stem = stem.mean(axis=0, keepdims=True)
        return self._restore_shape(stem, mono)

    # AudioSR works on about 5 s pieces and outputs 48 kHz audio.
    AUDIOSR_CHUNK_SECONDS = 5.12
    AUDIOSR_OVERLAP_SECONDS = 0.5
    AUDIOSR_RATE = 48000

    def _load_audiosr(self) -> Any:
        from audamix.ai import model_cache

        def load() -> Any:
            try:
                from audiosr import build_model
            except ImportError as exc:
                raise RuntimeError(
                    "AI Bandwidth needs the optional audiosr package (see OMISSIONS.md)"
                ) from exc
            return build_model(model_name="basic", device="auto")  # downloads the weights on first use

        return model_cache.get("audiosr", load)

    def extend_bandwidth_samples(self, samples: np.ndarray, sample_rate: int, steps: int = 50) -> np.ndarray:
        """AudioSR bandwidth extension, one channel at a time, same shape as ``samples``.

        Long inputs are split into overlapping pieces and cross-faded, because the model is trained on
        short clips.
        """
        import os
        import tempfile

        import soundfile as sf
        from audiosr import super_resolution

        from audamix.ai.chunking import chunked

        model = self._load_audiosr()
        channels, mono = self._channels_first(samples)
        chunk = round(self.AUDIOSR_CHUNK_SECONDS * sample_rate)
        overlap = round(self.AUDIOSR_OVERLAP_SECONDS * sample_rate)

        def process(part: np.ndarray) -> np.ndarray:
            with tempfile.TemporaryDirectory() as folder:
                path = os.path.join(folder, "part.wav")
                sf.write(path, part.astype(np.float32), sample_rate)
                out = super_resolution(model, path, seed=42, ddim_steps=int(steps), guidance_scale=3.5)
            wide = out.detach().cpu().numpy() if torch.is_tensor(out) else np.asarray(out)
            wide = np.asarray(wide, dtype=np.float32).reshape(1, -1)
            back = self._resample(wide, self.AUDIOSR_RATE, sample_rate)[0]
            if back.shape[0] >= part.shape[0]:
                return back[: part.shape[0]].astype(np.float64)
            return np.pad(back, (0, part.shape[0] - back.shape[0])).astype(np.float64)

        result = np.stack(
            [chunked(channel.astype(np.float64), chunk, overlap, process) for channel in channels], axis=0
        )
        return self._restore_shape(result.astype(np.float32), mono)

    def unload_models(self) -> None:
        self._df_model = None
        self._df_state = None
        self._df_enhance = None
        self._voicefixer = None
        from . import model_cache

        model_cache.clear()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def shared() -> AudioAI:
    """The one AudioAI instance used by the whole session (see model_cache)."""
    from . import model_cache

    return model_cache.get("audio_ai", AudioAI)


def denoise(audio: AudioData, strength: float = 100.0) -> Tuple[AudioData, str]:
    return shared().denoise(audio, strength)


def declip(audio: AudioData, confidence: float = 0.7) -> Tuple[AudioData, str]:
    return AudioAI().declip(audio, confidence)
