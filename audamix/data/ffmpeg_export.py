"""Custom export through the optional FFmpeg program: formats libsndfile cannot write (M4A, WMA, AC-3 …).

The audio is written to a temporary float WAV, then ``ffmpeg`` converts it. Nothing is imported
or installed: when ``ffmpeg`` is not on the PATH the export is refused with a message.
"""

from __future__ import annotations

import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path

from .audio_data import AudioData

# key: (label, container, codec, extension, lossy: a bit rate makes sense)
PRESETS: dict[str, tuple[str, str, str, str, bool]] = {
    "m4a-aac": ("M4A – AAC", "ipod", "aac", ".m4a", True),
    "m4a-alac": ("M4A – ALAC (lossless)", "ipod", "alac", ".m4a", False),
    "aac": ("AAC (ADTS)", "adts", "aac", ".aac", True),
    "ac3": ("AC-3", "ac3", "ac3", ".ac3", True),
    "wma": ("WMA", "asf", "wmav2", ".wma", True),
    "mp2": ("MP2", "mp2", "mp2", ".mp2", True),
    "mp3-lame": ("MP3 (LAME)", "mp3", "libmp3lame", ".mp3", True),
    "webm-opus": ("WebM – Opus", "webm", "libopus", ".webm", True),
    "mka-flac": ("Matroska – FLAC", "matroska", "flac", ".mka", False),
}
CUSTOM_EXTENSIONS = tuple(sorted({item[3] for item in PRESETS.values()}))
BIT_RATES = (64, 96, 128, 160, 192, 256, 320)
_TAG_NAMES = {"tracknumber": "track"}  # libsndfile's key -> FFmpeg's


def ffmpeg_path() -> str | None:
    return shutil.which("ffmpeg")


def build_args(preset: str, bit_rate: int | None = None, extra: str = "") -> tuple[str, ...]:
    """FFmpeg output options for a preset, an optional bit rate in kbit/s and the user's own options."""
    _, container, codec, _, _ = PRESETS[preset]
    args = ["-vn", "-f", container, "-c:a", codec]
    if bit_rate:
        args += ["-b:a", f"{bit_rate}k"]
    return (*args, *shlex.split(extra))


def export(audio: AudioData, path: str, args: tuple[str, ...], tags: dict[str, str]) -> None:
    """Write ``audio`` to ``path`` with FFmpeg; raises ``RuntimeError`` with FFmpeg's own message."""
    program = ffmpeg_path()
    if program is None:
        raise RuntimeError("FFmpeg was not found. Install it to use Custom export.")
    destination = Path(path)
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "input.wav"
        audio.save(str(source), subtype="FLOAT", tags={})
        result = Path(folder) / ("output" + destination.suffix)
        command = [program, "-hide_banner", "-loglevel", "error", "-y", "-i", str(source)]
        for key, value in tags.items():
            if value:
                command += ["-metadata", f"{_TAG_NAMES.get(key, key)}={value}"]
        completed = subprocess.run([*command, *args, str(result)], capture_output=True, text=True,
                                   timeout=900, check=False)
        if completed.returncode != 0 or not result.exists():
            lines = completed.stderr.strip().splitlines()
            raise RuntimeError(lines[-1] if lines else "FFmpeg failed")
        shutil.move(str(result), destination)
