"""Microphone recording with Qt Multimedia. The samples stay in memory until the project takes them."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QIODevice, QObject, Slot
from PySide6.QtMultimedia import QAudioDevice, QAudioFormat, QAudioSource, QMediaDevices

from .dialogs import device_key
from .wave_data import GrowingWave

_Format = QAudioFormat.SampleFormat
# numpy type, the value of silence and the value of full scale
SAMPLE_FORMATS: dict[QAudioFormat.SampleFormat, tuple[str, float, float]] = {
    _Format.Float: ("<f4", 0.0, 1.0),
    _Format.Int32: ("<i4", 0.0, 2.0 ** 31),
    _Format.Int16: ("<i2", 0.0, 2.0 ** 15),
    _Format.UInt8: ("u1", 128.0, 128.0),
}


def to_samples(data: bytes, sample_format: QAudioFormat.SampleFormat, channels: int) -> NDArray[np.float32]:
    """Raw device data as 32-bit floats in the shape ``(frames, channels)``."""
    kind, zero, scale = SAMPLE_FORMATS[sample_format]
    values = np.frombuffer(data, dtype=kind).astype(np.float64)
    samples: NDArray[np.float32] = ((values - zero) / scale).astype(np.float32)
    return samples.reshape(-1, channels)


def find_microphone(device_id: str) -> QAudioDevice:
    """The chosen microphone, or the system default when it is not chosen or not connected."""
    for device in QMediaDevices.audioInputs():
        if device_id and device_key(device) == device_id:
            return device
    return QMediaDevices.defaultAudioInput()


def recording_format(device: QAudioDevice) -> QAudioFormat:
    """What the microphone itself prefers, as floats if it can and with at most two channels."""
    result = device.preferredFormat()
    result.setChannelCount(max(1, min(2, result.channelCount())))
    for sample_format in SAMPLE_FORMATS:
        result.setSampleFormat(sample_format)
        if device.isFormatSupported(result):
            return result
    return device.preferredFormat()


class Recorder(QObject):
    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._source: QAudioSource | None = None
        self._input: QIODevice | None = None
        self._format = QAudioFormat()
        self.wave = GrowingWave(1)  # everything recorded so far
        self._rest = b""  # the beginning of a frame whose end has not come yet
        self._heard = 0  # frames that the level meter has already shown

    def start(self, device_id: str = "") -> tuple[bool, str]:
        device = find_microphone(device_id)
        if device.isNull():
            return False, "No microphone found. Connect one and try again."
        audio_format = recording_format(device)
        if audio_format.sampleFormat() not in SAMPLE_FORMATS or audio_format.channelCount() > 2:
            return False, f"{device.description()} uses a sound format that Audamix cannot record."
        source = QAudioSource(device, audio_format, self)
        # Half a second, so a short pause of the window does not lose any sound.
        source.setBufferSize(audio_format.bytesForDuration(500_000))
        self.wave = GrowingWave(audio_format.channelCount())
        self._rest = b""
        self._heard = 0
        self._format = audio_format
        stream = source.start()
        if stream is None or source.error().name != "NoError":
            source.deleteLater()
            return False, f"Could not record from {device.description()}. Another program may be using it."
        self._source, self._input = source, stream
        stream.readyRead.connect(self._read)
        return True, f"Recording from {device.description()}"

    @Slot()
    def _read(self) -> None:
        if self._input is None:
            return
        data = self._rest + self._input.readAll().data()
        whole = len(data) - len(data) % self._format.bytesPerFrame()
        self._rest = data[whole:]
        self.wave.append(to_samples(data[:whole], self._format.sampleFormat(), self._format.channelCount()))

    def has_stopped(self) -> bool:
        """The microphone ended on its own, for example because it was unplugged.

        Asked by the window's timer: PySide cannot deliver QAudioSource.stateChanged to Python.
        """
        return self._source is not None and self._source.state().name == "StoppedState"

    def is_recording(self) -> bool:
        return self._source is not None

    @property
    def rate(self) -> int:
        return self._format.sampleRate()

    def level(self) -> tuple[float, ...]:
        """Peak of each channel since the last call."""
        new = self.wave.samples[self._heard:]
        self._heard = self.wave.frames
        return tuple(np.abs(new).max(axis=0).tolist()) if new.shape[0] else ()

    def stop(self) -> NDArray[np.floating[Any]]:
        """End the recording; returns everything recorded, 1D for mono."""
        source, self._source = self._source, None
        if source is not None:
            self._read()  # what is still waiting in the buffer
            self._input = None
            source.stop()
            source.deleteLater()
        samples = self.wave.samples
        self.wave = GrowingWave(1)
        return samples[:, 0] if samples.shape[1] == 1 else samples
