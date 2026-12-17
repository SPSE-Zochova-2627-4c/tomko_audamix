"""Focused checks for real audio state changes and export."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from audamix.data.audio_data import AudioData, SUPPORTED_AUDIO_EXTENSIONS
from audamix.dsp.signal_processor import SignalProcessor
from audamix.main import command_process


def make_audio(samples, sample_rate=8000):
    audio = AudioData()
    audio.samples = np.asarray(samples, dtype=np.float64)
    audio.metadata = {"sample_rate": sample_rate, "channels": 1 if audio.samples.ndim == 1 else audio.samples.shape[1]}
    return audio


class AudioWorkflowTests(unittest.TestCase):
    def test_supported_formats_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            samples = np.sin(np.arange(8000) * 2 * np.pi * 440 / 8000).astype(np.float32)
            for extension in (".wav", ".wave", ".flac", ".ogg", ".oga", ".opus",
                              ".aiff", ".aif", ".au", ".snd", ".caf", ".mp3"):
                path = Path(directory) / f"roundtrip{extension}"
                audio = make_audio(samples, 8000)
                audio.save(str(path))
                loaded = AudioData.load(str(path))
                self.assertEqual(loaded.metadata["sample_rate"], 8000)
                self.assertEqual(loaded.metadata["channels"], 1)
                self.assertEqual(loaded.samples.shape, samples.shape)
            self.assertIn(".mp3", SUPPORTED_AUDIO_EXTENSIONS)

    def test_volume_changes_samples_without_changing_source(self):
        source = make_audio(np.full(128, 0.25))
        self.assertAlmostEqual(SignalProcessor(source).adjust_volume(0.5).get_peak(), 0.125)
        self.assertAlmostEqual(source.get_peak(), 0.25)

    def test_filters_use_hz_and_keep_stereo_channels_separate(self):
        rate = 8000
        t = np.arange(rate) / rate
        samples = np.column_stack((0.5 * np.sin(2 * np.pi * 200 * t),
                                   0.5 * np.sin(2 * np.pi * 2400 * t)))
        audio = make_audio(samples)
        low = SignalProcessor(audio).apply_filter("lowpass", 500)
        high = SignalProcessor(audio).apply_filter("highpass", 1000)
        self.assertEqual(low.samples.shape, samples.shape)
        self.assertGreater(np.std(low.samples[:, 0]), 10 * np.std(low.samples[:, 1]))
        self.assertGreater(np.std(high.samples[:, 1]), 10 * np.std(high.samples[:, 0]))
        np.testing.assert_array_equal(audio.samples, samples)
        with self.assertRaises(ValueError):
            SignalProcessor(audio).apply_filter("lowpass", 5000)

    def test_classical_denoise_keeps_duration(self):
        rng = np.random.default_rng(1)
        audio = make_audio(rng.normal(0, 0.1, size=(2048, 2)))
        noise = make_audio(rng.normal(0, 0.03, size=(2048, 2)))
        result = SignalProcessor(audio).classical_denoise(noise.samples)
        self.assertEqual(result.samples.shape, audio.samples.shape)
        self.assertTrue(np.all(np.isfinite(result.samples)))

    def test_cli_pipeline_exports_changed_audio_and_preserves_input(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.wav"
            target = Path(directory) / "result.wav"
            sf.write(source, np.full(1024, 0.25), 8000)
            command_process(str(source), str(target), volume=0.5)
            original, _ = sf.read(source)
            changed, _ = sf.read(target)
            self.assertAlmostEqual(float(np.max(changed)), 0.125, places=4)
            self.assertAlmostEqual(float(np.max(original)), 0.25, places=4)
            with self.assertRaises(ValueError):
                command_process(str(source), str(source), volume=0.5)


if __name__ == "__main__":
    unittest.main()
