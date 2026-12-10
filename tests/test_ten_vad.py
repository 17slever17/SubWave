import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from services.vad.ten import TenVadEndpointDetector


class _FakeTenConfig:
    def __init__(self):
        self.model = ""
        self.threshold = 0.0
        self.min_silence_duration = 0.0
        self.min_speech_duration = 0.0
        self.max_speech_duration = 0.0
        self.window_size = 256


class _FakeVadConfig:
    def __init__(self):
        self.ten_vad = _FakeTenConfig()
        self.sample_rate = 0

    def validate(self):
        return None


class _FakeVad:
    def __init__(self, config, buffer_size_in_seconds):
        self.config = config
        self.buffer_size_in_seconds = buffer_size_in_seconds
        self.is_speech_detected = False
        self.current_segment = types.SimpleNamespace(
            start=0,
            samples=np.empty(0, dtype=np.float32)
        )
        self._completed_segments = []
        self._sample_index = 0

    def accept_waveform(self, frame):
        if np.max(np.abs(frame)) > 0.1:
            if not self.is_speech_detected:
                self.current_segment.start = self._sample_index
                self.current_segment.samples = frame.copy()
            else:
                self.current_segment.samples = np.concatenate(
                    (self.current_segment.samples, frame)
                )
            self.is_speech_detected = True
        elif self.is_speech_detected:
            self._completed_segments.append(
                types.SimpleNamespace(
                    start=self.current_segment.start,
                    samples=self.current_segment.samples.copy(),
                )
            )
            self.is_speech_detected = False
            self.current_segment.start = self._sample_index
            self.current_segment.samples = np.empty(0, dtype=np.float32)
        self._sample_index += len(frame)

    def empty(self):
        return not self._completed_segments

    @property
    def front(self):
        return self._completed_segments[0]

    def pop(self):
        self._completed_segments.pop(0)

    def reset(self):
        self.is_speech_detected = False
        self.current_segment.start = 0
        self.current_segment.samples = np.empty(0, dtype=np.float32)
        self._completed_segments.clear()
        self._sample_index = 0


class TenVadEndpointDetectorTests(unittest.TestCase):
    def test_buffers_frames_and_marks_completed_speech(self):
        fake_module = types.SimpleNamespace(
            VadModelConfig=_FakeVadConfig,
            VoiceActivityDetector=_FakeVad,
        )
        with patch.dict(sys.modules, {"sherpa_onnx": fake_module}):
            detector = TenVadEndpointDetector(
                model_path=Path("ten-vad.int8.onnx"),
                sample_rate=16000,
                threshold=0.2,
                min_silence_ms=230,
                min_speech_ms=100,
                max_speech_s=8.0,
            )

            detector.accept(np.ones(128, dtype=np.float32))
            self.assertFalse(detector.speech_seen)
            detector.accept(np.ones(128, dtype=np.float32))
            self.assertTrue(detector.speech_seen)
            self.assertFalse(detector.endpoint_pending)

            detector.accept(np.zeros(256, dtype=np.float32))
            self.assertTrue(detector.endpoint_pending)

            detector.reset()
            self.assertFalse(detector.speech_seen)
            self.assertFalse(detector.endpoint_pending)
            self.assertIsNone(detector.first_speech_start_sample_index)
            self.assertIsNone(detector.endpoint_sample_index)

    def test_exposes_semantic_segment_bounds_and_speech_elapsed_samples(self):
        fake_module = types.SimpleNamespace(
            VadModelConfig=_FakeVadConfig,
            VoiceActivityDetector=_FakeVad,
        )
        with patch.dict(sys.modules, {"sherpa_onnx": fake_module}):
            detector = TenVadEndpointDetector(
                model_path=Path("ten-vad.int8.onnx"),
                sample_rate=16000,
                threshold=0.2,
                min_silence_ms=100,
                min_speech_ms=50,
                max_speech_s=8.0,
            )

            detector.accept(np.full(256, 0.05, dtype=np.float32))
            self.assertFalse(detector.speech_seen)
            self.assertIsNone(detector.first_speech_start_sample_index)

            detector.accept(np.full(512, 0.2, dtype=np.float32))
            self.assertEqual(detector.first_speech_start_sample_index, 256)
            self.assertEqual(detector.speech_elapsed_samples, 512)
            self.assertIsNone(detector.endpoint_sample_index)

            detector.accept(np.zeros(256, dtype=np.float32))
            self.assertTrue(detector.endpoint_pending)
            self.assertEqual(detector.endpoint_sample_index, 768)
            self.assertEqual(detector.speech_elapsed_samples, 768)


if __name__ == "__main__":
    unittest.main()
