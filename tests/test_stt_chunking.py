import asyncio
from pathlib import Path
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from configs.settings import Config, STTConfig
from services.stt.service import (
    STTService,
    TranscriptionResult,
    clean_text,
    is_meaningful_text,
)
from services.stt.audio import (
    AudioSourceSpec,
    PCMChunk,
    PCMChunkBuffer,
)


class TestSTTChunking(unittest.TestCase):
    def test_stale_pcm_is_dropped_before_it_reaches_vad(self):
        service = STTService.__new__(STTService)
        service.process_batch_ms = 200
        service.chunk_size_ms = 40
        service.max_pcm_backlog_s = 1.5
        service._pcm_discontinuity_detected = False
        service.pcm_buffer = PCMChunkBuffer(max_chunks=8)
        before_stale = PCMChunk(
            samples=np.full(640, 0.1, dtype=np.float32),
            sample_rate=16000,
            channels=1,
            timestamp=time.time(),
            source_name="test",
        )
        old = PCMChunk(
            samples=np.full(640, 0.1, dtype=np.float32),
            sample_rate=16000,
            channels=1,
            timestamp=time.time() - 5.0,
            source_name="test",
        )
        current = PCMChunk(
            samples=np.full(640, 0.2, dtype=np.float32),
            sample_rate=16000,
            channels=1,
            timestamp=time.time(),
            source_name="test",
        )
        service.pcm_buffer.push(before_stale)
        service.pcm_buffer.push(old)
        service.pcm_buffer.push(current)

        batch = service._drain_pcm_batch()

        np.testing.assert_allclose(batch, current.samples)
        self.assertTrue(service._pcm_discontinuity_detected)

    def test_explicit_pcm_discontinuity_drops_pre_gap_audio_from_batch(self):
        service = STTService.__new__(STTService)
        service.process_batch_ms = 120
        service.chunk_size_ms = 40
        service.max_pcm_backlog_s = 0.0
        service._pcm_discontinuity_detected = False
        service.pcm_buffer = PCMChunkBuffer(max_chunks=8)
        before_gap = PCMChunk(
            samples=np.full(640, 0.1, dtype=np.float32),
            sample_rate=16000,
            channels=1,
            timestamp=time.time(),
            source_name="test",
        )
        first_after_gap = PCMChunk(
            samples=np.full(640, 0.2, dtype=np.float32),
            sample_rate=16000,
            channels=1,
            timestamp=time.time(),
            source_name="test",
        )
        first_after_gap.discontinuity = True
        after_gap = PCMChunk(
            samples=np.full(640, 0.3, dtype=np.float32),
            sample_rate=16000,
            channels=1,
            timestamp=time.time(),
            source_name="test",
        )
        service.pcm_buffer.push(before_gap)
        service.pcm_buffer.push(first_after_gap)
        service.pcm_buffer.push(after_gap)

        batch = service._drain_pcm_batch()

        np.testing.assert_array_equal(
            batch,
            np.concatenate((first_after_gap.samples, after_gap.samples)),
        )
        self.assertTrue(service._pcm_discontinuity_detected)

    def test_vad_uses_enough_dfn_context_without_changing_silence_duration(self):
        service = STTService.__new__(STTService)
        service.sampling_rate = 16000
        service._dfn_vad_context_s = 3.0

        self.assertEqual(service._vad_context_sample_count(300), 48000)
        self.assertEqual(service._vad_context_sample_count(170), 48000)

    def test_vad_does_not_cut_when_sparse_speech_continues_at_tail(self):
        service = STTService.__new__(STTService)
        service.end_vad_enabled = True
        service.end_vad_silence_ms = 300
        service.long_phrase_end_vad_silence_ms = 170
        service.long_phrase_after_s = 6.0
        service.sampling_rate = 16000
        service.end_vad_rms_threshold = 0.01
        service.end_vad_frame_ms = 25
        service.end_vad_max_active_ratio = 0.15
        service.end_vad_recent_ms = 75

        mostly_quiet = np.ones(4800, dtype=np.float32) * 0.001
        mostly_quiet[-800:] = 0.02
        self.assertFalse(service._has_trailing_silence(mostly_quiet, 4.0))

        actual_silence = np.ones(4800, dtype=np.float32) * 0.001
        self.assertTrue(service._has_trailing_silence(actual_silence, 4.0))

    def test_stt_window_uses_speech_preservation_limit_but_vad_does_not(self):
        service = STTService.__new__(STTService)
        service._denoiser_enabled = True
        service._dfn_vad_atten_lim_db = None
        service._dfn_stt_atten_lim_db = 24.0
        service._denoiser = Mock()
        service._denoiser.process_window.side_effect = lambda samples, *_args, **_kwargs: samples
        service.sampling_rate = 16000
        service.input_gain = 1.0
        samples = np.ones(1600, dtype=np.float32) * 0.01

        service._enhance_audio_window(samples, for_stt=False)
        self.assertIsNone(service._denoiser.process_window.call_args.kwargs["atten_lim_db"])

        service._enhance_audio_window(samples, for_stt=True)
        self.assertEqual(service._denoiser.process_window.call_args.kwargs["atten_lim_db"], 24.0)

    def test_debug_recording_writes_exact_stt_window(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            service = STTService.__new__(STTService)
            service.debug_audio_enabled = True
            service.debug_audio_max_files = 2
            service._debug_audio_index = 0
            service._debug_audio_limit_logged = False
            service._debug_audio_dir = Path(temp_dir)
            service.sampling_rate = 16000
            samples = np.concatenate(
                [
                    np.linspace(-0.25, 0.25, 800, dtype=np.float32),
                    np.full(800, 1e-6, dtype=np.float32),
                ]
            )

            expected = TranscriptionResult("texto correcto")
            service._transcribe_sherpa_onnx = lambda _audio: expected
            raw_samples = samples * 0.5
            vad_samples = samples * 0.75
            result = service._transcribe_window_text(samples, raw_samples, vad_samples)

            files = [
                path
                for path in Path(temp_dir).glob("*.wav")
                if not path.stem.endswith(("_raw", "_vad"))
            ]
            self.assertEqual(len(files), 1)
            self.assertEqual(result, expected)
            self.assertIn("texto correcto", files[0].with_suffix(".txt").read_text(encoding="utf-8"))
            saved, sample_rate = sf.read(files[0], dtype="float32", always_2d=False)
            self.assertEqual(sample_rate, 16000)
            self.assertEqual(saved.ndim, 1)
            self.assertEqual(saved.size, samples.size)
            np.testing.assert_array_equal(saved, samples)
            self.assertTrue(np.all(saved[-800:] != 0.0))
            metadata = files[0].with_suffix(".txt").read_text(encoding="utf-8")
            self.assertIn(f"sha256: {service._audio_sha256(samples)}", metadata)
            self.assertIn("samples: 1600", metadata)
            self.assertIn("sample_rate: 16000", metadata)
            self.assertIn("buffer_unchanged_after_decode: True", metadata)
            raw_file = files[0].with_name(f"{files[0].stem}_raw.wav")
            saved_raw, raw_rate = sf.read(raw_file, dtype="float32", always_2d=False)
            self.assertEqual(raw_rate, 16000)
            np.testing.assert_array_equal(saved_raw, raw_samples)
            self.assertIn(f"raw_file: {raw_file.name}", metadata)
            vad_file = files[0].with_name(f"{files[0].stem}_vad.wav")
            saved_vad, vad_rate = sf.read(vad_file, dtype="float32", always_2d=False)
            self.assertEqual(vad_rate, 16000)
            np.testing.assert_array_equal(saved_vad, vad_samples)
            self.assertIn(f"vad_file: {vad_file.name}", metadata)

    def test_debug_recording_keeps_windows_rejected_before_asr(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            service = STTService.__new__(STTService)
            service.debug_audio_enabled = True
            service.debug_audio_max_files = 2
            service._debug_audio_index = 0
            service._debug_audio_dir = Path(temp_dir)
            service.sampling_rate = 16000
            raw = np.full(1600, 0.4, dtype=np.float32)
            vad = np.full(1600, 0.2, dtype=np.float32)
            stt = np.full(1600, 0.1, dtype=np.float32)
            detector = SimpleNamespace(
                speech_seen=False,
                last_raw_probability=0.1,
                last_smoothed_probability=0.05,
            )

            service._save_debug_rejected_window(raw, vad, stt, detector)

            metadata_file = next(Path(temp_dir).glob("*_rejected_no_speech.txt"))
            metadata = metadata_file.read_text(encoding="utf-8")
            self.assertIn("status: rejected_before_asr", metadata)
            self.assertIn("speech_seen: False", metadata)
            self.assertEqual(len(list(Path(temp_dir).glob("*.wav"))), 3)

    @patch("services.stt.service.STTService._init_sherpa_onnx_model")
    @patch("services.stt.service.build_audio_source")
    def test_trailing_silence_detection(self, mock_build_source, mock_init_model):
        mock_build_source.return_value = AudioSourceSpec(
            capture_mode="input_device",
            device_id=1,
            device_name="Mock Input",
            native_samplerate=16000,
            channels=1,
        )
        mock_init_model.return_value = None

        config = Config()
        config.stt = STTConfig(
            process_interval_s=4,
            end_vad_enabled=True,
            end_vad_silence_ms=450,
            end_vad_rms_threshold=0.01,
        )

        service = STTService(config)
        voiced = np.ones(16000, dtype=np.float32) * 0.1
        voiced_with_silence = np.concatenate([voiced, np.zeros(8000, dtype=np.float32)])

        self.assertFalse(service._has_trailing_silence(voiced, 4.0))
        self.assertTrue(service._has_trailing_silence(voiced_with_silence, 4.0))
        self.assertFalse(service._window_has_speech(np.zeros(16000, dtype=np.float32)))
        speechy = np.concatenate(
            [
                np.zeros(4000, dtype=np.float32),
                np.ones(8000, dtype=np.float32) * 0.08,
                np.zeros(4000, dtype=np.float32),
            ]
        )
        self.assertTrue(service._window_has_speech(speechy))

    def test_text_filters(self):
        self.assertEqual(clean_text(" hello   ,  world ! "), "hello, world!")
        self.assertFalse(is_meaningful_text("."))
        self.assertTrue(is_meaningful_text("me"))
        self.assertTrue(is_meaningful_text("yes"))
        self.assertTrue(is_meaningful_text("Haleo"))
        self.assertTrue(is_meaningful_text("hello world"))

    @patch("services.stt.service.STTService._init_sherpa_onnx_model")
    @patch("services.stt.service.build_audio_source")
    def test_audio_window_keeps_full_max_phrase(self, mock_build_source, mock_init_model):
        mock_build_source.return_value = AudioSourceSpec(
            capture_mode="input_device",
            device_id=1,
            device_name="Mock Input",
            native_samplerate=16000,
            channels=1,
        )
        mock_init_model.return_value = None
        config = Config()
        config.audio.dfn2.enabled = False
        config.stt = STTConfig(
            process_interval_s=3.5,
            window_slack_s=1,
            window_overlap_s=0,
            max_phrase_s=8,
        )

        service = STTService(config)

        self.assertEqual(service._max_audio_window_samples(), 9 * 16000)
        self.assertGreater(service._max_audio_window_samples(), 4 * 16000)
        self.assertEqual(service.process_interval_s, 3.5)
        self.assertEqual(service._audio_duration_s(np.zeros(8 * 16000, dtype=np.float32)), 8.0)

    @patch("services.stt.service.STTService._init_sherpa_onnx_model")
    @patch("services.stt.service.build_audio_source")
    def test_sherpa_model_is_initialized(self, mock_build_source, mock_init_model):
        mock_build_source.return_value = AudioSourceSpec(
            capture_mode="input_device",
            device_id=1,
            device_name="Mock Input",
            native_samplerate=16000,
            channels=1,
        )
        config = Config()
        config.audio.dfn2.enabled = False
        STTService(config)

        mock_init_model.assert_called_once_with()


class TestAudioSourceSupervision(unittest.IsolatedAsyncioTestCase):
    async def test_completed_audio_source_failure_is_propagated(self):
        async def fail_source():
            raise OSError("device disconnected")

        producer_task = asyncio.create_task(fail_source())
        await asyncio.sleep(0)

        with self.assertRaisesRegex(RuntimeError, "Audio source task failed") as raised:
            STTService._raise_if_audio_source_stopped(producer_task)

        self.assertIsInstance(raised.exception.__cause__, OSError)


class TestFireRedEndpointConfirmation(unittest.IsolatedAsyncioTestCase):
    def test_minimum_interval_is_measured_from_first_speech_start(self):
        service = STTService.__new__(STTService)
        service.end_vad_backend = "firered"
        service.process_interval_s = 2.0
        service.sampling_rate = 16000
        detector = Mock(speech_elapsed_samples=16000)

        self.assertFalse(
            service._minimum_endpoint_interval_reached(8.0, detector)
        )

        detector.speech_elapsed_samples = 32000
        self.assertTrue(
            service._minimum_endpoint_interval_reached(8.0, detector)
        )

    def test_forced_split_prefers_center_of_longest_quiet_run(self):
        service = STTService.__new__(STTService)
        service.sampling_rate = 1000
        service.end_vad_frame_ms = 25
        service.end_vad_rms_threshold = 0.01
        audio = np.concatenate(
            (
                np.ones(250, dtype=np.float32) * 0.1,
                np.zeros(200, dtype=np.float32),
                np.ones(150, dtype=np.float32) * 0.1,
                np.zeros(100, dtype=np.float32),
                np.ones(300, dtype=np.float32) * 0.1,
            )
        )

        split_at = service._quiet_forced_split_sample(audio)

        self.assertEqual(split_at, 362)

    def test_forced_split_falls_back_to_quietest_frame(self):
        service = STTService.__new__(STTService)
        service.sampling_rate = 1000
        service.end_vad_frame_ms = 25
        service.end_vad_rms_threshold = 0.01
        audio = np.ones(250, dtype=np.float32) * 0.1
        audio[100:125] = 0.02

        split_at = service._quiet_forced_split_sample(audio)

        self.assertEqual(split_at, 112)

    def test_exact_endpoint_split_preserves_right_hand_audio(self):
        window = np.arange(1200, dtype=np.float32)
        detector = Mock(endpoint_sample_index=880)

        decode, remainder = STTService._split_at_firered_endpoint(
            window,
            detector,
            use_exact_endpoint=True,
        )

        np.testing.assert_array_equal(decode, window[:880])
        np.testing.assert_array_equal(remainder, window[880:])
        np.testing.assert_array_equal(
            np.concatenate((decode, remainder)),
            window,
        )

    def test_endpoint_split_is_disabled_for_rms_rechecks(self):
        window = np.arange(1200, dtype=np.float32)
        detector = Mock(endpoint_sample_index=880)

        decode, remainder = STTService._split_at_firered_endpoint(
            window,
            detector,
            use_exact_endpoint=False,
        )

        self.assertIs(decode, window)
        self.assertEqual(remainder.size, 0)

    async def test_dfn_rms_rejects_endpoint_while_voice_is_still_present(self):
        service = STTService.__new__(STTService)
        service.firered_vad_rms_confirmation = True
        service._denoiser_enabled = True
        service.sampling_rate = 16000
        service.end_vad_enabled = True
        service.end_vad_silence_ms = 230
        service.long_phrase_end_vad_silence_ms = 150
        service.long_phrase_after_s = 6.0
        service.end_vad_rms_threshold = 0.01
        service.end_vad_frame_ms = 25
        service.end_vad_max_active_ratio = 0.15
        service.end_vad_recent_ms = 75
        service._dfn_vad_context_s = 3.0
        service._firered_vad_detector = Mock(
            last_raw_probability=0.1,
            last_smoothed_probability=0.2,
        )
        service._enhance_audio_window = lambda samples: samples

        voiced = np.ones(3 * 16000, dtype=np.float32) * 0.03
        quiet = np.ones(3 * 16000, dtype=np.float32) * 0.001

        self.assertFalse(await service._confirm_firered_endpoint(voiced, 4.0))
        self.assertTrue(await service._confirm_firered_endpoint(quiet, 4.0))


class TestSTTSpeechSegments(unittest.IsolatedAsyncioTestCase):
    sampling_rate = 16000
    chunk_samples = 1600

    class StopAfterAudioLimit(Exception):
        pass

    class MarkerDetector:
        def __init__(self, min_silence_ms=100):
            self.min_silence_samples = int(min_silence_ms * 16)
            self.first_speech_start_sample_index = None
            self.endpoint_sample_index = None
            self.latest_processed_sample_index = 0
            self.speech_seen = False
            self.endpoint_pending = False
            self.speech_generation = 0
            self._last_speech_end = None
            self._trailing_samples = 0

        @property
        def speech_elapsed_samples(self):
            if self.first_speech_start_sample_index is None:
                return 0
            return max(
                0,
                self.latest_processed_sample_index
                - self.first_speech_start_sample_index,
            )

        def accept(self, samples):
            samples = np.asarray(samples, dtype=np.float32).reshape(-1)
            active = np.flatnonzero(np.abs(samples) > 0.1)
            if active.size:
                if self.first_speech_start_sample_index is None:
                    self.first_speech_start_sample_index = (
                        self.latest_processed_sample_index + int(active[0])
                    )
                    self.speech_generation += 1
                self.speech_seen = True
                self._last_speech_end = (
                    self.latest_processed_sample_index + int(active[-1]) + 1
                )
                self._trailing_samples = samples.size - int(active[-1]) - 1
                self.endpoint_pending = False
                self.endpoint_sample_index = None
            else:
                self._trailing_samples += samples.size
                if (
                    self.first_speech_start_sample_index is not None
                    and self._trailing_samples >= self.min_silence_samples
                ):
                    self.endpoint_pending = True
                    self.endpoint_sample_index = self._last_speech_end
            self.latest_processed_sample_index += samples.size

        def reset(self):
            self.first_speech_start_sample_index = None
            self.endpoint_sample_index = None
            self.latest_processed_sample_index = 0
            self.speech_seen = False
            self.endpoint_pending = False
            self._last_speech_end = None
            self._trailing_samples = 0

        def reject_endpoint(self):
            self.endpoint_pending = False
            self.endpoint_sample_index = None

        def set_min_silence_ms(self, silence_ms):
            self.min_silence_samples = int(silence_ms * 16)

    class FakeClock:
        def __init__(self):
            self.value = 1_000_000.0

        def time(self):
            self.value += 0.01
            return self.value

    def _service(self, audio, *, end_vad_silence_ms=100):
        service = STTService.__new__(STTService)
        service.sampling_rate = self.sampling_rate
        service.chunk_size_ms = 100
        service.process_batch_ms = 100
        service.process_interval_s = 0.1
        service.window_slack_s = 1.0
        service.window_overlap_s = 0.0
        service.max_phrase_s = 10.0
        service.forced_split_search_s = 3.0
        service.end_vad_enabled = True
        service.end_vad_backend = "energy"
        service.end_vad_silence_ms = end_vad_silence_ms
        service.long_phrase_after_s = 6.0
        service.long_phrase_end_vad_silence_ms = end_vad_silence_ms
        service.end_vad_rms_threshold = 0.01
        service.end_vad_frame_ms = 25
        service.end_vad_max_active_ratio = 0.15
        service.end_vad_recent_ms = 75
        service.speech_activity_rms_threshold = 0.018
        service.speech_activity_min_ratio = 0.12
        service._dfn_vad_context_s = 0.0
        service._vad_check_samples = 800
        service._endpoint_detectors = {}
        service._firered_vad_detector = None
        service._firered_rms_recheck_generation = None
        service._pcm_discontinuity_detected = False
        service.max_pcm_backlog_s = 0.0
        service.pcm_buffer = PCMChunkBuffer(
            max_chunks=max(2, int(np.ceil(audio.size / self.chunk_samples)) + 1)
        )
        for start in range(0, audio.size, self.chunk_samples):
            service.pcm_buffer.push(
                PCMChunk(
                    samples=audio[start : start + self.chunk_samples].copy(),
                    sample_rate=self.sampling_rate,
                    channels=1,
                    timestamp=0.0,
                    source_name="synthetic-markers",
                )
            )
        service.audio_source = SimpleNamespace(
            capture_mode="browser_tab",
            device_id=None,
        )
        service._stop_audio = False
        service._paused = False
        service._closed = False
        service._native_backend = None
        service.debug_audio_enabled = False
        service.max_consecutive_decode_failures = 3
        service._last_utterance_normalized = ""
        service._consecutive_utterance_count = 0
        service.max_consecutive_duplicate_utterances = 100
        service.blocked_phrases = []
        service._enhance_audio_window = lambda samples, for_stt=False: samples.copy()
        service._processed_captures = []
        service._debug_captures = []
        service._save_debug_rejected_window = lambda *args, **kwargs: None
        service._prepare_transcription = lambda result: result
        service._run_audio_source = self._wait_forever
        captures = []

        def fake_recognizer(snapshot, raw_snapshot, vad_snapshot):
            captures.append(raw_snapshot.copy())
            service._processed_captures.append(snapshot.copy())
            service._debug_captures.append(
                vad_snapshot.copy() if vad_snapshot is not None else None
            )
            return "recognized"

        service._transcribe_window_text = fake_recognizer
        return service, captures

    async def _wait_forever(self):
        await asyncio.Event().wait()

    async def _next_utterances(self, service, count):
        generator = service.stream_utterances()
        try:
            return [
                await asyncio.wait_for(anext(generator), timeout=4.0)
                for _ in range(count)
            ]
        finally:
            await generator.aclose()

    def test_service_harness_captures_synthetic_pcm(self):
        service, captures = self._service(np.zeros(self.chunk_samples, dtype=np.float32))
        self.assertEqual(service.pcm_buffer.qsize(), 1)
        self.assertEqual(captures, [])

    async def test_idle_window_clamp_does_not_replay_full_audio_to_vad(self):
        chunk_samples = int(0.08 * self.sampling_rate)
        audio = np.zeros(int(12.8 * self.sampling_rate), dtype=np.float32)
        service, _captures = self._service(audio)
        service.chunk_size_ms = 80
        service.process_batch_ms = 80
        service.process_interval_s = 0.08
        service._vad_check_samples = chunk_samples
        service.end_vad_backend = "firered"
        service._endpoint_detectors = {}
        service.pcm_buffer = PCMChunkBuffer(max_chunks=audio.size // chunk_samples)

        class CountingDetector:
            first_speech_start_sample_index = None
            endpoint_pending = False
            endpoint_sample_index = None
            speech_elapsed_samples = 0
            speech_generation = 0
            speech_seen = False

            def __init__(self):
                self.accepted_lengths = []
                self.accepted_samples = 0

            def accept(self, samples):
                self.accepted_lengths.append(samples.size)
                self.accepted_samples += samples.size
                if self.accepted_samples >= audio.size:
                    raise TestSTTSpeechSegments.StopAfterAudioLimit()

            def reset(self):
                return None

            def set_min_silence_ms(self, _silence_ms):
                return None

        detector = CountingDetector()
        service._firered_vad_detector = detector
        for start in range(0, audio.size, chunk_samples):
            service.pcm_buffer.push(
                PCMChunk(
                    samples=audio[start : start + chunk_samples].copy(),
                    sample_rate=self.sampling_rate,
                    channels=1,
                    timestamp=0.0,
                    source_name="counted-idle",
                )
            )

        generator = service.stream_utterances()
        try:
            with patch("services.stt.service.time.time", self.FakeClock().time):
                with self.assertRaises(self.StopAfterAudioLimit):
                    await asyncio.wait_for(anext(generator), timeout=4.0)
        finally:
            await generator.aclose()

        self.assertEqual(detector.accepted_samples, audio.size)
        self.assertEqual(max(detector.accepted_lengths), chunk_samples)

    async def test_firered_onset_stays_aligned_after_idle_window_clamps(self):
        idle = np.zeros(int(12.0 * self.sampling_rate), dtype=np.float32)
        speech = np.full(int(0.3 * self.sampling_rate), 0.2, dtype=np.float32)
        tail = np.zeros(int(0.24 * self.sampling_rate), dtype=np.float32)
        audio = np.concatenate((idle, speech, tail))
        service, captures = self._service(audio)
        service.chunk_size_ms = 80
        service.process_batch_ms = 80
        service.process_interval_s = 0.08
        service._vad_check_samples = int(0.08 * self.sampling_rate)
        service.end_vad_backend = "firered"
        service._endpoint_detectors = {}
        service._firered_vad_detector = self.MarkerDetector()
        service.firered_vad_rms_confirmation = False
        service._denoiser_enabled = False
        chunk_samples = int(0.08 * self.sampling_rate)
        service.pcm_buffer = PCMChunkBuffer(max_chunks=audio.size // chunk_samples + 1)
        for start in range(0, audio.size, chunk_samples):
            service.pcm_buffer.push(
                PCMChunk(
                    samples=audio[start : start + chunk_samples].copy(),
                    sample_rate=self.sampling_rate,
                    channels=1,
                    timestamp=0.0,
                    source_name="firered-after-long-idle",
                )
            )

        with patch("services.stt.service.time.time", self.FakeClock().time):
            await self._next_utterances(service, 1)

        self.assertEqual(len(captures), 1)
        np.testing.assert_array_equal(
            captures[0],
            audio[int(11.9 * self.sampling_rate) : int(12.4 * self.sampling_rate)],
        )

    async def test_firered_loud_background_does_not_start_phrase_timer(self):
        background = np.full(int(10.2 * self.sampling_rate), 0.05, dtype=np.float32)
        speech = np.full(int(0.3 * self.sampling_rate), 0.2, dtype=np.float32)
        tail = np.zeros(int(0.24 * self.sampling_rate), dtype=np.float32)
        audio = np.concatenate((background, speech, tail))
        service, captures = self._service(audio)
        service.chunk_size_ms = 80
        service.process_batch_ms = 80
        service.process_interval_s = 0.08
        service._vad_check_samples = int(0.08 * self.sampling_rate)
        service.end_vad_backend = "firered"
        service._endpoint_detectors = {}
        enhancement_calls = []

        class ObservedMarkerDetector(self.MarkerDetector):
            def __init__(self):
                super().__init__()
                self.reset_calls = 0
                self.reset_samples = []
                self.reset_calls_at_first_audio = None
                self.reset_calls_at_speech = None
                self.enhancement_calls_at_speech = None

            def reset(self):
                self.reset_calls += 1
                self.reset_samples.append(self.latest_processed_sample_index)
                super().reset()

            def accept(self, samples):
                if self.reset_calls_at_first_audio is None:
                    self.reset_calls_at_first_audio = self.reset_calls
                was_unvoiced = self.first_speech_start_sample_index is None
                super().accept(samples)
                if (
                    was_unvoiced
                    and self.first_speech_start_sample_index is not None
                ):
                    self.reset_calls_at_speech = self.reset_calls
                    self.enhancement_calls_at_speech = len(enhancement_calls)

        detector = ObservedMarkerDetector()
        service._firered_vad_detector = detector
        service.firered_vad_rms_confirmation = False
        service._denoiser_enabled = False
        service._enhance_audio_window = lambda samples, for_stt=False: (
            enhancement_calls.append(samples.copy()) or samples.copy()
        )
        chunk_samples = int(0.08 * self.sampling_rate)
        service.pcm_buffer = PCMChunkBuffer(max_chunks=audio.size // chunk_samples + 1)
        for start in range(0, audio.size, chunk_samples):
            service.pcm_buffer.push(
                PCMChunk(
                    samples=audio[start : start + chunk_samples].copy(),
                    sample_rate=self.sampling_rate,
                    channels=1,
                    timestamp=0.0,
                    source_name="firered-loud-background",
                )
            )

        with patch("services.stt.service.time.time", self.FakeClock().time):
            await self._next_utterances(service, 1)

        self.assertEqual(len(captures), 1)
        np.testing.assert_array_equal(
            captures[0],
            audio[
                int(10.1 * self.sampling_rate) : int(10.6 * self.sampling_rate)
            ],
        )
        self.assertEqual(
            detector.reset_calls_at_speech,
            detector.reset_calls_at_first_audio,
            msg=f"FireRed reset before onset at samples {detector.reset_samples}",
        )
        self.assertEqual(detector.enhancement_calls_at_speech, 0)

    async def test_firered_endpoint_at_time_limit_uses_semantic_end_with_noise(self):
        background_before = np.full(int(0.1 * self.sampling_rate), 0.05, dtype=np.float32)
        speech = np.full(int(9.95 * self.sampling_rate), 0.2, dtype=np.float32)
        background_after = np.full(int(0.3 * self.sampling_rate), 0.05, dtype=np.float32)
        audio = np.concatenate((background_before, speech, background_after))
        service, captures = self._service(audio, end_vad_silence_ms=100)
        service.chunk_size_ms = 80
        service.process_batch_ms = 80
        service.process_interval_s = 0.08
        service._vad_check_samples = int(0.08 * self.sampling_rate)
        service.end_vad_backend = "firered"
        service._endpoint_detectors = {}
        service._firered_vad_detector = self.MarkerDetector()
        service.firered_vad_rms_confirmation = False
        service._denoiser_enabled = False
        chunk_samples = int(0.08 * self.sampling_rate)
        service.pcm_buffer = PCMChunkBuffer(max_chunks=audio.size // chunk_samples + 1)
        for start in range(0, audio.size, chunk_samples):
            service.pcm_buffer.push(
                PCMChunk(
                    samples=audio[start : start + chunk_samples].copy(),
                    sample_rate=self.sampling_rate,
                    channels=1,
                    timestamp=0.0,
                    source_name="firered-limit-endpoint-with-noise",
                )
            )

        with patch("services.stt.service.time.time", self.FakeClock().time):
            await self._next_utterances(service, 1)

        self.assertEqual(len(captures), 1)
        np.testing.assert_array_equal(
            captures[0],
            audio[: int(10.15 * self.sampling_rate)],
        )

    async def test_firered_rms_recheck_uses_confirmed_silence_boundary(self):
        background_before = np.full(int(0.2 * self.sampling_rate), 0.05, dtype=np.float32)
        first_speech = np.full(int(0.4 * self.sampling_rate), 0.2, dtype=np.float32)
        background_between = np.full(int(0.32 * self.sampling_rate), 0.05, dtype=np.float32)
        second_speech = np.full(int(0.25 * self.sampling_rate), 0.3, dtype=np.float32)
        background_after = np.full(int(0.3 * self.sampling_rate), 0.05, dtype=np.float32)
        audio = np.concatenate(
            (
                background_before,
                first_speech,
                background_between,
                second_speech,
                background_after,
            )
        )
        service, captures = self._service(audio, end_vad_silence_ms=100)
        service.chunk_size_ms = 80
        service.process_batch_ms = 80
        service.process_interval_s = 0.08
        service._vad_check_samples = int(0.08 * self.sampling_rate)
        service.end_vad_backend = "firered"
        service._endpoint_detectors = {}
        service._firered_vad_detector = self.MarkerDetector()
        service.firered_vad_rms_confirmation = True
        service._denoiser_enabled = True
        confirmation_results = iter((False, True))

        async def confirm_with_synthetic_dfn(window_audio, phrase_duration_s):
            return next(confirmation_results, True)

        service._confirm_firered_endpoint = confirm_with_synthetic_dfn
        chunk_samples = int(0.08 * self.sampling_rate)
        service.pcm_buffer = PCMChunkBuffer(max_chunks=audio.size // chunk_samples + 1)
        for start in range(0, audio.size, chunk_samples):
            service.pcm_buffer.push(
                PCMChunk(
                    samples=audio[start : start + chunk_samples].copy(),
                    sample_rate=self.sampling_rate,
                    channels=1,
                    timestamp=0.0,
                    source_name="firered-rms-recheck-with-noise",
                )
            )

        with patch("services.stt.service.time.time", self.FakeClock().time):
            await self._next_utterances(service, 2)

        self.assertEqual(len(captures), 2)
        np.testing.assert_array_equal(
            captures[0],
            audio[
                int(0.1 * self.sampling_rate) : int(0.7 * self.sampling_rate)
            ],
        )
        np.testing.assert_array_equal(
            captures[1],
            audio[
                int(0.82 * self.sampling_rate) : int(1.27 * self.sampling_rate)
            ],
        )

    async def test_ten_segment_bounds_exclude_loud_background_from_asr(self):
        background_before = np.full(
            int(0.3 * self.sampling_rate),
            0.05,
            dtype=np.float32,
        )
        speech = np.full(int(0.3 * self.sampling_rate), 0.2, dtype=np.float32)
        background_after = np.full(
            int(0.3 * self.sampling_rate),
            0.05,
            dtype=np.float32,
        )
        audio = np.concatenate((background_before, speech, background_after))
        service, captures = self._service(audio)
        service.end_vad_backend = "ten"
        service._firered_vad_detector = None
        service._endpoint_detectors = {100: self.MarkerDetector()}

        with patch("services.stt.service.time.time", self.FakeClock().time):
            await self._next_utterances(service, 1)

        self.assertEqual(len(captures), 1)
        np.testing.assert_array_equal(
            captures[0],
            audio[int(0.2 * self.sampling_rate) : int(0.7 * self.sampling_rate)],
        )

    async def test_energy_endpoint_uses_enhanced_silence_with_raw_noise(self):
        speech = np.full(int(0.3 * self.sampling_rate), 0.2, dtype=np.float32)
        raw_background = np.full(int(0.3 * self.sampling_rate), 0.05, dtype=np.float32)
        audio = np.concatenate((speech, raw_background))
        service, captures = self._service(audio, end_vad_silence_ms=100)
        service.chunk_size_ms = 80
        service.process_batch_ms = 80
        service.process_interval_s = 0.08
        service._vad_check_samples = int(0.08 * self.sampling_rate)
        service.end_vad_backend = "energy"
        service._endpoint_detectors = {}
        service._firered_vad_detector = None
        enhanced_tails = []

        def suppress_background(samples, for_stt=False):
            enhanced = samples.copy()
            enhanced[np.abs(enhanced) < 0.1] = 0.0
            enhanced_tails.append(enhanced)
            return enhanced

        service._enhance_audio_window = suppress_background
        chunk_samples = int(0.08 * self.sampling_rate)
        service.pcm_buffer = PCMChunkBuffer(max_chunks=audio.size // chunk_samples + 1)
        for start in range(0, audio.size, chunk_samples):
            service.pcm_buffer.push(
                PCMChunk(
                    samples=audio[start : start + chunk_samples].copy(),
                    sample_rate=self.sampling_rate,
                    channels=1,
                    timestamp=0.0,
                    source_name="energy-enhanced-quiet-raw-noise",
                )
            )

        with patch("services.stt.service.time.time", self.FakeClock().time):
            await self._next_utterances(service, 1)

        self.assertEqual(len(captures), 1)
        np.testing.assert_array_equal(
            captures[0],
            audio[: int(0.4 * self.sampling_rate)],
        )
        self.assertTrue(enhanced_tails)
        self.assertTrue(
            np.all(enhanced_tails[-1][-int(0.1 * self.sampling_rate) :] == 0.0)
        )

    async def _assert_delayed_energy_endpoint_uses_quiet_onset(
        self,
        end_vad_silence_ms,
        *,
        process_batch_ms=720,
        process_interval_s=0.1,
        background_s=0.6,
        backend="energy",
    ):
        speech = np.full(int(0.3 * self.sampling_rate), 0.2, dtype=np.float32)
        raw_background = np.full(
            int(background_s * self.sampling_rate),
            0.05,
            dtype=np.float32,
        )
        audio = np.concatenate((speech, raw_background))
        service, captures = self._service(
            audio,
            end_vad_silence_ms=end_vad_silence_ms,
        )
        service.chunk_size_ms = 60
        service.process_batch_ms = process_batch_ms
        service.process_interval_s = process_interval_s
        service._vad_check_samples = 800
        service.end_vad_backend = backend
        service._endpoint_detectors = {}
        if backend == "firered":
            service.firered_vad_rms_confirmation = True
            service._denoiser_enabled = True
            service._firered_vad_detector = Mock(
                first_speech_start_sample_index=0,
                speech_elapsed_samples=16000,
                speech_generation=1,
                speech_seen=True,
                endpoint_pending=False,
                endpoint_sample_index=None,
            )
            service._firered_rms_recheck_generation = 1
        else:
            service._firered_vad_detector = None
        service.debug_audio_enabled = True
        enhanced_inputs = []

        def suppress_background(samples, for_stt=False):
            enhanced_inputs.append((samples.size, for_stt))
            enhanced = samples.copy()
            enhanced[np.abs(enhanced) < 0.1] = 0.0
            return enhanced

        service._enhance_audio_window = suppress_background
        chunk_samples = int(0.06 * self.sampling_rate)
        service.pcm_buffer = PCMChunkBuffer(
            max_chunks=max(64, audio.size // chunk_samples + 1),
        )
        for start in range(0, audio.size, chunk_samples):
            service.pcm_buffer.push(
                PCMChunk(
                    samples=audio[start : start + chunk_samples].copy(),
                    sample_rate=self.sampling_rate,
                    channels=1,
                    timestamp=0.0,
                    source_name="delayed-energy-noisy-background",
                )
            )

        with patch("services.stt.service.time.time", self.FakeClock().time):
            await self._next_utterances(service, 1)

        expected_raw = audio[: int(0.4 * self.sampling_rate)]
        self.assertEqual(len(captures), 1)
        np.testing.assert_array_equal(captures[0], expected_raw)
        self.assertEqual(service._processed_captures[0].size, expected_raw.size)
        self.assertEqual(service._debug_captures[0].size, expected_raw.size)
        np.testing.assert_array_equal(
            service._processed_captures[0],
            np.concatenate(
                (
                    speech,
                    np.zeros(
                        int(0.1 * self.sampling_rate),
                        dtype=np.float32,
                    ),
                )
            ),
        )
        np.testing.assert_array_equal(
            service._debug_captures[0],
            service._processed_captures[0],
        )
        if process_batch_ms >= 1440 or process_interval_s >= 2.0:
            context_samples = service._vad_context_sample_count(
                end_vad_silence_ms,
            )
            full_candidate_calls = [
                size
                for size, for_stt in enhanced_inputs
                if not for_stt and size > context_samples
            ]
            self.assertEqual(len(full_candidate_calls), 1)

    async def test_energy_endpoint_anchors_to_quiet_onset_in_delayed_noisy_batch(self):
        await self._assert_delayed_energy_endpoint_uses_quiet_onset(100)

    async def test_energy_endpoint_anchors_with_short_confirmation_and_raw_noise(self):
        await self._assert_delayed_energy_endpoint_uses_quiet_onset(25)

    async def test_energy_endpoint_uses_full_candidate_when_tail_misses_speech(self):
        await self._assert_delayed_energy_endpoint_uses_quiet_onset(
            100,
            process_batch_ms=1440,
            background_s=1.2,
        )

    async def test_energy_endpoint_uses_full_candidate_after_normal_interval_delay(self):
        await self._assert_delayed_energy_endpoint_uses_quiet_onset(
            100,
            process_batch_ms=120,
            process_interval_s=2.0,
            background_s=2.4,
        )

    async def test_firered_rms_recheck_uses_full_candidate_speech_bounds(self):
        await self._assert_delayed_energy_endpoint_uses_quiet_onset(
            25,
            process_batch_ms=1440,
            background_s=1.2,
            backend="firered",
        )

    async def test_asr_gets_bounded_speech_with_padding_for_two_phrases(self):
        silence = np.zeros(self.chunk_samples * 2, dtype=np.float32)
        first = np.full(self.chunk_samples * 3, 0.2, dtype=np.float32)
        gap = np.zeros(self.chunk_samples * 3, dtype=np.float32)
        second = np.full(self.chunk_samples * 3, 0.15, dtype=np.float32)
        tail = np.zeros(self.chunk_samples * 3, dtype=np.float32)
        audio = np.concatenate((silence, first, gap, second, tail))
        service, captures = self._service(audio)
        service.debug_audio_enabled = True

        with patch("services.stt.service.time.time", self.FakeClock().time):
            await self._next_utterances(service, 2)

        self.assertEqual(len(captures), 2)
        expected_first = audio[1600:9600]
        expected_second = audio[11200:19200]
        np.testing.assert_array_equal(captures[0], expected_first)
        np.testing.assert_array_equal(captures[1], expected_second)
        for index, expected in enumerate((expected_first, expected_second)):
            np.testing.assert_array_equal(service._processed_captures[index], expected)
            np.testing.assert_array_equal(service._debug_captures[index], expected)

    async def test_short_endpoint_confirmation_waits_for_real_100ms_tail(self):
        silence = np.zeros(self.chunk_samples * 2, dtype=np.float32)
        speech = np.full(self.chunk_samples * 3, 0.2, dtype=np.float32)
        tail = np.zeros(self.chunk_samples * 3, dtype=np.float32)
        audio = np.concatenate((silence, speech, tail))
        service, captures = self._service(audio, end_vad_silence_ms=25)
        service.chunk_size_ms = 25
        service.process_batch_ms = 25
        service.process_interval_s = 0.025
        service._vad_check_samples = 400
        service.pcm_buffer = PCMChunkBuffer(max_chunks=audio.size // 400 + 1)
        for start in range(0, audio.size, 400):
            service.pcm_buffer.push(
                PCMChunk(
                    samples=audio[start : start + 400].copy(),
                    sample_rate=self.sampling_rate,
                    channels=1,
                    timestamp=0.0,
                    source_name="short-confirmation-tail",
                )
            )

        with patch("services.stt.service.time.time", self.FakeClock().time):
            await self._next_utterances(service, 1)

        self.assertEqual(len(captures), 1)
        np.testing.assert_array_equal(
            captures[0],
            audio[int(0.1 * self.sampling_rate) : int(0.6 * self.sampling_rate)],
        )

    async def test_idle_longer_than_max_phrase_does_not_chop_short_speech(self):
        idle = np.zeros(int(10.5 * self.sampling_rate), dtype=np.float32)
        speech = np.full(int(0.3 * self.sampling_rate), 0.2, dtype=np.float32)
        tail = np.zeros(int(0.3 * self.sampling_rate), dtype=np.float32)
        audio = np.concatenate((idle, speech, tail))
        service, captures = self._service(audio)
        service.pcm_buffer = PCMChunkBuffer(max_chunks=2)
        service.pcm_buffer.push(
            PCMChunk(
                samples=audio,
                sample_rate=self.sampling_rate,
                channels=1,
                timestamp=0.0,
                source_name="single-delayed-batch",
            )
        )

        with patch("services.stt.service.time.time", self.FakeClock().time):
            await self._next_utterances(service, 1)

        self.assertEqual(len(captures), 1)
        np.testing.assert_array_equal(
            captures[0],
            audio[int(10.4 * self.sampling_rate) : int(10.9 * self.sampling_rate)],
        )

    async def test_ten_second_limit_starts_at_speech_and_keeps_right_hand_audio(self):
        idle = np.zeros(self.sampling_rate, dtype=np.float32)
        speech = np.full(int(9.8 * self.sampling_rate), 0.2, dtype=np.float32)
        pause = np.zeros(int(0.2 * self.sampling_rate), dtype=np.float32)
        right_speech = np.full(int(0.6 * self.sampling_rate), 0.3, dtype=np.float32)
        tail = np.zeros(int(0.5 * self.sampling_rate), dtype=np.float32)
        audio = np.concatenate((idle, speech, pause, right_speech, tail))
        service, captures = self._service(audio, end_vad_silence_ms=400)

        with patch("services.stt.service.time.time", self.FakeClock().time):
            await self._next_utterances(service, 2)

        self.assertEqual(len(captures), 2)
        self.assertGreaterEqual(captures[0].size, int(9.8 * self.sampling_rate))
        self.assertLessEqual(captures[0].size, int(10.2 * self.sampling_rate))
        self.assertTrue(np.any(captures[1] > 0.25))


if __name__ == "__main__":
    unittest.main()
