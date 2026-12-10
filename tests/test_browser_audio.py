import asyncio
import contextlib
import errno
import json
import socket
import struct
from types import SimpleNamespace
from unittest import mock
import time
import unittest

import numpy as np
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from services.stt.audio import (
    BrowserPCMWebSocketCapture,
    PCMChunk,
    PCMChunkBuffer,
    StreamingAudioResampler,
    build_audio_source,
)


def _v2_stream_start(
    session_id="test-session",
    *,
    anchor_cursor=0,
    anchor_epoch_us=None,
):
    if anchor_epoch_us is None:
        anchor_epoch_us = round(time.time() * 1_000_000)
    return json.dumps(
        {
            "type": "stream_start",
            "protocol_version": 2,
            "format": "f32le",
            "sample_rate": 48000,
            "channels": 1,
            "session_id": session_id,
            "clock": "unix-epoch-us",
            "clock_anchor": {
                "sample_cursor": anchor_cursor,
                "epoch_time_us": anchor_epoch_us,
            },
        }
    )


def _v2_pcm_frame(samples, *, cursor, capture_end, flags=0, dropped=0):
    samples = np.asarray(samples, dtype="<f4")
    header = struct.pack(
        "<4sQIQB3sI",
        b"PCM2",
        cursor,
        samples.size,
        round(capture_end * 1_000_000),
        flags,
        b"\0\0\0",
        dropped,
    )
    return header + samples.tobytes()


class _FakeWebSocket:
    def __init__(self, messages):
        self.request = SimpleNamespace(
            path="/audio?session_started_at=1",
            headers={},
        )
        self.messages = iter(messages)
        self.sent = []
        self.closed = None

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self.messages)
        except StopIteration:
            raise StopAsyncIteration

    async def send(self, message):
        self.sent.append(message)

    async def close(self, code=1000, reason=""):
        self.closed = (code, reason)


class BrowserAudioSourceTests(unittest.TestCase):
    def test_browser_source_does_not_require_an_audio_device(self):
        config = SimpleNamespace(
            audio=SimpleNamespace(capture_mode="browser_tab"),
        )

        source = build_audio_source(config)

        self.assertEqual(source.capture_mode, "browser_tab")
        self.assertIsNone(source.device_id)
        self.assertEqual(source.native_samplerate, 48000)

    def test_pcm_chunk_default_discontinuity_is_backward_compatible(self):
        chunk = PCMChunk(np.zeros(8), 16000, 1, time.time(), "test")

        self.assertFalse(chunk.discontinuity)

    def test_buffer_overflow_marks_next_delivered_chunk_discontinuous(self):
        buffer = PCMChunkBuffer(max_chunks=1)

        def chunk():
            return PCMChunk(np.zeros(8), 16000, 1, time.time(), "test")

        first = chunk()
        second = chunk()
        buffer.push(first)
        buffer.push(second)

        delivered = buffer.get_nowait()
        self.assertIs(delivered, second)
        self.assertTrue(delivered.discontinuity)
        self.assertEqual(buffer.dropped_chunks, 1)

    def test_buffer_overflow_marks_next_queued_chunk_before_incoming_tail(self):
        buffer = PCMChunkBuffer(max_chunks=3)
        queued = [
            PCMChunk(np.full(8, index), 16000, 1, time.time(), "test")
            for index in range(4)
        ]
        for item in queued:
            buffer.push(item)

        delivered = buffer.get_nowait()

        self.assertIs(delivered, queued[1])
        self.assertTrue(delivered.discontinuity)
        self.assertFalse(queued[3].discontinuity)
        self.assertEqual(buffer.dropped_chunks, 1)

    def test_rejected_queue_overflow_marks_following_chunk(self):
        buffer = PCMChunkBuffer(max_chunks=1, drop_oldest_on_overflow=False)

        def chunk():
            return PCMChunk(np.zeros(8), 16000, 1, time.time(), "test")

        buffer.push(chunk())
        buffer.push(chunk())
        buffer.get_nowait()
        following = chunk()
        buffer.push(following)

        self.assertTrue(buffer.get_nowait().discontinuity)
        self.assertEqual(buffer.dropped_chunks, 1)


class BrowserPCMBridgeTests(unittest.IsolatedAsyncioTestCase):
    async def test_unrelated_bind_error_is_not_masked(self):
        capture = BrowserPCMWebSocketCapture("127.0.0.1", 8766, 16000, 1.0, PCMChunkBuffer(max_chunks=8))
        with mock.patch("websockets.asyncio.server.serve", side_effect=OSError(errno.EINVAL, "bad bind")) as bind:
            with self.assertRaises(OSError):
                await capture.serve()
            self.assertEqual(bind.call_count, 1)

    async def test_occupied_port_fallback_connects_and_restart_retries(self):
        with socket.socket() as occupied:
            occupied.bind(("127.0.0.1", 0))
            occupied.listen()
            preferred = occupied.getsockname()[1]
            capture = BrowserPCMWebSocketCapture("127.0.0.1", preferred, 16000, 1.0, PCMChunkBuffer(max_chunks=8))
            with mock.patch("services.stt.audio.emit_runtime_event", create=True) as emit:
                task = asyncio.create_task(capture.serve())
                try:
                    for _ in range(100):
                        if emit.called or task.done():
                            break
                        await asyncio.sleep(0.01)
                    if task.done():
                        await task
                    self.assertNotEqual(capture.port, preferred)
                    emit.assert_called_once_with(f"browser_audio_port:{capture.port}")
                    async with connect(f"ws://127.0.0.1:{capture.port}/audio") as ws:
                        self.assertEqual(json.loads(await ws.recv())["type"], "ready")
                finally:
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
        with mock.patch("services.stt.audio.emit_runtime_event", create=True) as emit:
            task = asyncio.create_task(capture.serve())
            try:
                for _ in range(100):
                    if emit.called or task.done():
                        break
                    await asyncio.sleep(0.01)
                if task.done():
                    await task
                self.assertEqual(capture.port, preferred)
            finally:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    async def test_delayed_frame_keeps_capture_end_timestamp(self):
        buffer = PCMChunkBuffer(max_chunks=8)
        capture = BrowserPCMWebSocketCapture(
            host="127.0.0.1",
            port=0,
            target_samplerate=16000,
            gain=1.0,
            buffer=buffer,
        )
        now = time.time()
        capture_end = now - 5.0
        websocket = _FakeWebSocket(
            [
                _v2_stream_start(
                    anchor_cursor=96000,
                    anchor_epoch_us=round((capture_end - 0.04) * 1_000_000),
                ),
                _v2_pcm_frame(
                    np.full(1920, 0.375, dtype="<f4"),
                    cursor=96000,
                    capture_end=capture_end,
                ),
            ]
        )

        await capture._handle_connection(websocket)

        chunk = buffer.get_nowait()
        expected_resampler = StreamingAudioResampler(48000, 16000)
        expected_resampler.process(np.full(1920, 0.375, dtype=np.float32))
        expected_pcm_end = (
            capture_end - expected_resampler.delay_samples / 16000
        )
        self.assertAlmostEqual(chunk.timestamp, expected_pcm_end, delta=0.001)
        self.assertLess(chunk.timestamp, capture_end)
        self.assertLess(now - chunk.timestamp, 6.0)

    async def test_legacy_metadata_is_rejected_with_reload_diagnostic(self):
        capture = BrowserPCMWebSocketCapture(
            host="127.0.0.1",
            port=0,
            target_samplerate=16000,
            gain=1.0,
            buffer=PCMChunkBuffer(max_chunks=8),
        )
        websocket = _FakeWebSocket(
            [
                json.dumps(
                    {
                        "type": "stream_start",
                        "format": "f32le",
                        "sample_rate": 48000,
                        "channels": 1,
                    }
                )
            ]
        )

        await capture._handle_connection(websocket)

        self.assertEqual(websocket.closed[0], 1002)
        self.assertIn("protocol v2 required", websocket.closed[1])
        self.assertIn("reload", websocket.closed[1])

    async def test_cursor_gap_and_new_session_reset_resampler_and_mark_chunks(self):
        buffer = PCMChunkBuffer(max_chunks=8)
        capture = BrowserPCMWebSocketCapture(
            host="127.0.0.1",
            port=0,
            target_samplerate=16000,
            gain=1.0,
            buffer=buffer,
        )
        capture_end = time.time()
        start_epoch_us = round((capture_end - 0.04) * 1_000_000)
        messages = [
            _v2_stream_start(
                "session-a",
                anchor_epoch_us=start_epoch_us,
            ),
            _v2_pcm_frame(
                np.full(1920, 0.125, dtype="<f4"),
                cursor=0,
                capture_end=capture_end,
            ),
            _v2_pcm_frame(
                np.full(1920, -0.5, dtype="<f4"),
                cursor=4800,
                capture_end=capture_end + 0.1,
            ),
            _v2_stream_start(
                "session-b",
                anchor_cursor=96000,
                anchor_epoch_us=round((capture_end + 0.1) * 1_000_000),
            ),
            _v2_pcm_frame(
                np.full(1920, 0.75, dtype="<f4"),
                cursor=96000,
                capture_end=capture_end + 0.14,
            ),
        ]

        await capture._handle_connection(_FakeWebSocket(messages))

        chunks = [buffer.get_nowait() for _ in range(3)]
        self.assertTrue(all(chunk.discontinuity for chunk in chunks))
        self.assertGreater(float(np.mean(chunks[0].samples)), 0.05)
        self.assertLess(float(np.mean(chunks[1].samples)), -0.3)
        self.assertGreater(float(np.mean(chunks[2].samples)), 0.5)

    async def test_gap_marker_survives_resampler_callbacks_without_output(self):
        buffer = PCMChunkBuffer(max_chunks=8)
        capture = BrowserPCMWebSocketCapture(
            host="127.0.0.1",
            port=0,
            target_samplerate=16000,
            gain=1.0,
            buffer=buffer,
        )
        anchor_us = round((time.time() - 0.04) * 1_000_000)
        anchor_time = anchor_us / 1_000_000.0
        samples = np.full(1920, 0.2, dtype="<f4")
        messages = [
            _v2_stream_start(anchor_epoch_us=anchor_us),
            _v2_pcm_frame(
                samples,
                cursor=0,
                capture_end=anchor_time + 1920 / 48000,
            ),
            _v2_pcm_frame(
                np.full(64, -0.4, dtype="<f4"),
                cursor=5000,
                capture_end=anchor_time + (5000 + 64) / 48000,
            ),
        ]
        cursor = 5064
        for _ in range(30):
            messages.append(
                _v2_pcm_frame(
                    np.full(64, -0.4, dtype="<f4"),
                    cursor=cursor,
                    capture_end=anchor_time + (cursor + 64) / 48000,
                )
            )
            cursor += 64

        await capture._handle_connection(_FakeWebSocket(messages))

        chunks = [buffer.get_nowait(), buffer.get_nowait()]
        self.assertTrue(chunks[0].discontinuity)
        self.assertTrue(chunks[1].discontinuity)
        self.assertLess(float(np.mean(chunks[1].samples)), -0.2)

    async def test_replayed_or_overlapping_cursor_range_is_rejected(self):
        for replay_cursor in (0, 960):
            with self.subTest(replay_cursor=replay_cursor):
                now = time.time()
                anchor_us = round((now - 0.04) * 1_000_000)
                anchor_time = anchor_us / 1_000_000.0
                buffer = PCMChunkBuffer(max_chunks=8)
                capture = BrowserPCMWebSocketCapture(
                    host="127.0.0.1",
                    port=0,
                    target_samplerate=16000,
                    gain=1.0,
                    buffer=buffer,
                )
                repeated_end = anchor_time + (replay_cursor + 1920) / 48000
                websocket = _FakeWebSocket(
                    [
                        _v2_stream_start(anchor_epoch_us=anchor_us),
                        _v2_pcm_frame(
                            np.full(1920, 0.25, dtype="<f4"),
                            cursor=0,
                            capture_end=anchor_time + 1920 / 48000,
                        ),
                        _v2_pcm_frame(
                            np.full(1920, -0.75, dtype="<f4"),
                            cursor=replay_cursor,
                            capture_end=repeated_end,
                        ),
                    ]
                )

                await capture._handle_connection(websocket)

                self.assertEqual(websocket.closed[0], 1002)
                self.assertIn("overlaps", websocket.closed[1])
                self.assertEqual(buffer.qsize(), 1)
                self.assertGreater(
                    float(np.mean(buffer.get_nowait().samples)),
                    0.1,
                )

    async def test_malformed_frames_are_rejected_before_buffering(self):
        now = time.time()
        samples = np.full(1920, 0.25, dtype="<f4")
        valid = _v2_pcm_frame(samples, cursor=0, capture_end=now)
        bad_magic = b"OLD!" + valid[4:]
        bad_cursor = _v2_pcm_frame(
            samples,
            cursor=(1 << 53),
            capture_end=now,
        )
        bad_count = bytearray(valid)
        bad_count[12:16] = (1921).to_bytes(4, "little")
        bad_flags = bytearray(valid)
        bad_flags[24] = 2
        bad_clock = _v2_pcm_frame(
            samples,
            cursor=0,
            capture_end=now + 120,
        )
        cases = [
            ("bad magic", bad_magic),
            ("unsafe cursor", bad_cursor),
            ("sample count mismatch", bytes(bad_count)),
            ("invalid flags", bytes(bad_flags)),
            ("future clock", bad_clock),
        ]

        for label, frame in cases:
            with self.subTest(label=label):
                buffer = PCMChunkBuffer(max_chunks=8)
                capture = BrowserPCMWebSocketCapture(
                    host="127.0.0.1",
                    port=0,
                    target_samplerate=16000,
                    gain=1.0,
                    buffer=buffer,
                )
                websocket = _FakeWebSocket(
                    [
                        _v2_stream_start(
                            anchor_epoch_us=round(
                                (now - 0.04) * 1_000_000
                            ),
                        ),
                        frame,
                    ]
                )

                await capture._handle_connection(websocket)

                self.assertEqual(websocket.closed[0], 1002)
                self.assertEqual(buffer.qsize(), 0)

    async def test_new_browser_connection_takes_over_active_capture(self):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]

        capture = BrowserPCMWebSocketCapture(
            host="127.0.0.1",
            port=port,
            target_samplerate=16000,
            gain=1.0,
            buffer=PCMChunkBuffer(max_chunks=8),
        )
        server_task = asyncio.create_task(capture.serve())
        first = None
        second = None
        try:
            for _ in range(50):
                try:
                    first = await connect(
                        f"ws://127.0.0.1:{port}/audio?session_started_at=100"
                    )
                    break
                except OSError:
                    await asyncio.sleep(0.01)
            self.assertIsNotNone(first)
            await first.recv()

            second = await connect(
                f"ws://127.0.0.1:{port}/audio?session_started_at=200"
            )
            ready = json.loads(await asyncio.wait_for(second.recv(), timeout=1))
            self.assertEqual(ready["type"], "ready")
            with self.assertRaises(ConnectionClosed) as closed:
                await asyncio.wait_for(first.recv(), timeout=1)
            self.assertEqual(closed.exception.rcvd.code, 4001)

            stale = await connect(
                f"ws://127.0.0.1:{port}/audio?session_started_at=100"
            )
            with self.assertRaises(ConnectionClosed) as stale_closed:
                await asyncio.wait_for(stale.recv(), timeout=1)
            self.assertEqual(stale_closed.exception.rcvd.code, 4001)
        finally:
            if first is not None:
                await first.close()
            if second is not None:
                await second.close()
            server_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await server_task

    async def test_binary_pcm_reaches_resampled_buffer(self):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]

        buffer = PCMChunkBuffer(max_chunks=8)
        capture = BrowserPCMWebSocketCapture(
            host="127.0.0.1",
            port=port,
            target_samplerate=16000,
            gain=1.0,
            buffer=buffer,
        )
        server_task = asyncio.create_task(capture.serve())
        try:
            websocket = None
            for _ in range(50):
                try:
                    websocket = await connect(
                        f"ws://127.0.0.1:{port}/audio"
                    )
                    break
                except OSError:
                    await asyncio.sleep(0.01)
            self.assertIsNotNone(websocket)

            async with websocket:
                ready = json.loads(await websocket.recv())
                self.assertEqual(ready["type"], "ready")
                capture_end = time.time()
                await websocket.send(
                    _v2_stream_start(
                        anchor_epoch_us=round(
                            (capture_end - 0.04) * 1_000_000
                        ),
                    )
                )
                samples = np.full(1920, 0.125, dtype="<f4")
                frame = _v2_pcm_frame(
                    samples,
                    cursor=0,
                    capture_end=capture_end,
                )
                await websocket.send(frame)

                for _ in range(50):
                    if buffer.qsize():
                        break
                    await asyncio.sleep(0.01)

            chunk = buffer.get_nowait()
            self.assertEqual(chunk.sample_rate, 16000)
            self.assertEqual(chunk.source_name, "browser-tab")
            self.assertTrue(chunk.discontinuity)
            # The streaming resampler retains a short filter tail for the
            # following chunk instead of padding the first output block.
            self.assertGreater(chunk.samples.size, 400)
            self.assertTrue(np.all(np.isfinite(chunk.samples)))
        finally:
            server_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await server_task


if __name__ == "__main__":
    unittest.main()
