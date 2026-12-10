from __future__ import annotations

import asyncio
import errno
import json
import logging
from collections import deque
from dataclasses import dataclass
from queue import Empty
from threading import Lock
from typing import Optional
import time
from urllib.parse import parse_qs, urlsplit

import numpy as np
import sounddevice as sd
import soxr
from services.runtime.events import emit_runtime_event

logger = logging.getLogger(__name__)


@dataclass
class AudioSourceSpec:
    capture_mode: str
    device_id: int | None = None
    device_name: str = ""
    native_samplerate: int = 16000
    channels: int = 1


@dataclass
class PCMChunk:
    samples: np.ndarray
    sample_rate: int
    channels: int
    timestamp: float
    source_name: str
    discontinuity: bool = False


BROWSER_PCM_MAGIC = b"PCM2"
BROWSER_PCM_HEADER_SIZE = 32
BROWSER_PCM_MAX_FRAME_BYTES = 1_048_608
BROWSER_PCM_MAX_SAFE_INTEGER = (1 << 53) - 1
BROWSER_PCM_MAX_FUTURE_S = 60.0
BROWSER_PCM_MAX_AGE_S = 24 * 60 * 60


def _decode_browser_pcm_frame(
    message: bytes,
    sample_rate: int,
) -> tuple[int, int, float, bool, int, np.ndarray]:
    if (
        len(message) < BROWSER_PCM_HEADER_SIZE
        or len(message) > BROWSER_PCM_MAX_FRAME_BYTES
    ):
        raise ValueError(f"Invalid browser PCM frame size: {len(message)}")
    if message[:4] != BROWSER_PCM_MAGIC:
        raise ValueError("Unsupported browser PCM frame; protocol v2 is required")

    cursor = int.from_bytes(message[4:12], "little", signed=False)
    sample_count = int.from_bytes(message[12:16], "little", signed=False)
    capture_end_us = int.from_bytes(message[16:24], "little", signed=False)
    flags = message[24]
    reserved = message[25:28]
    dropped_frames = int.from_bytes(message[28:32], "little", signed=False)
    if cursor > BROWSER_PCM_MAX_SAFE_INTEGER:
        raise ValueError("Browser PCM sample cursor exceeds JavaScript safe integer range")
    if sample_count <= 0 or sample_count > sample_rate:
        raise ValueError(f"Invalid browser PCM sample count: {sample_count}")
    if cursor + sample_count > BROWSER_PCM_MAX_SAFE_INTEGER:
        raise ValueError("Browser PCM sample range exceeds JavaScript safe integer range")
    if len(message) != BROWSER_PCM_HEADER_SIZE + sample_count * 4:
        raise ValueError("Browser PCM sample count does not match frame size")
    if capture_end_us <= 0 or capture_end_us > BROWSER_PCM_MAX_SAFE_INTEGER:
        raise ValueError("Invalid browser PCM capture timestamp")
    if flags & ~0x01 or reserved != b"\0\0\0":
        raise ValueError("Invalid browser PCM frame flags")
    if dropped_frames > 1_000_000:
        raise ValueError("Invalid browser PCM dropped-frame count")

    samples = np.frombuffer(
        message,
        dtype="<f4",
        count=sample_count,
        offset=BROWSER_PCM_HEADER_SIZE,
    )
    if not np.all(np.isfinite(samples)):
        raise ValueError("Browser PCM frame contains non-finite samples")
    return (
        cursor,
        sample_count,
        capture_end_us / 1_000_000.0,
        bool(flags & 0x01),
        dropped_frames,
        samples,
    )


class PCMChunkBuffer:
    def __init__(self, max_chunks: int = 256, drop_oldest_on_overflow: bool = True):
        self._queue: deque[PCMChunk] = deque()
        self._lock = Lock()
        self.max_chunks = max_chunks
        self.drop_oldest_on_overflow = drop_oldest_on_overflow
        self.dropped_chunks = 0
        self.total_pushed = 0
        self._pending_discontinuity = False

    def push(self, chunk: PCMChunk) -> None:
        with self._lock:
            if self.max_chunks > 0 and len(self._queue) >= self.max_chunks:
                if not self.drop_oldest_on_overflow:
                    self.dropped_chunks += 1
                    self._pending_discontinuity = True
                    return

                self._queue.popleft()
                self.dropped_chunks += 1
                if self._queue:
                    self._queue[0].discontinuity = True
                else:
                    self._pending_discontinuity = True

            if self._pending_discontinuity:
                chunk.discontinuity = True
                self._pending_discontinuity = False
            self._queue.append(chunk)
            self.total_pushed += 1

    def get_nowait(self) -> PCMChunk:
        with self._lock:
            if not self._queue:
                raise Empty
            return self._queue.popleft()

    def qsize(self) -> int:
        with self._lock:
            return len(self._queue)


def query_audio_devices() -> list[dict]:
    try:
        return list(sd.query_devices())
    except Exception as exc:
        logger.error("Failed to query audio devices: %s", exc)
        return []


def describe_audio_devices() -> list[str]:
    lines: list[str] = []
    for idx, device in enumerate(query_audio_devices()):
        hostapi = _hostapi_name(device) or "Unknown"
        lines.append(
            f"[{idx}] {device.get('name', '<unknown>')} | hostapi={hostapi} | "
            f"in={device.get('max_input_channels', 0)} | out={device.get('max_output_channels', 0)} | "
            f"default_sr={int(device.get('default_samplerate', 0) or 0)}"
        )
    return lines


def _hostapi_name(device: dict) -> str:
    try:
        return str(sd.query_hostapis(device["hostapi"])["name"])
    except Exception:
        return ""


def _contains_name(device: dict, target_name: str) -> bool:
    return target_name.lower() in str(device.get("name", "")).lower()


def find_audio_device(target_name: str = "CABLE Output", fallback_id: Optional[int] = None) -> Optional[int]:
    devices = query_audio_devices()
    best_match_id = None
    for i, device in enumerate(devices):
        if device.get("max_input_channels", 0) > 0 and _contains_name(device, target_name):
            hostapi = _hostapi_name(device)
            if "WASAPI" in hostapi:
                logger.info("Found target input device (WASAPI): %s (ID: %s)", device["name"], i)
                return i
            if best_match_id is None:
                best_match_id = i

    if best_match_id is not None:
        logger.info("Found target input device: %s (ID: %s)", devices[best_match_id]["name"], best_match_id)
        return best_match_id

    logger.warning("Target audio input containing '%s' not found.", target_name)

    if fallback_id is not None and fallback_id < len(devices):
        device = devices[fallback_id]
        if device.get("max_input_channels", 0) > 0:
            logger.info("Using fallback input device: %s (ID: %s)", device["name"], fallback_id)
            return fallback_id

    try:
        default_input = sd.default.device[0]
        if default_input is not None:
            device = devices[default_input]
            if device.get("max_input_channels", 0) > 0:
                logger.info("Using default input device: %s (ID: %s)", device["name"], default_input)
                return default_input
    except Exception as exc:
        logger.error("Failed to get default input audio device: %s", exc)

    for i, device in enumerate(devices):
        if device.get("max_input_channels", 0) > 0:
            logger.info("Using first available input device: %s (ID: %s)", device["name"], i)
            return i

    logger.error("No input audio devices found.")
    return None


def build_audio_source(config) -> AudioSourceSpec:
    audio_conf = getattr(config, "audio", config)
    capture_mode = str(
        getattr(audio_conf, "capture_mode", "input_device")
    ).strip().lower()
    if capture_mode == "browser_tab":
        return AudioSourceSpec(
            capture_mode="browser_tab",
            device_name="browser-tab",
            native_samplerate=48000,
            channels=1,
        )
    target_name = getattr(audio_conf, "device_name", "")
    fallback_id = getattr(audio_conf, "fallback_mic_id", None)
    device_id = find_audio_device(target_name=target_name or "CABLE Output", fallback_id=fallback_id)
    if device_id is None:
        return AudioSourceSpec(capture_mode=capture_mode)
    device = query_audio_devices()[device_id]
    return AudioSourceSpec(
        capture_mode="input_device",
        device_id=device_id,
        device_name=str(device["name"]),
        native_samplerate=int(device["default_samplerate"]),
        channels=max(1, int(device["max_input_channels"])),
    )


class BrowserPCMWebSocketCapture:
    """Receives mono float32 PCM from the browser extension."""

    def __init__(
        self,
        host: str,
        port: int,
        target_samplerate: int,
        gain: float,
        buffer: PCMChunkBuffer,
    ):
        self.host = str(host)
        self._preferred_port = int(port)
        self.port = self._preferred_port
        self.target_samplerate = int(target_samplerate)
        self.gain = float(gain)
        self.buffer = buffer
        self._active_connection = None
        self._active_session_started_at = 0
        self._connection_lock = asyncio.Lock()

    async def _handle_connection(self, websocket) -> None:
        request = getattr(websocket, "request", None)
        request_path = getattr(request, "path", "")
        request_headers = getattr(request, "headers", {})
        origin = request_headers.get("Origin", "") if request_headers else ""
        parsed_request = urlsplit(request_path)
        if parsed_request.path != "/audio":
            await websocket.close(code=1008, reason="Invalid audio endpoint")
            return
        if origin:
            parsed_origin = urlsplit(origin)
            if (
                parsed_origin.scheme != "chrome-extension"
                or not parsed_origin.hostname
            ):
                await websocket.close(code=1008, reason="Invalid origin")
                return
        query = parse_qs(parsed_request.query)
        try:
            session_started_at = int(query.get("session_started_at", [""])[0])
        except ValueError:
            session_started_at = 0
        if session_started_at <= 0:
            session_started_at = int(time.time() * 1000)
        async with self._connection_lock:
            previous_connection = self._active_connection
            if (
                previous_connection is not None
                and session_started_at < self._active_session_started_at
            ):
                await websocket.close(
                    code=4001,
                    reason="A newer browser capture is active",
                )
                return
            self._active_connection = websocket
            self._active_session_started_at = session_started_at
            if previous_connection is not None:
                await previous_connection.close(
                    code=4001,
                    reason="Capture moved to another browser",
                )

        resampler = StreamingAudioResampler(48000, self.target_samplerate)
        expected_cursor: int | None = None
        active_session_id: str | None = None
        anchor_cursor = 0
        anchor_epoch_us = 0
        discontinuity_pending = True
        last_capture_end: float | None = None
        logger.info("Browser audio extension connected.")
        try:
            await websocket.send(
                json.dumps(
                    {
                        "type": "ready",
                        "protocol_version": 2,
                        "format": "f32le",
                        "clock": "unix-epoch-us",
                        "target_sample_rate": self.target_samplerate,
                    }
                )
            )
            async for message in websocket:
                if isinstance(message, str):
                    try:
                        payload = json.loads(message)
                    except (TypeError, json.JSONDecodeError):
                        await websocket.close(
                            code=1002,
                            reason="Invalid stream metadata; reload the browser extension",
                        )
                        return
                    if not isinstance(payload, dict):
                        await websocket.close(
                            code=1002,
                            reason="Invalid stream metadata; reload the browser extension",
                        )
                        return
                    if payload.get("type") != "stream_start":
                        continue
                    if (
                        isinstance(payload.get("protocol_version"), bool)
                        or payload.get("protocol_version") != 2
                    ):
                        reason = (
                            "Browser audio protocol v2 required; "
                            "reload the browser extension"
                        )
                        logger.warning("Rejected browser audio client: %s", reason)
                        await websocket.close(code=1002, reason=reason)
                        return
                    input_rate = payload.get("sample_rate")
                    channels = payload.get("channels")
                    sample_format = payload.get("format")
                    session_id = payload.get("session_id")
                    clock = payload.get("clock")
                    clock_anchor = payload.get("clock_anchor")
                    if (
                        isinstance(input_rate, bool)
                        or not isinstance(input_rate, int)
                        or not 8000 <= input_rate <= 192000
                    ):
                        reason = "Invalid browser sample rate"
                    elif (
                        isinstance(channels, bool)
                        or not isinstance(channels, int)
                        or channels != 1
                        or sample_format != "f32le"
                    ):
                        reason = "Unsupported browser PCM format"
                    elif not isinstance(session_id, str) or not 1 <= len(session_id) <= 128:
                        reason = "Invalid browser session id"
                    elif clock != "unix-epoch-us":
                        reason = "Unsupported browser capture clock"
                    elif not isinstance(clock_anchor, dict):
                        reason = "Missing browser capture clock anchor"
                    else:
                        reason = ""
                    if reason:
                        logger.warning("Rejected browser stream metadata: %s", reason)
                        await websocket.close(code=1002, reason=reason)
                        return

                    anchor_cursor = clock_anchor.get("sample_cursor")
                    anchor_epoch_us = clock_anchor.get("epoch_time_us")
                    if (
                        isinstance(anchor_cursor, bool)
                        or not isinstance(anchor_cursor, int)
                        or not 0 <= anchor_cursor <= BROWSER_PCM_MAX_SAFE_INTEGER
                        or isinstance(anchor_epoch_us, bool)
                        or not isinstance(anchor_epoch_us, int)
                        or not 0 < anchor_epoch_us <= BROWSER_PCM_MAX_SAFE_INTEGER
                    ):
                        reason = "Invalid browser capture clock anchor"
                        logger.warning("Rejected browser stream metadata: %s", reason)
                        await websocket.close(code=1002, reason=reason)
                        return
                    anchor_age = time.time() - anchor_epoch_us / 1_000_000.0
                    if (
                        anchor_age < -BROWSER_PCM_MAX_FUTURE_S
                        or anchor_age > BROWSER_PCM_MAX_AGE_S
                    ):
                        reason = "Browser capture clock anchor is unreasonable"
                        logger.warning("Rejected browser stream metadata: %s", reason)
                        await websocket.close(code=1002, reason=reason)
                        return

                    resampler = StreamingAudioResampler(
                        input_rate,
                        self.target_samplerate,
                    )
                    expected_cursor = None
                    active_session_id = session_id
                    discontinuity_pending = True
                    last_capture_end = None
                    logger.info(
                        "Browser PCM v2 stream started: session=%s input_sr=%s target_sr=%s",
                        session_id,
                        input_rate,
                        self.target_samplerate,
                    )
                    continue

                if active_session_id is None:
                    reason = "Browser stream metadata required before PCM frames"
                    logger.warning("Rejected browser audio frame: %s", reason)
                    await websocket.close(code=1002, reason=reason)
                    return
                try:
                    (
                        cursor,
                        sample_count,
                        capture_end,
                        frame_discontinuity,
                        dropped_frames,
                        samples,
                    ) = _decode_browser_pcm_frame(message, input_rate)
                except (TypeError, ValueError) as exc:
                    reason = str(exc)[:120]
                    logger.warning("Rejected browser PCM frame: %s", reason)
                    await websocket.close(code=1002, reason=reason)
                    return

                now = time.time()
                if capture_end > now + BROWSER_PCM_MAX_FUTURE_S:
                    reason = "Browser PCM capture clock is too far in the future"
                elif capture_end < now - BROWSER_PCM_MAX_AGE_S:
                    reason = "Browser PCM capture clock is unreasonably old"
                else:
                    reason = ""
                if reason:
                    logger.warning("Rejected browser PCM frame: %s", reason)
                    await websocket.close(code=1002, reason=reason)
                    return

                if expected_cursor is not None and cursor < expected_cursor:
                    reason = "Browser PCM sample cursor moved backwards or overlaps prior audio"
                    logger.warning("Rejected browser PCM frame: %s", reason)
                    await websocket.close(code=1002, reason=reason)
                    return

                if cursor >= anchor_cursor:
                    expected_capture_end = (
                        anchor_epoch_us / 1_000_000.0
                        + (cursor + sample_count - anchor_cursor) / input_rate
                    )
                    if abs(capture_end - expected_capture_end) > 0.25:
                        reason = "Browser PCM timestamp does not match its sample clock"
                        logger.warning("Rejected browser PCM frame: %s", reason)
                        await websocket.close(code=1002, reason=reason)
                        return
                if (
                    last_capture_end is not None
                    and capture_end < last_capture_end - 0.25
                ):
                    reason = "Browser PCM capture clock moved backwards"
                    logger.warning("Rejected browser PCM frame: %s", reason)
                    await websocket.close(code=1002, reason=reason)
                    return

                cursor_gap = expected_cursor is not None and cursor != expected_cursor
                if cursor_gap:
                    logger.warning(
                        "Browser PCM sample gap: expected=%s received=%s",
                        expected_cursor,
                        cursor,
                    )
                if dropped_frames:
                    logger.warning(
                        "Browser sender dropped %s PCM frames before delivery",
                        dropped_frames,
                    )
                frame_has_gap = (
                    expected_cursor is None
                    or cursor_gap
                    or frame_discontinuity
                    or dropped_frames > 0
                )
                if frame_has_gap:
                    discontinuity_pending = True
                if frame_has_gap and expected_cursor is not None:
                    resampler.reset()
                expected_cursor = cursor + sample_count
                last_capture_end = capture_end
                pcm = resampler.process(samples)
                if pcm.size:
                    capture_end_for_pcm = (
                        capture_end
                        - resampler.delay_samples / self.target_samplerate
                    )
                    self.buffer.push(
                        PCMChunk(
                            samples=np.clip(
                                pcm * self.gain,
                                -1.0,
                                1.0,
                            ),
                            sample_rate=self.target_samplerate,
                            channels=1,
                            timestamp=capture_end_for_pcm,
                            source_name="browser-tab",
                            discontinuity=discontinuity_pending or frame_has_gap,
                        )
                    )
                    discontinuity_pending = False
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "Browser audio connection ended with error: %s",
                exc,
            )
        finally:
            async with self._connection_lock:
                if self._active_connection is websocket:
                    self._active_connection = None
                    self._active_session_started_at = 0
            logger.info("Browser audio extension disconnected.")

    async def serve(self) -> None:
        try:
            from websockets.asyncio.server import serve
        except ImportError as exc:
            raise RuntimeError(
                "Browser tab capture requires the 'websockets' package."
            ) from exc

        async def bind(port: int):
            return await serve(
                self._handle_connection,
                self.host,
                port,
                compression=None,
                max_size=1_048_580,
                ping_interval=20,
                ping_timeout=20,
            )

        try:
            server = await bind(self._preferred_port)
        except OSError as exc:
            if exc.errno not in {errno.EADDRINUSE, errno.EACCES, 10013, 10048} and getattr(exc, "winerror", None) not in {10013, 10048}:
                raise
            logger.warning("Browser audio port %s unavailable; selecting an ephemeral port", self._preferred_port)
            server = await bind(0)
        async with server:
            self.port = int(server.sockets[0].getsockname()[1])
            emit_runtime_event(f"browser_audio_port:{self.port}")
            logger.info(
                "Browser PCM bridge listening on ws://%s:%s/audio",
                self.host,
                self.port,
            )
            await asyncio.Future()





def normalize_mono_audio_chunk(
    audio_data: np.ndarray,
    native_samplerate: int,
    target_samplerate: int,
    gain: float = 1.0,
) -> np.ndarray:
    audio_data = np.asarray(audio_data, dtype=np.float32)
    audio_data = audio_data.astype(np.float32)

    if native_samplerate != target_samplerate and audio_data.size:
        audio_data = soxr.resample(
            audio_data,
            native_samplerate,
            target_samplerate,
            quality="HQ",
        ).astype(np.float32, copy=False)

    return np.clip(audio_data * gain, -1.0, 1.0)


class StreamingAudioResampler:
    """Anti-aliased mono resampler that preserves filter state across callbacks."""

    def __init__(self, input_rate: int, output_rate: int, quality: str = "HQ"):
        self.input_rate = int(input_rate)
        self.output_rate = int(output_rate)
        self.quality = quality
        self._stream = None
        if self.input_rate != self.output_rate:
            self._stream = soxr.ResampleStream(
                self.input_rate,
                self.output_rate,
                num_channels=1,
                dtype="float32",
                quality=quality,
            )

    def process(self, samples: np.ndarray) -> np.ndarray:
        audio = np.asarray(samples, dtype=np.float32).reshape(-1)
        if self._stream is None:
            return audio
        if audio.size == 0:
            return np.empty(0, dtype=np.float32)
        return self._stream.resample_chunk(audio, last=False).astype(np.float32, copy=False)

    @property
    def delay_samples(self) -> float:
        """Pending output duration reported by soxr, in output-rate samples."""
        if self._stream is None:
            return 0.0
        return float(self._stream.delay())

    def flush(self) -> np.ndarray:
        if self._stream is None:
            return np.empty(0, dtype=np.float32)
        return self._stream.resample_chunk(
            np.empty(0, dtype=np.float32),
            last=True,
        ).astype(np.float32, copy=False)

    def reset(self) -> None:
        if self._stream is not None:
            self._stream.clear()


class DevicePCMStreamCapture:
    def __init__(
        self,
        spec: AudioSourceSpec,
        target_samplerate: int,
        chunk_size_ms: int,
        gain: float,
        buffer: PCMChunkBuffer,
        processor=None,
    ):
        self.spec = spec
        self.target_samplerate = int(target_samplerate)
        self.chunk_size_ms = int(chunk_size_ms)
        self.gain = float(gain)
        self.buffer = buffer
        self.processor = processor
        self._resampler = StreamingAudioResampler(
            input_rate=int(self.spec.native_samplerate),
            output_rate=self.target_samplerate,
        )
        self._stream = None

    @property
    def is_active(self) -> bool:
        return bool(self._stream is not None and self._stream.active)

    def _callback(self, indata, frames, time_info, status):
        if status:
            logger.warning("Audio stream status: %s", status)
        mono = np.mean(indata, axis=1) if indata.ndim > 1 else indata.copy()
        mono = np.asarray(mono, dtype=np.float32)
        if self.processor is not None:
            try:
                mono = self.processor.process(mono)
            except Exception as exc:
                logger.exception("Audio processor failed, using raw PCM for this chunk: %s", exc)
        pcm = self._resampler.process(mono)
        pcm = np.clip(pcm * self.gain, -1.0, 1.0)
        self._push_pcm(pcm)

    def _push_pcm(self, pcm: np.ndarray) -> None:
        if pcm.size == 0:
            return
        self.buffer.push(
            PCMChunk(
                samples=pcm,
                sample_rate=self.target_samplerate,
                channels=1,
                timestamp=time.time(),
                source_name=self.spec.device_name or f"device:{self.spec.device_id}",
            )
        )

    def start(self):
        self._resampler.reset()
        blocksize = int(self.chunk_size_ms * int(self.spec.native_samplerate) / 1000)
        self._stream = make_sounddevice_stream(self.spec, self._callback, blocksize)
        self._stream.start()
        logger.info(
            "PCM capture started: mode=%s device=%s (%s) native_sr=%s target_sr=%s buffer=%s",
            self.spec.capture_mode,
            self.spec.device_id,
            self.spec.device_name,
            self.spec.native_samplerate,
            self.target_samplerate,
            self.buffer.max_chunks,
        )
        return self

    def stop(self):
        if self._stream is None:
            return
        try:
            self._stream.stop()
            self._stream.close()
        finally:
            self._stream = None
        tail = self._resampler.flush()
        self._push_pcm(np.clip(tail * self.gain, -1.0, 1.0))
        logger.info(
            "PCM capture stopped. total_pushed=%s dropped=%s remaining=%s",
            self.buffer.total_pushed,
            self.buffer.dropped_chunks,
            self.buffer.qsize(),
        )
def make_sounddevice_stream(spec: AudioSourceSpec, callback, blocksize: int):
    if spec.device_id is None:
        raise RuntimeError("Audio source device is not configured.")
    stream_kwargs = {
        "samplerate": spec.native_samplerate,
        "channels": spec.channels,
        "callback": callback,
        "blocksize": blocksize,
        "dtype": "float32",
        "device": spec.device_id,
    }
    return sd.InputStream(**stream_kwargs)
