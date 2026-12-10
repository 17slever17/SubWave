from __future__ import annotations

import ctypes
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from services.stt.native_backend import (
    NativeASRBackend,
    NativeASRError,
    NativeASRTimeout,
)
from services.stt import native_worker


FAKE_WORKER = r'''import hashlib
import json
import struct
import sys
import time

mode = sys.argv[1]

def exact(size):
    result = bytearray()
    while len(result) < size:
        chunk = sys.stdin.buffer.read(size - len(result))
        if not chunk:
            return None if not result else bytes(result)
        result.extend(chunk)
    return bytes(result)

def send(message, partial=False):
    payload = json.dumps(message, separators=(",", ":")).encode()
    frame = struct.pack("<I", len(payload)) + payload
    if partial:
        for value in frame:
            sys.stdout.buffer.write(bytes((value,)))
            sys.stdout.buffer.flush()
    else:
        sys.stdout.buffer.write(frame)
        sys.stdout.buffer.flush()

if mode == "long_stderr":
    sys.stderr.write("e" * 500000)
    sys.stderr.flush()
if mode == "startup_timeout":
    time.sleep(30)
send({"type": "ready", "ok": True, "protocol": 1}, partial=True)
if mode == "never_read":
    time.sleep(30)
    raise SystemExit(0)
while True:
    header = exact(8)
    if header is None:
        break
    metadata_size, audio_size = struct.unpack("<II", header)
    metadata = json.loads(exact(metadata_size))
    audio = exact(audio_size) if audio_size else b""
    if metadata["op"] == "close":
        send({"type": "closed", "ok": True, "id": metadata["id"]}, partial=True)
        break
    if mode == "timeout":
        print("INFERENCE_STARTED", file=sys.stderr, flush=True)
        time.sleep(30)
        continue
    if mode == "delay":
        time.sleep(0.15)
    if mode == "error":
        send({"type": "result", "ok": False, "id": metadata["id"], "error": "native decode failure"})
        continue
    if mode == "fatal":
        send({"type": "fatal", "ok": False, "error": "Native ASR DLL returned invalid UTF-8 transcription"})
        raise SystemExit(1)
    send({
        "type": "result",
        "ok": True,
        "id": metadata["id"],
        "text": hashlib.sha256(audio).hexdigest(),
    }, partial=True)
'''


def make_backend(tmp_path: Path, mode: str = "ok", **kwargs) -> NativeASRBackend:
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"test model marker")
    worker_path = tmp_path / "fake_worker.py"
    worker_path.write_text(FAKE_WORKER, encoding="utf-8")
    return NativeASRBackend(
        engine="transcribe_cpp",
        model_path=model_path,
        threads=4,
        device="cpu",
        language="es",
        sample_rate=16_000,
        project_root=tmp_path,
        worker_command=[sys.executable, "-u", str(worker_path), mode],
        **kwargs,
    )


def test_native_engine_dll_paths_match_runtime_layout():
    assert NativeASRBackend._DLL_RELATIVE_PATHS == {
        "transcribe_cpp": Path("runtime/native_asr/transcribe/rt_asr_transcribe.dll"),
    }


def test_removed_engine_is_rejected_before_worker_start(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "services.stt.native_backend.subprocess.Popen",
        lambda *_args, **_kwargs: pytest.fail("Removed engine launched a worker"),
    )
    with pytest.raises(ValueError, match="Unsupported native ASR engine: 'parakeet_cpp'"):
        NativeASRBackend(
            engine="parakeet_cpp",
            model_path=tmp_path / "model.gguf",
            threads=4,
            device="cpu",
            language="es",
            sample_rate=16_000,
            project_root=tmp_path,
        )


def test_worker_rejects_removed_engine_with_framed_startup_error():
    result = subprocess.run(
        [
            sys.executable, "-m", "services.stt.native_worker",
            "--engine", "parakeet_cpp",
            "--library", "missing.dll",
            "--model", "missing.gguf",
            "--threads", "4",
            "--device", "cpu",
            "--language", "es",
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 2, result.stderr.decode("utf-8", errors="replace")
    metadata_size, = struct.unpack("<I", result.stdout[:4])
    assert len(result.stdout) == metadata_size + 4
    response = json.loads(result.stdout[4:])
    assert response == {
        "type": "startup_error",
        "ok": False,
        "error": "Unknown engine 'parakeet_cpp'",
    }


def test_protocol_handles_partial_frames_and_large_stderr(tmp_path):
    backend = make_backend(tmp_path, "long_stderr")
    samples = np.array([0.0, 0.25, -0.5, 1.0], dtype=np.float32)
    try:
        expected = hashlib.sha256(samples.astype("<f4", copy=False).tobytes()).hexdigest()
        assert backend.transcribe(samples) == expected
        assert len(backend._stderr_summary()) <= 12_000
    finally:
        backend.close()
    assert backend._process.poll() == 0


def test_worker_inference_error_is_explicit_and_worker_can_close(tmp_path):
    backend = make_backend(tmp_path, "error")
    with pytest.raises(NativeASRError, match="native decode failure"):
        backend.transcribe(np.ones(8, dtype=np.float32))
    assert not backend._closed
    backend.close()
    assert backend._closed


def test_worker_fatal_error_is_not_masked_by_missing_response_id(tmp_path):
    backend = make_backend(tmp_path, "fatal")
    backend._request_id = 8
    try:
        with pytest.raises(NativeASRError, match="Native ASR DLL returned invalid UTF-8 transcription"):
            backend.transcribe(np.ones(8, dtype=np.float32))
        assert backend._closed
        assert backend._process.poll() is not None
    finally:
        backend.close()


def test_inference_timeout_terminates_worker(tmp_path):
    backend = make_backend(tmp_path, "timeout", inference_timeout_s=0.1)
    with pytest.raises(NativeASRTimeout, match="inference"):
        backend.transcribe(np.ones(8, dtype=np.float32))
    assert backend._closed
    assert backend._process.poll() is not None


def test_request_write_timeout_kills_worker_that_never_reads_stdin(tmp_path):
    backend = make_backend(tmp_path, "never_read", inference_timeout_s=0.15)
    samples = np.ones(160_000, dtype=np.float32)  # 640 KB, larger than a pipe buffer.
    started = time.monotonic()
    try:
        with pytest.raises(NativeASRTimeout, match="request"):
            backend.transcribe(samples)
    finally:
        backend.close()

    assert time.monotonic() - started < 2.0
    assert backend._closed
    assert backend._process.poll() is not None
    assert not any(
        thread.name == "native-asr-protocol-writer" and thread.is_alive()
        for thread in threading.enumerate()
    )


def test_close_during_stuck_inference_is_bounded_and_unblocks_request(tmp_path):
    shutdown_timeout_s = 0.2
    backend = make_backend(
        tmp_path,
        "timeout",
        inference_timeout_s=30.0,
        shutdown_timeout_s=shutdown_timeout_s,
    )
    errors: list[BaseException] = []

    def transcribe():
        try:
            backend.transcribe(np.ones(8, dtype=np.float32))
        except BaseException as exc:
            errors.append(exc)

    request_thread = threading.Thread(target=transcribe)
    request_thread.start()
    started_wait = time.monotonic()
    while "INFERENCE_STARTED" not in backend._stderr_summary():
        if time.monotonic() - started_wait > 2.0:
            pytest.fail("Fake worker did not enter its stalled inference state")
        time.sleep(0.01)

    close_started = time.monotonic()
    close_thread = threading.Thread(target=backend.close)
    close_thread.start()
    close_thread.join(timeout=shutdown_timeout_s + 0.5)
    request_thread.join(timeout=1.0)

    assert not close_thread.is_alive()
    assert not request_thread.is_alive()
    assert time.monotonic() - close_started < shutdown_timeout_s + 0.5
    assert backend._closed
    assert backend._process.poll() is not None
    assert len(errors) == 1
    assert isinstance(errors[0], NativeASRError)


def test_startup_timeout_terminates_unresponsive_worker(tmp_path):
    with pytest.raises(NativeASRTimeout, match="startup"):
        make_backend(tmp_path, "startup_timeout", startup_timeout_s=0.1)


def test_close_serializes_after_inflight_transcription(tmp_path):
    backend = make_backend(tmp_path, "delay", inference_timeout_s=3.0)
    audio = np.ones(8, dtype=np.float32)
    results: list[str] = []
    errors: list[BaseException] = []

    def transcribe():
        try:
            results.append(backend.transcribe(audio))
        except BaseException as exc:
            errors.append(exc)

    request = threading.Thread(target=transcribe)
    request.start()
    time.sleep(0.03)
    backend.close()
    request.join(timeout=3.0)

    assert not request.is_alive()
    assert not errors
    assert results == [hashlib.sha256(audio.astype("<f4").tobytes()).hexdigest()]
    assert backend._process.poll() == 0


def test_unsupported_device_and_sample_rate_fail_before_worker_start(tmp_path):
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"test")
    common = dict(
        engine="transcribe_cpp",
        model_path=model_path,
        threads=4,
        language="es",
        project_root=tmp_path,
        worker_command=[sys.executable, "-c", "raise SystemExit(0)"],
    )
    with pytest.raises(RuntimeError, match="CPU only"):
        NativeASRBackend(**common, device="cuda", sample_rate=16_000)
    with pytest.raises(ValueError, match="16 kHz"):
        NativeASRBackend(**common, device="cpu", sample_rate=48_000)


class _Callable:
    def __init__(self, function):
        self.function = function

    def __call__(self, *args):
        return self.function(*args)


def test_bad_native_dll_abi_is_rejected(monkeypatch):
    class FakeDLL:
        rt_asr_abi_version = _Callable(lambda: 2)

    monkeypatch.setattr(native_worker.ctypes, "CDLL", lambda _path: FakeDLL())
    with pytest.raises(native_worker.NativeWorkerError, match="ABI mismatch"):
        native_worker.load_native_api("fake.dll")


def test_python_boundary_still_rejects_invalid_native_utf8():
    with pytest.raises(native_worker.NativeWorkerError, match="invalid UTF-8 transcription"):
        native_worker._decode_c_string(b"\xe5", "transcription")
    assert native_worker._decode_c_string("\u3042\u308b\ufffd\u30c1".encode("utf-8"), "transcription") == "\u3042\u308b\ufffd\u30c1"
