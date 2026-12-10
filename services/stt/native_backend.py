from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time
from queue import Empty, Queue
from typing import Sequence

import numpy as np


_REQUEST_HEADER = struct.Struct("<II")
_RESPONSE_HEADER = struct.Struct("<I")
_MAX_METADATA_BYTES = 64 * 1024
_MAX_RESPONSE_BYTES = 1024 * 1024
_MAX_AUDIO_SAMPLES = 16_000 * 60


class NativeASRError(RuntimeError):
    """A native worker or model operation failed."""


class NativeASRTimeout(NativeASRError):
    """A native worker did not finish within its configured deadline."""


class NativeASRProtocolError(NativeASRError):
    """The worker violated the parent-child framing contract."""


class _ReaderEOF:
    pass


class _ReaderFailure:
    def __init__(self, error: BaseException):
        self.error = error


class NativeASRBackend:
    """Own one persistent native ASR worker and its resident model."""

    _DLL_RELATIVE_PATHS = {
        "transcribe_cpp": Path("runtime/native_asr/transcribe/rt_asr_transcribe.dll"),
    }

    def __init__(
        self,
        *,
        engine: str,
        model_path: str | Path,
        threads: int,
        device: str,
        language: str,
        sample_rate: int,
        project_root: str | Path | None = None,
        startup_timeout_s: float = 120.0,
        inference_timeout_s: float = 30.0,
        shutdown_timeout_s: float = 2.0,
        worker_command: Sequence[str] | None = None,
    ):
        engine = str(engine).strip().lower()
        if engine not in self._DLL_RELATIVE_PATHS:
            raise ValueError(f"Unsupported native ASR engine: {engine!r}")
        if str(device).strip().lower() != "cpu":
            raise RuntimeError(
                f"Native ASR engine {engine!r} supports CPU only; requested {device!r}"
            )
        if int(sample_rate) != 16_000:
            raise ValueError(
                f"Native ASR expects unmodified 16 kHz PCM; got {sample_rate} Hz"
            )

        self.engine = engine
        self.model_path = Path(model_path).resolve()
        self.threads = max(1, int(threads))
        self.language = str(language)
        self.sample_rate = int(sample_rate)
        self.project_root = Path(
            project_root or Path(__file__).resolve().parents[2]
        ).resolve()
        self.library_path = (
            self.project_root / self._DLL_RELATIVE_PATHS[engine]
        ).resolve()
        self.startup_timeout_s = max(0.01, float(startup_timeout_s))
        self.inference_timeout_s = max(0.01, float(inference_timeout_s))
        self.shutdown_timeout_s = max(0.01, float(shutdown_timeout_s))

        if not self.model_path.is_file():
            raise FileNotFoundError(f"Native ASR model file is missing: {self.model_path}")
        if not self.library_path.is_file() and worker_command is None:
            raise FileNotFoundError(f"Native ASR runtime DLL is missing: {self.library_path}")

        self._request_lock = threading.Lock()
        self._termination_lock = threading.Lock()
        self._messages: Queue[dict | _ReaderEOF | _ReaderFailure] = Queue(maxsize=4)
        self._stderr_lock = threading.Lock()
        self._stderr_tail: deque[str] = deque(maxlen=96)
        self._process: subprocess.Popen | None = None
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._writer_thread: threading.Thread | None = None
        self._closed = False
        self._request_id = 0

        command = list(worker_command) if worker_command is not None else self._default_command()
        environment = os.environ.copy()
        existing_pythonpath = environment.get("PYTHONPATH", "")
        environment["PYTHONPATH"] = os.pathsep.join(
            item for item in (str(self.project_root), existing_pythonpath) if item
        )
        environment["PYTHONUTF8"] = "1"
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

        try:
            self._process = subprocess.Popen(
                command,
                cwd=self.project_root,
                env=environment,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
                creationflags=creationflags,
            )
            self._stdout_thread = threading.Thread(
                target=self._read_stdout,
                name="native-asr-protocol-reader",
                daemon=True,
            )
            self._stderr_thread = threading.Thread(
                target=self._read_stderr,
                name="native-asr-stderr-reader",
                daemon=True,
            )
            self._stdout_thread.start()
            self._stderr_thread.start()
            ready = self._receive(self.startup_timeout_s, "startup")
            if ready.get("type") != "ready" or ready.get("ok") is not True:
                raise NativeASRError(self._response_error(ready, "worker startup failed"))
            if ready.get("protocol") != 1:
                raise NativeASRProtocolError(
                    f"Unsupported native worker protocol: {ready.get('protocol')!r}"
                )
        except NativeASRTimeout:
            self._closed = True
            self._terminate_process()
            raise
        except BaseException:
            self._closed = True
            self._terminate_process()
            raise

    def _default_command(self) -> list[str]:
        worker = [
            sys.executable,
            "-u",
            "-m",
            "services.stt.native_worker",
            "--engine",
            self.engine,
            "--library",
            str(self.library_path),
            "--model",
            str(self.model_path),
            "--threads",
            str(self.threads),
            "--device",
            "cpu",
            "--language",
            self.language,
        ]
        return worker

    def _read_stdout(self) -> None:
        process = self._process
        stream = process.stdout if process is not None else None
        try:
            if stream is None:
                raise NativeASRError("Native ASR worker has no protocol output pipe")
            while True:
                header = self._read_exact(stream, _RESPONSE_HEADER.size)
                if header is None:
                    self._messages.put(_ReaderEOF())
                    return
                (payload_size,) = _RESPONSE_HEADER.unpack(header)
                if payload_size <= 0 or payload_size > _MAX_RESPONSE_BYTES:
                    raise NativeASRProtocolError(
                        f"Invalid native worker response size: {payload_size}"
                    )
                payload = self._read_exact(stream, payload_size)
                if payload is None:
                    raise NativeASRProtocolError("Native worker ended inside a response frame")
                response = json.loads(payload.decode("utf-8"))
                if not isinstance(response, dict):
                    raise NativeASRProtocolError("Native worker response must be a JSON object")
                self._messages.put(response)
        except BaseException as exc:
            self._messages.put(_ReaderFailure(exc))

    @staticmethod
    def _read_exact(stream, size: int) -> bytes | None:
        chunks: list[bytes] = []
        remaining = size
        while remaining:
            chunk = stream.read(remaining)
            if not chunk:
                return None if not chunks else b"".join(chunks)
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _read_stderr(self) -> None:
        process = self._process
        stream = process.stderr if process is not None else None
        if stream is None:
            return
        while True:
            chunk = stream.read(4096)
            if not chunk:
                return
            decoded = chunk.decode("utf-8", errors="replace")
            with self._stderr_lock:
                self._stderr_tail.append(decoded[-4096:])

    def _stderr_summary(self) -> str:
        with self._stderr_lock:
            text = "".join(self._stderr_tail)
        return text[-12_000:].strip()

    def _receive(self, timeout_s: float, phase: str) -> dict:
        try:
            message = self._messages.get(timeout=timeout_s)
        except Empty as exc:
            raise NativeASRTimeout(
                f"Native ASR worker timed out during {phase} after {timeout_s:.2f}s"
                + self._stderr_suffix()
            ) from exc
        if isinstance(message, _ReaderEOF):
            process_code = self._process.poll() if self._process is not None else None
            raise NativeASRProtocolError(
                f"Native ASR worker exited during {phase} (exit={process_code})"
                + self._stderr_suffix()
            )
        if isinstance(message, _ReaderFailure):
            raise NativeASRProtocolError(
                f"Native ASR protocol failed during {phase}: {message.error}"
                + self._stderr_suffix()
            ) from message.error
        return message

    def _stderr_suffix(self) -> str:
        summary = self._stderr_summary()
        return f"; worker stderr: {summary}" if summary else ""

    @staticmethod
    def _response_error(response: dict, fallback: str) -> str:
        detail = response.get("error") or response.get("message") or fallback
        return str(detail)

    def _write_request(self, metadata: dict, audio: bytes, deadline: float) -> None:
        process = self._process
        if process is None or process.stdin is None:
            raise NativeASRError("Native ASR worker input pipe is unavailable")
        encoded = json.dumps(metadata, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if not encoded or len(encoded) > _MAX_METADATA_BYTES:
            raise NativeASRError(f"Invalid native ASR metadata size: {len(encoded)}")
        frame = _REQUEST_HEADER.pack(len(encoded), len(audio)) + encoded + audio

        write_result: Queue[BaseException | None] = Queue(maxsize=1)
        self._writer_thread = threading.Thread(
            target=self._write_frame,
            args=(process.stdin, frame, write_result),
            name="native-asr-protocol-writer",
            daemon=True,
        )
        self._writer_thread.start()
        try:
            result = write_result.get(timeout=max(0.0, deadline - time.monotonic()))
        except Empty as exc:
            raise NativeASRTimeout(
                "Native ASR worker timed out while writing the request"
            ) from exc
        self._writer_thread.join(timeout=0.1)
        self._writer_thread = None
        if result is not None:
            raise result

    @staticmethod
    def _write_frame(stream, frame: bytes, result: Queue) -> None:
        try:
            view = memoryview(frame)
            while view:
                written = stream.write(view)
                if not written:
                    raise BrokenPipeError("Native ASR worker stopped accepting requests")
                view = view[written:]
            stream.flush()
            result.put(None)
        except BaseException as exc:
            result.put(exc)

    def _exchange(self, metadata: dict, audio: bytes, timeout_s: float, phase: str) -> dict:
        request_id = self._request_id
        self._request_id += 1
        deadline = time.monotonic() + timeout_s
        self._write_request({**metadata, "id": request_id}, audio, deadline)
        response = self._receive(max(0.0, deadline - time.monotonic()), phase)
        if response.get("type") == "fatal" and response.get("ok") is False:
            self._closed = True
            self._terminate_process()
            raise NativeASRError(self._response_error(response, f"Native ASR worker failed during {phase}"))
        if response.get("id") != request_id:
            raise NativeASRProtocolError(
                f"Native ASR response id mismatch: expected {request_id}, got {response.get('id')!r}"
            )
        if response.get("ok") is not True:
            raise NativeASRError(self._response_error(response, f"Native ASR {phase} failed"))
        return response

    def transcribe(self, audio: np.ndarray) -> str:
        with self._request_lock:
            if self._closed:
                raise NativeASRError("Native ASR backend is closed")
            samples = np.asarray(audio, dtype=np.float32)
            if samples.ndim != 1:
                raise ValueError(f"Native ASR expects mono PCM, got shape {samples.shape}")
            if samples.size == 0:
                return ""
            if samples.size > _MAX_AUDIO_SAMPLES:
                raise ValueError(
                    f"Native ASR window exceeds {_MAX_AUDIO_SAMPLES / self.sample_rate:.0f}s limit"
                )
            samples = np.ascontiguousarray(samples, dtype=np.float32)
            if not np.isfinite(samples).all():
                raise ValueError("Native ASR input contains non-finite PCM samples")
            audio_bytes = samples.astype("<f4", copy=False).tobytes()
            try:
                response = self._exchange(
                    {
                        "op": "transcribe",
                        "samples": int(samples.size),
                        "sample_rate": self.sample_rate,
                    },
                    audio_bytes,
                    self.inference_timeout_s,
                    "inference",
                )
            except NativeASRTimeout:
                self._closed = True
                self._terminate_process()
                raise
            except (BrokenPipeError, OSError, NativeASRProtocolError):
                self._closed = True
                self._terminate_process()
                raise
            text = response.get("text")
            if not isinstance(text, str):
                self._closed = True
                self._terminate_process()
                raise NativeASRProtocolError("Native ASR worker returned no text field")
            return text

    def close(self) -> None:
        deadline = time.monotonic() + self.shutdown_timeout_s
        if not self._request_lock.acquire(timeout=self.shutdown_timeout_s):
            self._closed = True
            self._kill_process()
            self._terminate_process(force=True)
            return
        try:
            if self._closed:
                return
            process = self._process
            if process is None or process.poll() is not None:
                self._closed = True
                self._close_pipes()
                return
            try:
                response = self._exchange(
                    {"op": "close"},
                    b"",
                    max(0.0, deadline - time.monotonic()),
                    "shutdown",
                )
                if response.get("type") != "closed":
                    raise NativeASRError("Native ASR worker did not acknowledge shutdown")
                process.wait(timeout=max(0.0, deadline - time.monotonic()))
            except Exception:
                self._kill_process()
                self._terminate_process(force=True)
            finally:
                self._closed = True
                self._close_pipes()
        finally:
            self._request_lock.release()

    def _kill_process(self) -> None:
        process = self._process
        if process is not None and process.poll() is None:
            try:
                process.kill()
            except OSError:
                pass

    def _terminate_process(self, *, force: bool = False) -> None:
        if not self._termination_lock.acquire(blocking=False):
            return
        process = self._process
        try:
            if process is not None and process.poll() is None:
                try:
                    if force:
                        process.kill()
                    else:
                        process.terminate()
                except OSError:
                    pass
                try:
                    process.wait(timeout=0.5 if force else 1.0)
                except subprocess.TimeoutExpired:
                    self._kill_process()
                    try:
                        process.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        pass
            self._close_pipes()
        finally:
            self._termination_lock.release()

    def _close_pipes(self) -> None:
        process = self._process
        if process is None:
            return
        for pipe in (process.stdin, process.stdout, process.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except (OSError, ValueError):
                    pass
        current = threading.current_thread()
        for thread in (self._writer_thread, self._stdout_thread, self._stderr_thread):
            if thread is not None and thread is not current:
                thread.join(timeout=0.5)
        self._writer_thread = None

    def __enter__(self) -> NativeASRBackend:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
