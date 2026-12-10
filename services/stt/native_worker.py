from __future__ import annotations

import argparse
import ctypes
import json
import os
import struct
import sys
import traceback

import numpy as np


ABI_VERSION = 1
_REQUEST_HEADER = struct.Struct("<II")
_RESPONSE_HEADER = struct.Struct("<I")
_MAX_METADATA_BYTES = 64 * 1024
_MAX_AUDIO_BYTES = 16_000 * 60 * 4
_MAX_SAMPLES = 16_000 * 60
_MAX_TEXT_BYTES = 1024 * 1024
_DLL_DIRECTORY_HANDLES = []


class NativeWorkerError(RuntimeError):
    pass


def _redirect_native_stdout():
    protocol_fd = os.dup(sys.stdout.fileno())
    protocol = os.fdopen(protocol_fd, "wb", buffering=0)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr

    if os.name == "nt":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetStdHandle.argtypes = [ctypes.c_ulong]
        kernel32.GetStdHandle.restype = ctypes.c_void_p
        kernel32.SetStdHandle.argtypes = [ctypes.c_ulong, ctypes.c_void_p]
        kernel32.SetStdHandle.restype = ctypes.c_int
        stderr_handle = kernel32.GetStdHandle(ctypes.c_ulong(-12).value)
        if stderr_handle and not kernel32.SetStdHandle(ctypes.c_ulong(-11).value, stderr_handle):
            raise OSError(ctypes.get_last_error(), "SetStdHandle(STD_OUTPUT_HANDLE) failed")
    return protocol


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


def _write_response(stream, response: dict) -> None:
    payload = json.dumps(response, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(payload) > _MAX_TEXT_BYTES:
        raise NativeWorkerError("Native worker response exceeds protocol limit")
    stream.write(_RESPONSE_HEADER.pack(len(payload)))
    stream.write(payload)
    stream.flush()


def load_native_api(library_path: str):
    library_file = os.path.abspath(library_path)
    if hasattr(os, "add_dll_directory"):
        _DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(os.path.dirname(library_file)))
    library = ctypes.CDLL(library_file)

    abi_version = library.rt_asr_abi_version
    abi_version.argtypes = []
    abi_version.restype = ctypes.c_int
    actual_abi = abi_version()
    if actual_abi != ABI_VERSION:
        raise NativeWorkerError(
            f"Native ASR ABI mismatch: worker requires {ABI_VERSION}, DLL reports {actual_abi}"
        )

    engine_version = library.rt_asr_engine_version
    engine_version.argtypes = []
    engine_version.restype = ctypes.c_char_p

    create = library.rt_asr_create
    create.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_char),
        ctypes.c_size_t,
    ]
    create.restype = ctypes.c_void_p

    transcribe = library.rt_asr_transcribe
    transcribe.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_char),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_char),
        ctypes.c_size_t,
    ]
    transcribe.restype = ctypes.c_int

    free = library.rt_asr_free
    free.argtypes = [ctypes.c_void_p]
    free.restype = None
    return library, engine_version, create, transcribe, free


def _decode_c_string(value: bytes | None, label: str) -> str:
    if value is None:
        raise NativeWorkerError(f"Native ASR DLL returned a null {label}")
    try:
        return value.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise NativeWorkerError(f"Native ASR DLL returned invalid UTF-8 {label}") from exc


def serve(arguments, protocol_out) -> int:
    context = None
    free = None
    try:
        library, engine_version_fn, create, transcribe, free = load_native_api(
            arguments.library
        )
        if arguments.device != "cpu":
            raise NativeWorkerError("Native ASR worker supports CPU only")

        error_buffer = ctypes.create_string_buffer(4096)
        context = create(
            os.fsencode(arguments.model),
            arguments.threads,
            arguments.device.encode("ascii"),
            arguments.language.encode("utf-8"),
            error_buffer,
            len(error_buffer),
        )
        if not context:
            detail = error_buffer.value.decode("utf-8", errors="replace").strip()
            raise NativeWorkerError(detail or "rt_asr_create returned a null context")

        engine_version = _decode_c_string(engine_version_fn(), "engine version")
        _write_response(
            protocol_out,
            {"type": "ready", "ok": True, "protocol": 1, "engine_version": engine_version},
        )

        while True:
            header = _read_exact(sys.stdin.buffer, _REQUEST_HEADER.size)
            if header is None:
                break
            if len(header) != _REQUEST_HEADER.size:
                raise NativeWorkerError("Truncated native ASR request header")
            metadata_size, audio_size = _REQUEST_HEADER.unpack(header)
            if metadata_size <= 0 or metadata_size > _MAX_METADATA_BYTES:
                raise NativeWorkerError(f"Invalid request metadata size: {metadata_size}")
            if audio_size > _MAX_AUDIO_BYTES:
                raise NativeWorkerError(f"Audio request exceeds limit: {audio_size} bytes")
            metadata_bytes = _read_exact(sys.stdin.buffer, metadata_size)
            if metadata_bytes is None or len(metadata_bytes) != metadata_size:
                raise NativeWorkerError("Truncated native ASR request metadata")
            metadata = json.loads(metadata_bytes.decode("utf-8"))
            if not isinstance(metadata, dict) or not isinstance(metadata.get("id"), int):
                raise NativeWorkerError("Native ASR request requires an integer id")

            operation = metadata.get("op")
            if operation == "close":
                if audio_size:
                    raise NativeWorkerError("Close request must not include PCM")
                _write_response(
                    protocol_out,
                    {"type": "closed", "ok": True, "id": metadata["id"]},
                )
                return 0
            if operation != "transcribe":
                _write_response(
                    protocol_out,
                    {
                        "type": "result",
                        "ok": False,
                        "id": metadata["id"],
                        "error": f"Unsupported operation: {operation!r}",
                    },
                )
                continue

            sample_count = metadata.get("samples")
            sample_rate = metadata.get("sample_rate")
            if not isinstance(sample_count, int) or sample_count <= 0 or sample_count > _MAX_SAMPLES:
                raise NativeWorkerError(f"Invalid PCM sample count: {sample_count!r}")
            if sample_rate != 16_000 or audio_size != sample_count * 4:
                raise NativeWorkerError("PCM sample rate or byte count does not match the ABI contract")
            audio_bytes = _read_exact(sys.stdin.buffer, audio_size)
            if audio_bytes is None or len(audio_bytes) != audio_size:
                raise NativeWorkerError("Truncated native ASR PCM payload")
            samples = np.frombuffer(audio_bytes, dtype="<f4")
            if not np.isfinite(samples).all():
                raise NativeWorkerError("Native ASR PCM contains non-finite values")

            pcm_pointer = samples.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            output_buffer = ctypes.create_string_buffer(_MAX_TEXT_BYTES)
            error_buffer = ctypes.create_string_buffer(4096)
            status = transcribe(
                context,
                pcm_pointer,
                sample_count,
                output_buffer,
                len(output_buffer),
                error_buffer,
                len(error_buffer),
            )
            if status != 0:
                detail = error_buffer.value.decode("utf-8", errors="replace").strip()
                _write_response(
                    protocol_out,
                    {
                        "type": "result",
                        "ok": False,
                        "id": metadata["id"],
                        "error": detail or f"rt_asr_transcribe failed with status {status}",
                    },
                )
                continue
            if b"\0" not in output_buffer.raw:
                raise NativeWorkerError("Native ASR output was not NUL terminated")
            text = _decode_c_string(output_buffer.value, "transcription")
            _write_response(
                protocol_out,
                {"type": "result", "ok": True, "id": metadata["id"], "text": text},
            )
        return 0
    except BaseException as exc:
        try:
            _write_response(
                protocol_out,
                {"type": "fatal", "ok": False, "error": str(exc)},
            )
        except BaseException:
            traceback.print_exc(file=sys.stderr)
        return 1
    finally:
        if context:
            try:
                free(context)
            except BaseException:
                traceback.print_exc(file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True)
    parser.add_argument("--library", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--threads", required=True, type=int)
    parser.add_argument("--device", required=True)
    parser.add_argument("--language", required=True)
    arguments = parser.parse_args()

    protocol_out = _redirect_native_stdout()
    if arguments.engine != "transcribe_cpp":
        _write_response(
            protocol_out,
            {"type": "startup_error", "ok": False, "error": f"Unknown engine {arguments.engine!r}"},
        )
        return 2
    return serve(arguments, protocol_out)


if __name__ == "__main__":
    raise SystemExit(main())
