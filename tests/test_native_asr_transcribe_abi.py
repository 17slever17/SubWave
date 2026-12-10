from __future__ import annotations

import ctypes
import os
from pathlib import Path
import wave

import pytest


ROOT = Path(__file__).resolve().parents[1]


def load_bridge():
    dll = Path(os.environ.get(
        "RT_ASR_TRANSCRIBE_DLL",
        ROOT / "runtime/native_asr/transcribe/rt_asr_transcribe.dll",
    ))
    if not dll.is_file():
        pytest.skip("native transcribe.cpp DLL has not been built")
    bridge = ctypes.CDLL(str(dll))
    bridge.rt_asr_abi_version.argtypes = []
    bridge.rt_asr_abi_version.restype = ctypes.c_int
    bridge.rt_asr_engine_version.argtypes = []
    bridge.rt_asr_engine_version.restype = ctypes.c_char_p
    bridge.rt_asr_create.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_char),
        ctypes.c_size_t,
    ]
    bridge.rt_asr_create.restype = ctypes.c_void_p
    bridge.rt_asr_transcribe.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_char),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_char),
        ctypes.c_size_t,
    ]
    bridge.rt_asr_transcribe.restype = ctypes.c_int
    bridge.rt_asr_free.argtypes = [ctypes.c_void_p]
    bridge.rt_asr_free.restype = None
    return bridge


def test_abi_and_engine_version():
    bridge = load_bridge()
    assert bridge.rt_asr_abi_version() == 1
    version = bridge.rt_asr_engine_version().decode("ascii")
    assert "transcribe.cpp-4d7c1ccefd39e5a9ea36cca5f8fefc6dcc14b99b" in version
    assert version.endswith("rt_asr-abi-1")


def test_rejects_non_cpu_devices_before_model_load():
    bridge = load_bridge()
    err = ctypes.create_string_buffer(256)
    ctx = bridge.rt_asr_create(b"missing.gguf", 4, b"cuda", None, err, len(err))
    assert not ctx
    assert b"only explicit device='cpu'" in err.value


def test_model_load_error_is_reported():
    bridge = load_bridge()
    err = ctypes.create_string_buffer(256)
    ctx = bridge.rt_asr_create(b"missing.gguf", 4, b"cpu", None, err, len(err))
    assert not ctx
    assert err.value


def test_real_model_transcription_is_repeatable_and_never_truncated():
    model = os.environ.get("RT_ASR_TEST_MODEL")
    audio = os.environ.get("RT_ASR_TEST_AUDIO")
    if not model or not audio:
        pytest.skip("set RT_ASR_TEST_MODEL and RT_ASR_TEST_AUDIO for model-backed checks")

    with wave.open(audio, "rb") as wav:
        assert wav.getframerate() == 16000 and wav.getnchannels() == 1 and wav.getsampwidth() == 2
        samples = wav.readframes(wav.getnframes())
    pcm_i16 = (ctypes.c_int16 * (len(samples) // 2)).from_buffer_copy(samples)
    pcm = (ctypes.c_float * len(pcm_i16))(*(sample / 32768.0 for sample in pcm_i16))

    bridge = load_bridge()
    err = ctypes.create_string_buffer(1024)
    ctx = bridge.rt_asr_create(os.fsencode(model), 4, b"cpu", b"en", err, len(err))
    assert ctx, err.value.decode("utf-8", errors="replace")
    try:
        outputs = []
        for _ in range(2):
            out = ctypes.create_string_buffer(8192)
            status = bridge.rt_asr_transcribe(ctx, pcm, len(pcm), out, len(out), err, len(err))
            assert status == 0, err.value.decode("utf-8", errors="replace")
            outputs.append(out.value)
        assert outputs[0]
        assert outputs[0] == outputs[1]

        small = ctypes.create_string_buffer(1)
        status = bridge.rt_asr_transcribe(ctx, pcm, len(pcm), small, len(small), err, len(err))
        assert status == 2
        assert small.value == b""
        assert b"need" in err.value
    finally:
        bridge.rt_asr_free(ctx)


def test_funasr_renamed_model_keeps_safe_context_and_accepts_11s(tmp_path):
    model = os.environ.get("RT_ASR_FUNASR_TEST_MODEL")
    audio = os.environ.get("RT_ASR_FUNASR_TEST_AUDIO")
    if not model or not audio:
        pytest.skip("set RT_ASR_FUNASR_TEST_MODEL and RT_ASR_FUNASR_TEST_AUDIO")

    model_path = Path(model)
    alias = tmp_path / "renamed-custom-funasr.gguf"
    try:
        alias.hardlink_to(model_path)
    except OSError as exc:
        pytest.skip(f"cannot create same-volume model hardlink: {exc}")

    with wave.open(audio, "rb") as wav:
        assert wav.getframerate() == 16000 and wav.getnchannels() == 1 and wav.getsampwidth() == 2
        assert 10.0 <= wav.getnframes() / wav.getframerate() <= 11.0
        samples = wav.readframes(wav.getnframes())
    pcm_i16 = (ctypes.c_int16 * (len(samples) // 2)).from_buffer_copy(samples)
    pcm = (ctypes.c_float * len(pcm_i16))(*(sample / 32768.0 for sample in pcm_i16))

    bridge = load_bridge()
    err = ctypes.create_string_buffer(1024)
    ctx = bridge.rt_asr_create(os.fsencode(alias), 4, b"cpu", b"zh", err, len(err))
    assert ctx, err.value.decode("utf-8", errors="replace")
    try:
        out = ctypes.create_string_buffer(8192)
        status = bridge.rt_asr_transcribe(ctx, pcm, len(pcm), out, len(out), err, len(err))
        assert status == 0, err.value.decode("utf-8", errors="replace")
        assert b"truncated" not in err.value.lower()
    finally:
        bridge.rt_asr_free(ctx)
