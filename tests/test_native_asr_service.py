from __future__ import annotations

import asyncio
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from services.stt import service as service_module
from services.stt.native_backend import NativeASRError
from services.stt.service import STTService, TranscriptionResult


class _BackendStub:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.close_calls = 0
        self.audio = None

    def transcribe(self, audio):
        self.audio = audio
        return "  decoded text  "

    def close(self):
        self.close_calls += 1


def _bare_service() -> STTService:
    service = STTService.__new__(STTService)
    service.sherpa_model_id = "native-parakeet-ultra-q8_0"
    service.lang = "es"
    service.sampling_rate = 16_000
    service.sherpa_onnx_provider = "cpu"
    service.sherpa_onnx_num_threads = 4
    service.sherpa_blank_penalty = None
    service._native_backend = None
    return service


def test_native_model_spec_routes_to_cpu_worker(monkeypatch, tmp_path):
    model_path = tmp_path / "models" / "parakeet-ultra-Q8_0.gguf"
    model_path.parent.mkdir()
    model_path.write_bytes(b"model")
    spec = SimpleNamespace(
        model_id="native-parakeet-ultra-q8_0",
        backend="transcribe_cpp",
    )
    created = []

    resolved = {}

    def resolve_model(model_id, language, *, provider):
        resolved.update(model_id=model_id, language=language, provider=provider)
        return spec

    monkeypatch.setattr(service_module, "get_sherpa_model", resolve_model)
    monkeypatch.setattr(service_module, "resolve_runtime_path", lambda _name: model_path.parent)
    monkeypatch.setattr(
        service_module,
        "resolve_model_files",
        lambda _spec, _root: {"model": str(model_path)},
    )

    def create_backend(**kwargs):
        backend = _BackendStub(**kwargs)
        created.append(backend)
        return backend

    monkeypatch.setattr(service_module, "NativeASRBackend", create_backend)
    service = _bare_service()
    service._init_sherpa_onnx_model()

    assert len(created) == 1
    assert created[0].kwargs["engine"] == "transcribe_cpp"
    assert created[0].kwargs["model_path"] == str(model_path)
    assert created[0].kwargs["threads"] == 4
    assert created[0].kwargs["device"] == "cpu"
    assert created[0].kwargs["language"] == "es"
    assert created[0].kwargs["sample_rate"] == 16_000
    assert service._active_asr_backend == "transcribe_cpp"
    assert resolved == {"model_id": service.sherpa_model_id, "language": "es", "provider": "cpu"}


def test_removed_model_selection_fails_without_fallback(monkeypatch):
    monkeypatch.setattr(
        service_module,
        "resolve_runtime_path",
        lambda _name: pytest.fail("Removed model should fail before file resolution"),
    )
    service = _bare_service()
    service.sherpa_model_id = "native-parakeet-redux-packed"

    with pytest.raises(ValueError, match="Unknown ASR model: 'native-parakeet-redux-packed'"):
        service._init_sherpa_onnx_model()
    assert service.sherpa_model_id == "native-parakeet-redux-packed"
    assert service._native_backend is None


def test_removed_backend_spec_is_rejected_before_file_resolution(monkeypatch):
    spec = SimpleNamespace(model_id="removed-engine-model", backend="parakeet_cpp")
    monkeypatch.setattr(service_module, "get_sherpa_model", lambda *_args, **_kwargs: spec)
    monkeypatch.setattr(
        service_module,
        "resolve_runtime_path",
        lambda _name: pytest.fail("Removed backend should fail before file resolution"),
    )

    with pytest.raises(ValueError, match="Unsupported STT backend in model spec: 'parakeet_cpp'"):
        _bare_service()._init_sherpa_onnx_model()


def test_native_backend_uses_model_prompt_language(monkeypatch, tmp_path):
    model_path = tmp_path / "fun-asr.gguf"
    model_path.write_bytes(b"model")
    spec = SimpleNamespace(
        model_id="native-fun-asr-nano-q8_0",
        backend="transcribe_cpp",
        prompt_language="zh",
    )
    created = []
    monkeypatch.setattr(service_module, "get_sherpa_model", lambda *_args, **_kwargs: spec)
    monkeypatch.setattr(service_module, "resolve_runtime_path", lambda _name: tmp_path)
    monkeypatch.setattr(
        service_module,
        "resolve_model_files",
        lambda _spec, _root: {"model": str(model_path)},
    )
    monkeypatch.setattr(
        service_module,
        "NativeASRBackend",
        lambda **kwargs: created.append(_BackendStub(**kwargs)) or created[-1],
    )
    service = _bare_service()
    service.sherpa_model_id = spec.model_id
    service.lang = "yue"

    service._init_sherpa_onnx_model()

    assert created[0].kwargs["language"] == "zh"


def test_native_backend_transcribes_the_exact_window_without_sherpa(monkeypatch):
    service = _bare_service()
    backend = _BackendStub()
    service._native_backend = backend
    service._transcribe_sherpa_onnx = lambda _audio: pytest.fail("Sherpa fallback was used")
    samples = np.array([0.1, -0.2, 0.3], dtype=np.float32)

    result = service._transcribe_selected_backend(samples)

    assert backend.audio is samples
    assert result == TranscriptionResult("decoded text")


def test_sherpa_decode_path_remains_the_default():
    service = _bare_service()
    expected = TranscriptionResult("existing sherpa result")
    service._transcribe_sherpa_onnx = lambda audio: expected
    samples = np.ones(12, dtype=np.float32)

    assert service._transcribe_selected_backend(samples) is expected


def test_closed_native_backend_does_not_fall_back_to_sherpa():
    service = _bare_service()
    service._active_asr_backend = "transcribe_cpp"
    service._transcribe_sherpa_onnx = lambda _audio: pytest.fail("Silent Sherpa fallback")

    with pytest.raises(NativeASRError, match="unavailable or closed"):
        service._transcribe_selected_backend(np.ones(4, dtype=np.float32))


def test_native_cuda_request_fails_without_fallback(monkeypatch, tmp_path):
    spec = SimpleNamespace(model_id="native-parakeet-ultra-q8_0", backend="transcribe_cpp")
    resolved = {}

    def resolve_model(*_args, **kwargs):
        resolved.update(kwargs)
        return spec

    monkeypatch.setattr(service_module, "get_sherpa_model", resolve_model)
    monkeypatch.setattr(
        service_module,
        "resolve_runtime_path",
        lambda _name: pytest.fail("CPU-only check should precede model resolution"),
    )
    monkeypatch.setattr(service_module, "resolve_model_files", lambda *_args: {"model": "model.gguf"})
    monkeypatch.setattr(
        service_module,
        "NativeASRBackend",
        lambda **_kwargs: pytest.fail("CPU-only native backend must not be created for CUDA"),
    )
    service = _bare_service()
    service.sherpa_onnx_provider = "cuda"

    with pytest.raises(RuntimeError, match="CPU only"):
        service._init_sherpa_onnx_model()
    assert resolved == {"provider": "cuda"}


def test_cuda_auto_resolution_keeps_sherpa_provider(monkeypatch, tmp_path):
    spec = SimpleNamespace(
        model_id="sherpa-parakeet-v3",
        architecture="transducer",
        blank_penalty=0.0,
    )
    resolver_calls = []
    recognizer_calls = []
    monkeypatch.setattr(
        service_module,
        "get_sherpa_model",
        lambda model_id, language, *, provider: (
            resolver_calls.append((model_id, language, provider)) or spec
        ),
    )
    monkeypatch.setattr(service_module, "resolve_runtime_path", lambda _name: tmp_path)
    monkeypatch.setattr(service_module, "resolve_model_files", lambda *_args: {"encoder": "e"})
    monkeypatch.setattr(
        service_module,
        "create_recognizer",
        lambda *args, **kwargs: recognizer_calls.append(kwargs) or object(),
    )
    monkeypatch.setitem(sys.modules, "sherpa_onnx", ModuleType("sherpa_onnx"))
    service = _bare_service()
    service.sherpa_model_id = "auto"
    service.sherpa_onnx_provider = "cuda"

    service._init_sherpa_onnx_model()

    assert resolver_calls == [("auto", "es", "cuda")]
    assert recognizer_calls[0]["provider"] == "cuda"


def test_initialization_failure_closes_partially_created_backend(monkeypatch):
    backend = _BackendStub()
    no_denoiser = SimpleNamespace(enabled=False)
    audio_source = SimpleNamespace(native_samplerate=16_000)
    monkeypatch.setattr(service_module, "build_audio_source", lambda _config: audio_source)
    monkeypatch.setattr(service_module, "build_denoiser", lambda *_args: no_denoiser)
    monkeypatch.setattr(
        service_module,
        "build_stt_denoiser",
        lambda *_args, **_kwargs: no_denoiser,
    )
    monkeypatch.setattr(STTService, "_init_endpoint_detectors", lambda _self: None)

    def fail_initialization(service):
        service._native_backend = backend
        raise RuntimeError("initialization failed after backend assignment")

    monkeypatch.setattr(STTService, "_init_sherpa_onnx_model", fail_initialization)
    config = SimpleNamespace(language="es", audio=SimpleNamespace(), stt=SimpleNamespace())

    with pytest.raises(RuntimeError, match="initialization failed"):
        STTService(config)

    assert backend.close_calls == 1


def test_invalid_input_device_closes_native_backend():
    service = _bare_service()
    backend = _BackendStub()
    service._native_backend = backend
    service._closed = False
    service.audio_source = SimpleNamespace(capture_mode="input_device", device_id=None)

    async def consume_stream():
        async for _ in service.stream_utterances():
            pass

    asyncio.run(consume_stream())

    assert backend.close_calls == 1
