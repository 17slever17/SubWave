from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from services.runtime import asr_warmup, model_downloads
from services.stt.service import STTService
from services.stt.native_backend import NativeASRTimeout


@pytest.mark.parametrize("backend", ["sherpa", "transcribe_cpp"])
def test_install_marks_only_new_model(tmp_path, backend):
    model_id = "test-model"
    location = tmp_path / ("test-model" if backend == "sherpa" else "native/model.gguf")
    spec = SimpleNamespace(backend=backend, model_id=model_id, label=model_id,
                           model_file="native/model.gguf")
    config = {"sherpa_model_id": model_id}

    def install(*args, **kwargs):
        if backend == "sherpa":
            location.mkdir(parents=True, exist_ok=True)
            (location / "model.onnx").touch()
        else:
            location.parent.mkdir(parents=True, exist_ok=True)
            location.touch()
        return location

    module = "scripts.download_sherpa_models" if backend == "sherpa" else "scripts.download_native_asr_models"
    with patch.object(model_downloads, "MODELS_DIR", tmp_path), \
         patch.object(model_downloads, "get_sherpa_model", return_value=spec), \
         patch(f"{module}.install", side_effect=install), \
         patch("services.runtime.native_runtime.ensure_native_runtime"):
        assert model_downloads.ensure_stt_model(config, "en") == location
        assert asr_warmup.is_pending(location, model_id)
        assert not asr_warmup.is_pending(location, "other-model")
        asr_warmup.clear_pending(location)
        model_downloads.ensure_stt_model(config, "en")
        assert not asr_warmup.is_pending(location, model_id)


@pytest.mark.parametrize("backend", ["sherpa", "transcribe_cpp"])
def test_probe_once_without_output(tmp_path, backend):
    location = tmp_path / "model"
    asr_warmup.mark_pending(location, "id")
    service = STTService.__new__(STTService)
    service.sampling_rate = 16000
    service._native_backend = None if backend == "sherpa" else SimpleNamespace()
    with patch.object(service, "_transcribe_selected_backend", return_value="ignored") as probe:
        service._warmup_if_pending(location, "id")
        service._warmup_if_pending(location, "id")
    probe.assert_called_once()
    samples = probe.call_args.args[0]
    assert samples.dtype == np.float32 and samples.shape == (16000,)
    assert np.isfinite(samples).all() and not samples.any()
    assert not asr_warmup.is_pending(location, "id")


def test_failed_probe_retries_and_closed_native_fails_startup(tmp_path):
    location = tmp_path / "model"
    asr_warmup.mark_pending(location, "id")
    service = STTService.__new__(STTService)
    service.sampling_rate = 16000
    service._native_backend = None
    with patch.object(service, "_transcribe_selected_backend", side_effect=ValueError("probe")):
        service._warmup_if_pending(location, "id")
        assert asr_warmup.is_pending(location, "id")
    service._native_backend = SimpleNamespace()
    with patch.object(service, "_transcribe_selected_backend", side_effect=NativeASRTimeout("timeout")):
        with pytest.raises(NativeASRTimeout):
            service._warmup_if_pending(location, "id")
    assert asr_warmup.is_pending(location, "id")


def test_marker_io_errors_are_nonfatal(tmp_path):
    location = tmp_path / "model"
    with patch.object(Path, "write_text", side_effect=OSError("readonly")):
        asr_warmup.mark_pending(location, "id")
    with patch.object(Path, "read_text", side_effect=OSError("readonly")):
        assert not asr_warmup.is_pending(location, "id")
    with patch.object(Path, "unlink", side_effect=OSError("readonly")):
        asr_warmup.clear_pending(location)


def test_gigaam_receipt_only_verification_does_not_mark(tmp_path):
    location = tmp_path / model_downloads.GIGAAM_V4_ID
    location.mkdir()
    for name in model_downloads.GIGAAM_V4_FILES:
        (location / name).write_bytes(b"existing")
    spec = SimpleNamespace(backend="sherpa", model_id=model_downloads.GIGAAM_V4_ID,
                           label="gigaam", is_installed=lambda root: False)
    with patch.object(model_downloads, "MODELS_DIR", tmp_path), \
         patch.object(model_downloads, "get_sherpa_model", return_value=spec), \
         patch("scripts.download_sherpa_models.install", return_value=location):
        model_downloads.ensure_stt_model({}, "ru")
    assert not asr_warmup.is_pending(location, spec.model_id)
