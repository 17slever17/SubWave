from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest

from scripts import download_sherpa_models as downloads
from services.stt.models import SHERPA_MODELS


RETIRED = (
    "sherpa-onnx-orukeet-v0.1.0-int8",
    "sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-1120ms-2026-06-11",
    "sherpa-onnx-nemo-fast-conformer-ctc-es-1424-int8",
    "sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01",
)
PROJECT = Path(__file__).resolve().parents[1]


def test_download_choices_match_all_active_and_hidden_sherpa_specs():
    assert set(downloads.ALL_MODEL_IDS) == {
        spec.model_id for spec in SHERPA_MODELS if spec.backend == "sherpa"
    }
    assert not set(RETIRED).intersection(downloads.ALL_MODEL_IDS)
    assert not hasattr(downloads, "install_orukeet")
    assert not hasattr(downloads, "install_nemotron")


@pytest.mark.parametrize("model_id", RETIRED)
def test_retired_model_install_is_rejected_without_touching_old_weights(tmp_path, monkeypatch, model_id):
    monkeypatch.setattr(downloads, "MODELS_DIR", tmp_path)
    weights = tmp_path / model_id / "model.onnx"
    weights.parent.mkdir()
    weights.write_bytes(b"existing user weights")
    download = Mock()
    monkeypatch.setattr(downloads, "_download", download)
    with pytest.raises(ValueError, match="Unknown Sherpa ASR model"):
        downloads.install(model_id)
    download.assert_not_called()
    assert weights.read_bytes() == b"existing user weights"
    assert list(tmp_path.rglob("*")) == [weights.parent, weights]


@pytest.mark.parametrize("model_id", RETIRED)
def test_cli_rejects_retired_choices_before_downloading(model_id):
    result = subprocess.run(
        [sys.executable, "-X", "utf8", "-m", "scripts.download_sherpa_models", model_id],
        cwd=PROJECT, capture_output=True, text=True, encoding="utf-8", timeout=15,
    )
    assert result.returncode == 2
    assert "invalid choice" in result.stderr
    assert "[download]" not in result.stdout


def test_legacy_cuda_default_downloads_still_skip_installed_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(downloads, "MODELS_DIR", tmp_path)
    download = Mock()
    monkeypatch.setattr(downloads, "_download", download)
    for spec in SHERPA_MODELS:
        if spec.backend != "sherpa" or spec.model_id == downloads.GIGAAM_V4_ID:
            continue
        destination = tmp_path / spec.model_id
        destination.mkdir()
        for filename in downloads.PARAKEET_ULTRA_FILES:
            (destination / filename).write_bytes(b"installed")
        assert downloads.install(spec.model_id) == destination
    download.assert_not_called()


def test_supported_archive_download_route_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(downloads, "MODELS_DIR", tmp_path)
    model_id = "sherpa-onnx-zipformer-vi-30M-int8-2026-02-09"
    destination = tmp_path / model_id
    download = Mock()
    extract = Mock()
    monkeypatch.setattr(downloads, "_download", download)
    monkeypatch.setattr(downloads, "_safe_extract", extract)
    assert downloads.install(model_id) == destination
    archive = tmp_path / f"{model_id}.tar.bz2"
    download.assert_called_once_with(
        f"{downloads.RELEASE_BASE}/{archive.name}", archive,
        callback=None, label=f"STT {model_id}",
    )
    extract.assert_called_once_with(archive, destination)
