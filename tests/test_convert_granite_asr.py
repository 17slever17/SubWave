from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "convert_granite_asr.py"
SPEC = importlib.util.spec_from_file_location("convert_granite_asr", SCRIPT)
assert SPEC and SPEC.loader
converter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(converter)


def test_conversion_metadata_is_local_and_catalog_ready(tmp_path: Path) -> None:
    model_dir = tmp_path / "snapshot"
    model_dir.mkdir()
    source = {"filename": "model.safetensors", "size_bytes": 9, "sha256": "a" * 64}
    f32 = tmp_path / converter.F32_FILENAME
    q8 = tmp_path / converter.MODEL_FILENAME
    quantizer = tmp_path / "transcribe-quantize.exe"
    python = tmp_path / "python.exe"
    f32.write_bytes(b"diagnostic-f32")
    q8.write_bytes(b"quantized-q8")
    quantizer.write_bytes(b"quantizer")
    python.write_bytes(b"python")

    record = converter.build_conversion_metadata(
        model_dir, source, f32, q8, quantizer, python, ["python", "converter.py"], ["quantizer"],
        {"field_count": 10, "tensor_count": 5},
    )

    assert record["backend"] == "transcribe_cpp"
    assert record["model_file"] == "native_asr/transcribe/granite-speech-5.0-470m-turboctc-Q8_0.gguf"
    assert record["local_only"] is True
    assert record["download_url"] is None
    assert record["source_model"]["revision"] == converter.MODEL_REVISION
    assert record["conversion"]["output"]["sha256"] == converter.sha256_file(q8)
    assert record["conversion"]["quantization"] == "Q8_0"
    assert record["conversion"]["gguf_validation"]["tensor_count"] == 5


def test_pinned_source_weights_are_verified(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / converter.WEIGHTS_NAME).write_bytes(b"not-the-pinned-checkpoint")

    try:
        converter.validate_source_checkpoint(tmp_path)
    except ValueError as error:
        assert "do not match the pinned checkpoint" in str(error)
    else:
        raise AssertionError("unexpected checkpoint was accepted")


def test_output_publication_is_atomic_and_refuses_existing_destination(tmp_path: Path) -> None:
    staged_model = tmp_path / "staged.gguf"
    model_output = tmp_path / "final.gguf"
    staged_metadata = tmp_path / "staged.json"
    metadata_output = tmp_path / "final.json"
    staged_model.write_bytes(b"gguf")
    staged_metadata.write_text("{}", encoding="utf-8")

    converter.publish_outputs(staged_model, model_output, staged_metadata, metadata_output)

    assert model_output.read_bytes() == b"gguf"
    assert json.loads(metadata_output.read_text(encoding="utf-8")) == {}
    with pytest.raises(FileExistsError):
        converter.publish_outputs(staged_model, model_output, staged_metadata, metadata_output)


def test_existing_metadata_does_not_publish_model(tmp_path: Path) -> None:
    staged_model = tmp_path / "staged.gguf"
    model_output = tmp_path / "final.gguf"
    staged_metadata = tmp_path / "staged.json"
    metadata_output = tmp_path / "final.json"
    staged_model.write_bytes(b"gguf")
    staged_metadata.write_text("{}", encoding="utf-8")
    metadata_output.write_text("existing", encoding="utf-8")

    with pytest.raises(FileExistsError):
        converter.publish_outputs(staged_model, model_output, staged_metadata, metadata_output)

    assert not model_output.exists()


def test_upstream_import_works_directly_and_as_module() -> None:
    revision, ensure_upstream = converter.load_upstream_helpers()
    assert revision == "4d7c1ccefd39e5a9ea36cca5f8fefc6dcc14b99b"
    assert callable(ensure_upstream)
    root = SCRIPT.parents[1]
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import scripts.convert_granite_asr as module; "
            "revision, ensure = module.load_upstream_helpers(); "
            "assert revision == '4d7c1ccefd39e5a9ea36cca5f8fefc6dcc14b99b'; "
            "assert callable(ensure)",
        ],
        cwd=root,
        check=True,
    )
