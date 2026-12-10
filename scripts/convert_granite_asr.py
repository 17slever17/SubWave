#!/usr/bin/env python3
"""Convert the pinned local Granite Turbo CTC snapshot to a Q8_0 GGUF.

Prepare the pinned converter environment separately; this project environment
intentionally does not install Torch. The selected Python must provide the
converter's Torch, torchaudio, Transformers, safetensors, and gguf dependencies.
The command validates the local checkpoint, converts F32, quantizes to Q8_0,
parses the staged GGUF, and only then publishes the model and provenance file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


MODEL_REPO = "ibm-granite/granite-speech-5.0-470m-turboctc"
MODEL_REVISION = "1dd23f46f6d4e6eae2531982ba2e33220086dd97"
WEIGHTS_NAME = "model.safetensors"
WEIGHTS_SIZE = 946311576
WEIGHTS_SHA256 = "5b569c3744c42a9172ac976881539926b66176d03fbaaa3c51b5d2960067f6fc"
MODEL_FILENAME = "granite-speech-5.0-470m-turboctc-Q8_0.gguf"
F32_FILENAME = "granite-speech-5.0-470m-turboctc-F32.gguf"
LANGUAGES = ["en", "fr", "de", "es", "pt", "it", "ja"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_upstream_helpers() -> tuple[str, Any]:
    if __package__:
        from .build_transcribe_asr import UPSTREAM_REVISION, ensure_upstream
    else:
        script_dir = str(Path(__file__).resolve().parent)
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        from build_transcribe_asr import UPSTREAM_REVISION, ensure_upstream
    return UPSTREAM_REVISION, ensure_upstream


def inspect_gguf(path: Path, python_executable: Path) -> dict[str, int]:
    code = (
        "import json,sys; from gguf import GGUFReader; "
        "reader=GGUFReader(sys.argv[1], 'r'); "
        "print(json.dumps({'field_count':len(reader.fields),'tensor_count':len(reader.tensors)}))"
    )
    result = subprocess.run(
        [str(python_executable), "-X", "utf8", "-c", code, str(path)],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    validation = json.loads(result.stdout.strip())
    if validation["field_count"] <= 0 or validation["tensor_count"] <= 0:
        raise ValueError(f"Staged GGUF has no fields or tensors: {path}")
    return validation


def publish_outputs(staged_model: Path, model_output: Path, staged_metadata: Path, metadata_output: Path) -> None:
    if model_output.exists() or metadata_output.exists():
        raise FileExistsError("Refusing to overwrite an existing model or conversion manifest")
    os.replace(staged_model, model_output)
    try:
        os.replace(staged_metadata, metadata_output)
    except Exception:
        model_output.unlink(missing_ok=True)
        raise


def validate_source_checkpoint(model_dir: Path) -> dict[str, Any]:
    weights = model_dir / WEIGHTS_NAME
    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(f"Missing Granite config: {model_dir / 'config.json'}")
    if not weights.is_file():
        raise FileNotFoundError(f"Missing pinned Granite weights: {weights}")
    size = weights.stat().st_size
    checksum = sha256_file(weights)
    if size != WEIGHTS_SIZE or checksum != WEIGHTS_SHA256:
        raise ValueError(
            "Local Granite weights do not match the pinned checkpoint: "
            f"size={size}, sha256={checksum}"
        )
    return {"filename": WEIGHTS_NAME, "size_bytes": size, "sha256": checksum}


def build_conversion_metadata(
    model_dir: Path,
    source_weights: dict[str, Any],
    f32_path: Path,
    q8_path: Path,
    quantizer: Path,
    python_executable: Path,
    converter_command: list[str],
    quantizer_command: list[str],
    gguf_validation: dict[str, int],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "canonical_name": "Granite Speech 5.0 470M Turbo CTC (local conversion)",
        "backend": "transcribe_cpp",
        "model_file": f"native_asr/transcribe/{MODEL_FILENAME}",
        "local_only": True,
        "download_url": None,
        "languages": LANGUAGES,
        "license": {
            "name": "Apache-2.0",
            "url": f"https://huggingface.co/{MODEL_REPO}",
        },
        "source_model": {
            "repo": MODEL_REPO,
            "revision": MODEL_REVISION,
            "url": f"https://huggingface.co/{MODEL_REPO}/commit/{MODEL_REVISION}",
            "local_dir": str(model_dir.resolve()),
            "weights": source_weights,
        },
        "conversion": {
            "converter": "transcribe.cpp scripts/convert-granite5_ctc.py",
            "converter_revision": "4d7c1ccefd39e5a9ea36cca5f8fefc6dcc14b99b",
            "converter_patch": "native_asr/patches/granite5_ctc_multilingual.patch",
            "f32": {
                "filename": F32_FILENAME,
                "size_bytes": f32_path.stat().st_size,
                "sha256": sha256_file(f32_path),
            },
            "quantization": "Q8_0",
            "quantizer": str(quantizer.resolve()),
            "python_executable": str(python_executable.resolve()),
            "converter_command": converter_command,
            "quantizer_command": quantizer_command,
            "gguf_validation": gguf_validation,
            "output": {
                "filename": MODEL_FILENAME,
                "size_bytes": q8_path.stat().st_size,
                "sha256": sha256_file(q8_path),
            },
        },
    }


def run(command: list[str]) -> None:
    print("+ " + subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--transcribe-source-dir", type=Path, required=True)
    parser.add_argument("--quantizer", type=Path, required=True)
    parser.add_argument("--python-executable", type=Path, default=Path(sys.executable))
    parser.add_argument("--metadata-output", type=Path)
    parser.add_argument("--keep-f32", action="store_true")
    args = parser.parse_args(argv)

    model_dir = args.model_dir.resolve()
    output_dir = args.output_dir.resolve()
    upstream_dir = args.transcribe_source_dir.resolve()
    quantizer = args.quantizer.resolve()
    python_executable = args.python_executable.resolve()
    q8_path = output_dir / MODEL_FILENAME
    f32_destination = output_dir / F32_FILENAME
    metadata_path = (args.metadata_output or output_dir / "granite-speech-5.0-470m-turboctc.conversion.json").resolve()
    if metadata_path in (q8_path.resolve(), f32_destination.resolve()):
        raise ValueError("Conversion metadata path must not collide with a model output")
    if q8_path.exists() or (args.keep_f32 and f32_destination.exists()):
        raise FileExistsError(f"Refusing to overwrite an existing Granite output in {output_dir}")
    if metadata_path.exists():
        raise FileExistsError(f"Refusing to overwrite conversion metadata: {metadata_path}")
    if not quantizer.is_file():
        raise FileNotFoundError(f"Quantizer not found: {quantizer}")
    if not python_executable.is_file():
        raise FileNotFoundError(f"Python executable not found: {python_executable}")

    source_weights = validate_source_checkpoint(model_dir)
    upstream_revision, ensure_upstream = load_upstream_helpers()

    git = shutil.which("git")
    if not git:
        raise FileNotFoundError("git is required to verify and patch the pinned converter source")
    ensure_upstream(upstream_dir, git)
    converter = upstream_dir / "scripts" / "convert-granite5_ctc.py"
    if not converter.is_file():
        raise FileNotFoundError(f"Pinned patched converter not found: {converter}")

    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="granite-convert-", dir=output_dir) as temporary:
        temporary_dir = Path(temporary)
        f32_path = temporary_dir / F32_FILENAME
        staged_q8_path = temporary_dir / MODEL_FILENAME
        converter_command = [
            str(python_executable),
            "-X",
            "utf8",
            str(converter),
            str(model_dir),
            "--repo-id",
            MODEL_REPO,
            "--outdir",
            str(temporary_dir),
            "--reference-dtype",
            "f32",
        ]
        run(converter_command)
        if not f32_path.is_file():
            raise FileNotFoundError(f"Converter did not emit expected F32 file: {f32_path}")
        quantizer_command = [str(quantizer), str(f32_path), str(staged_q8_path), "--quant", "Q8_0"]
        run(quantizer_command)
        if not staged_q8_path.is_file() or staged_q8_path.stat().st_size < 1024:
            raise ValueError(f"Quantizer did not emit a plausible Q8_0 GGUF: {staged_q8_path}")
        gguf_validation = inspect_gguf(staged_q8_path, python_executable)
        if args.keep_f32:
            shutil.copy2(f32_path, f32_destination)
            metadata_f32_path = f32_destination
        else:
            metadata_f32_path = f32_path
        metadata = build_conversion_metadata(
            model_dir,
            source_weights,
            metadata_f32_path,
            staged_q8_path,
            quantizer,
            python_executable,
            converter_command,
            quantizer_command,
            gguf_validation,
        )
        metadata["conversion"]["converter_revision"] = upstream_revision
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, staged_metadata_name = tempfile.mkstemp(
            prefix=f".{metadata_path.name}.", suffix=".tmp", dir=metadata_path.parent
        )
        staged_metadata = Path(staged_metadata_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
                stream.write(json.dumps(metadata, ensure_ascii=True, indent=2) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            publish_outputs(staged_q8_path, q8_path, staged_metadata, metadata_path)
        finally:
            staged_metadata.unlink(missing_ok=True)
        print(f"Wrote {q8_path} sha256={metadata['conversion']['output']['sha256']}")
        print(f"Wrote {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
