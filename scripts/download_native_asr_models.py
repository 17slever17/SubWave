from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_parallel_download():
    from scripts.download_parallel import download

    return download


parallel_download = _load_parallel_download()


MODELS_DIR = PROJECT_ROOT / "models"
MANIFEST_PATH = PROJECT_ROOT / "services" / "stt" / "native_models.json"
ProgressCallback = Callable[[str], None]
CHUNK_SIZE = 1024 * 1024


def _emit(callback: ProgressCallback | None, message: str) -> None:
    if callback:
        callback(message)
    else:
        print(message, flush=True)


def _load_manifest(path: Path) -> dict[str, dict[str, object]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1 or not isinstance(data.get("models"), dict):
        raise ValueError(f"Unsupported native ASR manifest: {path}")
    return data["models"]


def _destination(models_root: Path, model_file: str) -> Path:
    relative = Path(model_file)
    if not model_file or relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe native ASR model path: {model_file!r}")
    root = models_root.resolve()
    destination = (root / relative).resolve()
    if not destination.is_relative_to(root):
        raise ValueError(f"Native ASR model path escapes models root: {model_file!r}")
    return destination


def _digest(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK_SIZE):
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def _verify(path: Path, entry: dict[str, object]) -> None:
    expected_size = entry.get("size_bytes")
    expected_sha = entry.get("sha256")
    if not isinstance(expected_size, int) or expected_size <= 0:
        raise ValueError("Native ASR manifest is missing a positive size_bytes value")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        raise ValueError("Native ASR manifest is missing a SHA-256 value")
    actual_size, actual_sha = _digest(path)
    if actual_size != expected_size or actual_sha.casefold() != expected_sha.casefold():
        raise ValueError(
            f"Native ASR model verification failed for {path.name}: "
            f"expected {expected_size} bytes / {expected_sha}, "
            f"got {actual_size} bytes / {actual_sha}"
        )


def _copy_atomically(source: Path, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".part", dir=destination.parent
    )
    temporary = Path(temp_name)
    try:
        with os.fdopen(descriptor, "wb") as output, source.open("rb") as input_file:
            shutil.copyfileobj(input_file, output, length=CHUNK_SIZE)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def _download_atomically(
    url: str,
    destination: Path,
    entry: dict[str, object],
    callback: ProgressCallback | None,
) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.download")
    expected_size = entry.get("size_bytes")
    if not isinstance(expected_size, int) or expected_size <= 0:
        raise ValueError("Native ASR manifest is missing a positive size_bytes value")
    try:
        parallel_download(
            url,
            temporary,
            expected_size,
            connections=8,
            label=f"Native ASR {destination.name}",
            callback=callback,
        )
        _verify(temporary, entry)
        os.replace(temporary, destination)
    except ValueError:
        temporary.unlink(missing_ok=True)
        temporary.with_name(f"{temporary.name}.assembling").unlink(missing_ok=True)
        for part in destination.parent.glob(f"{temporary.name}.part*"):
            part.unlink(missing_ok=True)
        raise
    return destination


def install(
    model_id: str,
    source_path: str | Path | None = None,
    callback: ProgressCallback | None = None,
    models_root: Path = MODELS_DIR,
    manifest_path: Path = MANIFEST_PATH,
) -> Path:
    models = _load_manifest(manifest_path)
    try:
        entry = models[model_id]
    except KeyError as exc:
        raise ValueError(f"Native ASR model is not in the download manifest: {model_id}") from exc
    model_file = entry.get("model_file")
    if not isinstance(model_file, str):
        raise ValueError(f"Native ASR manifest has no model_file for {model_id}")
    destination = _destination(models_root, model_file)

    if source_path is not None:
        source = Path(source_path).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Local native ASR model file was not found: {source}")
        if source.resolve() == destination.resolve():
            if entry.get("downloadable") is False:
                with source.open("rb") as stream:
                    if stream.read(4) != b"GGUF":
                        raise ValueError(f"Local model is not a GGUF file: {source}")
            else:
                _verify(source, entry)
            return source
        if destination.exists():
            raise FileExistsError(
                f"Refusing to replace an existing native ASR model: {destination}"
            )
        if entry.get("downloadable") is False:
            with source.open("rb") as stream:
                if stream.read(4) != b"GGUF":
                    raise ValueError(f"Local model is not a GGUF file: {source}")
        else:
            _verify(source, entry)
        _emit(callback, f"Installing local native ASR model from {source}...")
        result = _copy_atomically(source, destination)
        _emit(callback, f"Native ASR model ready: {result}")
        return result

    if destination.is_file():
        if entry.get("downloadable") is False:
            with destination.open("rb") as stream:
                if stream.read(4) != b"GGUF":
                    raise ValueError(f"Local model is not a GGUF file: {destination}")
            return destination
        _verify(destination, entry)
        return destination

    url = entry.get("url")
    if not isinstance(url, str) or not url.startswith("https://"):
        help_text = str(entry.get("help_text") or "")
        raise FileNotFoundError(
            f"No hosted download is available for {model_id}. "
            f"Place a compatible local model at {destination} or install one with "
            f"--source <path>. {help_text}".strip()
        )
    _emit(callback, f"Downloading native ASR model: {model_id}...")
    result = _download_atomically(url, destination, entry, callback)
    _emit(callback, f"Native ASR model ready: {result}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Install one native ASR model on demand")
    parser.add_argument("model_id")
    parser.add_argument("--source", help="Install a local compatible model file")
    args = parser.parse_args()
    install(args.model_id, source_path=args.source)


if __name__ == "__main__":
    main()
