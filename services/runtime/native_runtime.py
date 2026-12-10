"""Verified, on-demand installation of the selected Windows CPU ASR runtime."""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Callable
import urllib.request
import zipfile


RELEASE_PATH = Path(__file__).with_name("native_runtime_release.json")
RUNTIME_DLL = "rt_asr_transcribe.dll"
PROBE_DLL = "cpu_probe/rt_asr_cpu_probe.dll"
INSTALL_MANIFEST = "subwave_runtime.json"
PLATFORM = "windows-x86_64"
SSE2 = 1 << 0
SSE3 = 1 << 8
COMPAT_REQUIRED = SSE2 | SSE3
AVX2_REQUIRED = sum(1 << bit for bit in range(1, 8))
FEATURE_BITS = {name: bit for bit, name in enumerate(("sse2", "sse42", "avx", "avx2", "fma", "f16c", "bmi2", "os_avx", "sse3"))}
REQUIRED_FEATURES = {"avx2": ["sse42", "avx", "avx2", "fma", "f16c", "bmi2", "os_avx"], "compat": ["sse2", "sse3"]}
MAX_ARCHIVE_BYTES = 64 * 1024 * 1024
MAX_EXPANDED_BYTES = 256 * 1024 * 1024
MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_FILES = 512
CHUNK_BYTES = 1024 * 1024
KNOWN_MANUAL_AVX2_SHA256 = "b11e51b5e0430f70e9a15a5ecd277af9d7386adcbd9c7e5d8aa6ee94c904d2eb"
KNOWN_MANUAL_SIDECAR = {
    "sha256": "4f14bd99c9ea38fafeff540734019d8cdd636ddcb7fc746c52823996612ddc75",
    "size_bytes": 94116,
}
_THREAD_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


class NativeRuntimeError(RuntimeError):
    pass


class NativeRuntimeCancelled(NativeRuntimeError):
    pass


def _check_cancel(cancelled: Callable[[], bool] | None) -> None:
    if cancelled is not None and cancelled():
        raise NativeRuntimeCancelled("Native ASR runtime installation was cancelled")


def _emit(callback: Callable[[str], None] | None, message: str) -> None:
    if callback is not None:
        callback(message)


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise NativeRuntimeError(f"Duplicate JSON field: {key!r}")
        result[key] = value
    return result


def _json(data: bytes | str) -> dict:
    value = json.loads(data, object_pairs_hook=_object)
    if not isinstance(value, dict):
        raise NativeRuntimeError("Native runtime metadata must be an object")
    return value


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _is_link(path: Path) -> bool:
    try:
        details = path.lstat()
    except FileNotFoundError:
        return False
    attributes = getattr(details, "st_file_attributes", 0)
    return path.is_symlink() or bool(attributes & 0x400)


def _safe_name(value: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise NativeRuntimeError(f"Unsafe runtime archive path: {value!r}")
    path = PurePosixPath(value)
    if not path.parts or path.is_absolute() or str(path) != value or any(part in {".", ".."} for part in path.parts):
        raise NativeRuntimeError(f"Unsafe runtime archive path: {value!r}")
    reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
    for part in path.parts:
        if part.endswith((".", " ")) or any(ord(char) < 32 or char in '<>"|?*' for char in part):
            raise NativeRuntimeError(f"Unsafe Windows runtime path: {value!r}")
        if part.split(".", 1)[0].upper() in reserved:
            raise NativeRuntimeError(f"Reserved Windows runtime path: {value!r}")
    return path


def _inventory(value: object) -> dict[str, dict]:
    if not isinstance(value, dict) or not value or len(value) > MAX_FILES:
        raise NativeRuntimeError("Invalid native runtime file inventory")
    names = set()
    total = 0
    for name, entry in value.items():
        _safe_name(name)
        if name.casefold() in names:
            raise NativeRuntimeError("Case-colliding native runtime paths")
        names.add(name.casefold())
        if not isinstance(entry, dict):
            raise NativeRuntimeError(f"Invalid runtime file metadata: {name}")
        digest, size = entry.get("sha256"), entry.get("size_bytes")
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise NativeRuntimeError(f"Invalid runtime checksum: {name}")
        if type(size) is not int or not 0 <= size <= MAX_FILE_BYTES:
            raise NativeRuntimeError(f"Invalid runtime file size: {name}")
        total += size
    if total > MAX_EXPANDED_BYTES:
        raise NativeRuntimeError("Native runtime package is too large")
    for name in value:
        if any(str(parent).casefold() in names for parent in PurePosixPath(name).parents if str(parent) != "."):
            raise NativeRuntimeError("Native runtime file and directory paths collide")
    return value


def _matches(path: Path, entry: dict) -> bool:
    return (
        path.is_file() and not _is_link(path)
        and path.stat().st_size == entry["size_bytes"]
        and _sha256(path) == entry["sha256"]
    )


def runtime_files_ready(directory: Path) -> bool:
    """Check installed payload/sidecars without loading code or downloading files."""
    try:
        if _is_link(directory) or _is_link(directory / RUNTIME_DLL) or _is_link(directory / "build_manifest.json") or not (directory / RUNTIME_DLL).is_file():
            return False
        manifest = _json((directory / "build_manifest.json").read_text(encoding="utf-8"))
        artifact_sha = manifest.get("artifact_sha256")
        if artifact_sha is not None and _sha256(directory / RUNTIME_DLL) != artifact_sha:
            return False
        dependency_lists = []
        for value in (manifest, manifest.get("build", {})):
            if not isinstance(value, dict):
                return False
            if "runtime_dependencies" in value:
                dependencies = value["runtime_dependencies"]
                if not isinstance(dependencies, list):
                    return False
                dependency_lists.append(dependencies)
        if not dependency_lists:
            return False
        system = Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32"
        for dependencies in dependency_lists:
            for dependency in dependencies:
                name = dependency.get("name") if isinstance(dependency, dict) else dependency
                if not isinstance(name, str) or len(_safe_name(name).parts) != 1:
                    return False
                path = directory / name
                if not path.is_file():
                    path = system / name
                if not path.is_file() or _is_link(path):
                    return False
                if isinstance(dependency, dict):
                    if "sha256" in dependency and _sha256(path) != dependency["sha256"]:
                        return False
                    if "size_bytes" in dependency and path.stat().st_size != dependency["size_bytes"]:
                        return False
        marker = directory / INSTALL_MANIFEST
        if marker.exists():
            entries = _inventory(_json(marker.read_text(encoding="utf-8"))["files"])
            if not all(_matches(directory / name, entry) for name, entry in entries.items()):
                return False
        return True
    except (OSError, ValueError, KeyError, NativeRuntimeError):
        return False


def _check_platform() -> None:
    if sys.platform != "win32" or struct.calcsize("P") != 8 or platform.machine().lower() not in {"amd64", "x86_64"}:
        raise NativeRuntimeError("Native ASR runtime packages require 64-bit Python on Windows x64")


def _release(path: Path) -> dict:
    release = _json(path.read_text(encoding="utf-8"))
    if any(type(release.get(key)) is not int or release[key] != 1 for key in ("schema_version", "abi_version")) or release.get("platform") != PLATFORM:
        raise NativeRuntimeError("Unsupported native ASR release metadata")
    digest, size = release.get("archive_sha256"), release.get("archive_size_bytes")
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise NativeRuntimeError("Native ASR release checksum is not finalized; a verified runtime bundle is not yet available")
    if type(size) is not int or not 0 < size <= MAX_ARCHIVE_BYTES:
        raise NativeRuntimeError("Invalid native ASR archive size")
    expected_url = f"https://github.com/17slever17/SubWave/releases/download/{release['release_tag']}/{release['archive_name']}"
    if release.get("url") != expected_url or any(len(_safe_name(release[key]).parts) != 1 for key in ("archive_name", "release_tag")):
        raise NativeRuntimeError("Invalid native ASR release URL")
    return release


@contextmanager
def _install_lock(path: Path, cancelled, timeout_s: float):
    with _LOCKS_GUARD:
        lock = _THREAD_LOCKS.setdefault(str(path), threading.Lock())
    deadline = time.monotonic() + timeout_s
    while not lock.acquire(timeout=0.05):
        _check_cancel(cancelled)
        if time.monotonic() >= deadline:
            raise NativeRuntimeError("Timed out waiting for native runtime installation")
    stream = None
    acquired = False
    try:
        if _is_link(path):
            raise NativeRuntimeError("Native runtime lock must not be a link")
        stream = path.open("a+b")
        if stream.tell() == 0:
            stream.write(b"\0")
            stream.flush()
        while True:
            _check_cancel(cancelled)
            try:
                stream.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise NativeRuntimeError("Timed out waiting for native runtime installation")
                time.sleep(0.05)
        yield
    finally:
        if stream is not None:
            if acquired:
                stream.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
            stream.close()
        lock.release()


@contextmanager
def _verified_bundle(path: Path, release: dict, cancelled):
    if path.stat().st_size != release["archive_size_bytes"]:
        raise NativeRuntimeError("Native runtime ZIP size mismatch")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != release["archive_sha256"]:
            raise NativeRuntimeError("Native runtime ZIP checksum mismatch")
        stream.seek(0)
        with zipfile.ZipFile(stream) as archive:
            infos = archive.infolist()
            if len(infos) > MAX_FILES * 2:
                raise NativeRuntimeError("Too many entries in native runtime ZIP")
            files, directories, names = {}, [], set()
            for info in infos:
                if info.orig_filename != info.filename:
                    raise NativeRuntimeError("Invalid native runtime ZIP filename")
                name = info.filename.rstrip("/") if info.is_dir() else info.filename
                _safe_name(name)
                if name.casefold() in names:
                    raise NativeRuntimeError("Duplicate native runtime ZIP paths")
                names.add(name.casefold())
                mode = info.external_attr >> 16
                if stat.S_ISLNK(mode) or stat.S_IFMT(mode) not in {0, stat.S_IFREG, stat.S_IFDIR}:
                    raise NativeRuntimeError("Native runtime ZIP contains a link or special file")
                if info.flag_bits & 1 or info.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}:
                    raise NativeRuntimeError("Unsupported native runtime ZIP encoding")
                if info.is_dir():
                    directories.append(name)
                else:
                    if info.file_size > MAX_FILE_BYTES:
                        raise NativeRuntimeError("Native runtime ZIP entry is too large")
                    files[name] = info
            package_info = files.get("package_manifest.json")
            if package_info is None or package_info.file_size > 1024 * 1024:
                raise NativeRuntimeError("Native runtime ZIP has no valid package manifest")
            manifest = _json(archive.read(package_info))
            if any(type(manifest.get(key)) is not int for key in ("schema_version", "abi_version")):
                raise NativeRuntimeError("Native runtime schema and ABI versions must be integers")
            if any(manifest.get(key) != release[key] for key in ("schema_version", "abi_version", "platform", "upstream_revision")):
                raise NativeRuntimeError("Native runtime package identity does not match release metadata")
            if manifest.get("cpu_probe") != {"path": PROBE_DLL, "abi_version": 1, "feature_bits": FEATURE_BITS}:
                raise NativeRuntimeError("Native runtime CPU probe declarations do not match the package contract")
            if manifest.get("variants") != {variant: {"path": f"variants/{variant}", "required_features": required} for variant, required in REQUIRED_FEATURES.items()}:
                raise NativeRuntimeError("Native runtime CPU variant declarations do not match the package contract")
            inventory = _inventory(manifest.get("files"))
            for name in inventory:
                if not name.startswith(("cpu_probe/", "variants/avx2/", "variants/compat/")) or PurePosixPath(name).name == INSTALL_MANIFEST:
                    raise NativeRuntimeError(f"Unexpected native runtime package path: {name}")
            if set(files) != set(inventory) | {"package_manifest.json"}:
                raise NativeRuntimeError("Native runtime ZIP has unlisted or missing files")
            for directory in directories:
                if not any(name.startswith(directory + "/") for name in inventory):
                    raise NativeRuntimeError("Native runtime ZIP has an unlisted directory")
            for required in (PROBE_DLL, *(f"variants/{variant}/{name}" for variant in ("avx2", "compat") for name in (RUNTIME_DLL, "build_manifest.json"))):
                if required not in inventory:
                    raise NativeRuntimeError(f"Native runtime ZIP is missing {required}")
            for name, entry in inventory.items():
                _check_cancel(cancelled)
                info = files[name]
                if info.file_size != entry["size_bytes"]:
                    raise NativeRuntimeError(f"Native runtime ZIP file size mismatch: {name}")
                with archive.open(info) as source:
                    digest = hashlib.sha256()
                    remaining = entry["size_bytes"]
                    while chunk := source.read(min(CHUNK_BYTES, remaining + 1)):
                        _check_cancel(cancelled)
                        remaining -= len(chunk)
                        if remaining < 0:
                            raise NativeRuntimeError("Native runtime ZIP entry exceeds its declared size")
                        digest.update(chunk)
                    if remaining or digest.hexdigest() != entry["sha256"]:
                        raise NativeRuntimeError(f"Native runtime ZIP file checksum mismatch: {name}")
            _validate_build_manifests(archive, inventory, manifest)
            yield archive, inventory


def _validate_build_manifests(archive: zipfile.ZipFile, inventory: dict, package: dict) -> None:
    for variant in (None, "avx2", "compat"):
        prefix = "cpu_probe/" if variant is None else f"variants/{variant}/"
        artifact = "rt_asr_cpu_probe.dll" if variant is None else RUNTIME_DLL
        name = prefix + "build_manifest.json"
        if name not in inventory:
            raise NativeRuntimeError(f"Missing native runtime build manifest: {name}")
        build = _json(archive.read(name))
        if any(type(build.get(key)) is not int for key in ("schema_version", "abi_version")):
            raise NativeRuntimeError(f"Invalid native runtime build version fields: {name}")
        if any(build.get(key) != value for key, value in {"schema_version": 1, "abi_version": 1, "platform": PLATFORM, "artifact": artifact}.items()):
            raise NativeRuntimeError(f"Invalid native runtime build identity: {name}")
        expected = inventory[prefix + artifact]
        if build.get("artifact_sha256") != expected["sha256"] or build.get("artifact_size_bytes") != expected["size_bytes"]:
            raise NativeRuntimeError(f"Native runtime artifact metadata mismatch: {name}")
        required = ["sse2"] if variant is None else REQUIRED_FEATURES[variant]
        if build.get("required_features") != required:
            raise NativeRuntimeError(f"Native runtime build CPU requirements mismatch: {name}")
        if variant is None:
            if build.get("feature_bits") != FEATURE_BITS or build.get("runtime_dependencies") != []:
                raise NativeRuntimeError("Native CPU probe must be baseline-only with no sidecars")
        elif build.get("cpu_variant") != variant or not isinstance(build.get("upstream"), dict) or build["upstream"].get("revision") != package["upstream_revision"] or build.get("ggml_tree_revision") != package.get("ggml_tree_revision"):
            raise NativeRuntimeError(f"Native runtime build revision or variant mismatch: {name}")
        dependencies = build.get("runtime_dependencies")
        if not isinstance(dependencies, list):
            raise NativeRuntimeError(f"Invalid runtime sidecar declarations: {name}")
        for dependency in dependencies:
            if not isinstance(dependency, dict) or len(_safe_name(dependency.get("name")).parts) != 1:
                raise NativeRuntimeError(f"Invalid runtime sidecar declarations: {name}")
            sidecar = inventory.get(prefix + dependency["name"])
            if sidecar is None or any(dependency.get(key) != sidecar[key] for key in ("sha256", "size_bytes")):
                raise NativeRuntimeError(f"Missing or inconsistent runtime sidecar: {dependency['name']}")
        licenses = build.get("license_files")
        if not isinstance(licenses, list) or not licenses:
            raise NativeRuntimeError(f"Missing runtime license declarations: {name}")
        for license_name in licenses:
            _safe_name(license_name)
            if prefix + license_name not in inventory:
                raise NativeRuntimeError(f"Missing runtime notice: {license_name}")


def _cache_bundle(base: Path, release: dict, callback, cancelled, allow_download: bool) -> Path:
    _check_cancel(cancelled)
    cache = base / ".cache"
    if _is_link(cache):
        raise NativeRuntimeError("Native runtime cache must not be a link")
    cache.mkdir(exist_ok=True)
    destination = cache / f"{release['archive_sha256']}.zip"
    if _is_link(destination):
        raise NativeRuntimeError("Native runtime cached ZIP must not be a link")
    override = os.environ.get("SUBWAVE_NATIVE_ASR_BUNDLE", "")
    bundled = base.parent.parent / "assets" / "native_asr" / release["archive_name"]
    if override:
        source = Path(override)
        if not source.is_absolute() or not source.is_file():
            raise NativeRuntimeError("SUBWAVE_NATIVE_ASR_BUNDLE must name an existing absolute ZIP path")
    elif bundled.exists() or _is_link(bundled):
        if not bundled.is_file() or _is_link(bundled):
            raise NativeRuntimeError("Bundled native runtime ZIP must be a regular file")
        source = bundled
    elif destination.is_file():
        return destination
    else:
        source = None
    if source is not None:
        if source.resolve() == destination.resolve():
            return destination
        input_stream = source.open("rb")
    else:
        if not allow_download:
            raise NativeRuntimeError("The installed runtime's verified ZIP cache is missing. Restore it with SUBWAVE_NATIVE_ASR_BUNDLE")
        if release.get("published") is not True:
            raise NativeRuntimeError(
                f"Native ASR release {release['release_tag']} is not published. "
                "Set SUBWAVE_NATIVE_ASR_BUNDLE to the verified local ZIP for offline installation"
            )
        _emit(callback, "Downloading the native ASR Windows x64 runtime bundle...")
        input_stream = urllib.request.urlopen(release["url"], timeout=30)
    descriptor, temporary_name = tempfile.mkstemp(prefix=".bundle-", suffix=".zip", dir=cache)
    temporary = Path(temporary_name)
    try:
        with input_stream, os.fdopen(descriptor, "wb") as target:
            size = 0
            while chunk := input_stream.read(CHUNK_BYTES):
                _check_cancel(cancelled)
                size += len(chunk)
                if size > release["archive_size_bytes"]:
                    raise NativeRuntimeError("Native runtime ZIP exceeds its declared size")
                target.write(chunk)
            target.flush()
            os.fsync(target.fileno())
        with _verified_bundle(temporary, release, cancelled):
            pass
        temporary.replace(destination)
        return destination
    finally:
        temporary.unlink(missing_ok=True)


def _extract(archive: zipfile.ZipFile, inventory: dict, prefix: str, directory: Path, cancelled) -> dict:
    selected = {}
    for name, entry in inventory.items():
        if not name.startswith(prefix):
            continue
        relative = name[len(prefix):]
        _safe_name(relative)
        target = directory / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(name) as source, target.open("xb") as output:
            while chunk := source.read(CHUNK_BYTES):
                _check_cancel(cancelled)
                output.write(chunk)
        if not _matches(target, entry):
            raise NativeRuntimeError(f"Extracted runtime checksum mismatch: {name}")
        selected[relative] = entry
    return selected


def _probe_features(library: Path, cancelled, callback) -> int:
    _check_cancel(cancelled)
    try:
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--probe", str(library)],
            capture_output=True, timeout=10, check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
        )
        _check_cancel(cancelled)
        if result.returncode == 0:
            response = _json(result.stdout)
            if type(response.get("abi_version")) is not int or response["abi_version"] != 1:
                raise NativeRuntimeError("Native ASR CPU probe ABI mismatch")
            features = response.get("features")
            if type(features) is int and 0 <= features <= (1 << 64) - 1:
                return features | SSE2
    except (OSError, subprocess.TimeoutExpired, ValueError):
        pass
    _check_cancel(cancelled)
    _emit(callback, "CPU feature detection was unavailable; native compatibility support could not be established")
    return SSE2


def _select_variant(requested: str, features: int) -> str:
    avx2 = features & AVX2_REQUIRED == AVX2_REQUIRED
    if requested == "avx2" and not avx2:
        raise NativeRuntimeError("Forced AVX2 runtime requires SSE4.2, AVX, AVX2, FMA, F16C, BMI2 and OS AVX support")
    if requested == "avx2" or requested == "auto" and avx2:
        return "avx2"
    if features & COMPAT_REQUIRED != COMPAT_REQUIRED:
        raise NativeRuntimeError(
            "The compatibility runtime requires verified SSE2 and SSE3 support. "
            "CPU probing did not establish these features; choose a sherpa-onnx model "
            "or use a supported Windows x64 CPU"
        )
    return "compat"


def _managed(directory: Path, release: dict) -> dict | None:
    if _is_link(directory):
        raise NativeRuntimeError("Native runtime directory must not be a link")
    if not directory.exists():
        return None
    if _is_link(directory) or not directory.is_dir():
        raise NativeRuntimeError("Native runtime directory must not be a link or file")
    marker = directory / INSTALL_MANIFEST
    if not marker.exists():
        return None
    if _is_link(marker):
        raise NativeRuntimeError("Native runtime management metadata must not be a link")
    info = _json(marker.read_text(encoding="utf-8"))
    known = {release["archive_sha256"], *release.get("previous_archive_sha256", [])}
    if info.get("installer") != "SubWave" or info.get("schema_version") != 1 or info.get("abi_version") != 1 or info.get("platform") != PLATFORM or info.get("package_sha256") not in known or info.get("variant") not in {"avx2", "compat"}:
        raise NativeRuntimeError("Unrecognized native runtime management metadata; existing runtime was preserved")
    entries = _inventory(info.get("files"))
    actual = set()
    for current, directories, files in os.walk(directory, followlinks=False):
        for name in [*directories, *files]:
            path = Path(current) / name
            if _is_link(path):
                raise NativeRuntimeError("Native runtime contains a link; existing runtime was preserved")
            if name in directories and not any(entry.startswith(path.relative_to(directory).as_posix() + "/") for entry in entries):
                raise NativeRuntimeError("Native runtime contains a custom directory; existing runtime was preserved")
        for name in files:
            actual.add((Path(current) / name).relative_to(directory).as_posix())
    if actual - (set(entries) | {INSTALL_MANIFEST}):
        raise NativeRuntimeError("Native runtime contains custom files; existing runtime was preserved")
    return info


def _remove_owned(directory: Path, base: Path) -> None:
    if directory.parent.resolve() != base.resolve() or _is_link(directory):
        raise NativeRuntimeError("Unsafe native runtime cleanup path")
    shutil.rmtree(directory)


def _publish(stage: Path, destination: Path, backup: Path, cancelled) -> None:
    _check_cancel(cancelled)
    had_previous = destination.exists()
    if had_previous and not any(destination.iterdir()):
        destination.rmdir()
        had_previous = False
    try:
        if had_previous:
            try:
                destination.replace(backup)
            except OSError as exc:
                raise NativeRuntimeError("Cannot replace the native runtime while it is in use; close its ASR session and retry") from exc
        _check_cancel(cancelled)
        stage.replace(destination)
    except BaseException:
        if had_previous and backup.exists() and not destination.exists():
            backup.replace(destination)
        raise


def ensure_native_runtime(
    project_root: str | Path,
    callback: Callable[[str], None] | None = None,
    *,
    cancelled: Callable[[], bool] | None = None,
    release_path: Path = RELEASE_PATH,
    lock_timeout_s: float = 120,
) -> Path:
    """Install only a selected native runtime, preserving unrecognized custom files.

    Sources are the explicit ZIP override, bundled assets/native_asr ZIP, complete
    verified cache, then an explicitly published pinned release. An existing
    custom runtime is never overwritten or silently converted to a managed one.
    """
    _check_platform()
    _check_cancel(cancelled)
    requested = os.environ.get("SUBWAVE_NATIVE_ASR_VARIANT", "auto").strip().lower()
    if requested not in {"auto", "compat", "avx2"}:
        raise NativeRuntimeError("SUBWAVE_NATIVE_ASR_VARIANT must be auto, compat or avx2")
    release = _release(Path(release_path))
    project = Path(project_root).resolve()
    base = project / "runtime" / "native_asr"
    for path in (project / "runtime", base):
        if _is_link(path) or not path.resolve().is_relative_to(project):
            raise NativeRuntimeError("Native runtime installation path must stay inside the project")
    base.mkdir(parents=True, exist_ok=True)
    destination, backup = base / "transcribe", base / ".transcribe-backup"
    with _install_lock(base / ".install.lock", cancelled, lock_timeout_s):
        if backup.exists():
            if _managed(backup, release) is None:
                raise NativeRuntimeError("Unrecognized runtime rollback directory; existing files were preserved")
            if not destination.exists():
                backup.replace(destination)
            elif _managed(destination, release) is not None and runtime_files_ready(destination):
                try:
                    _remove_owned(backup, base)
                except OSError:
                    _emit(callback, "Previous native runtime is still in use; cleanup is deferred")
            else:
                raise NativeRuntimeError("Native runtime recovery requires attention; both runtime directories were preserved")
        managed = _managed(destination, release)
        manual = False
        if destination.exists() and any(destination.iterdir()) and managed is None:
            manual = (
                runtime_files_ready(destination)
                and _sha256(destination / RUNTIME_DLL) == KNOWN_MANUAL_AVX2_SHA256
                and _matches(destination / "libwinpthread-1.dll", KNOWN_MANUAL_SIDECAR)
            )
            if not manual:
                raise NativeRuntimeError(f"An unrecognized custom native runtime exists at {destination}; it was preserved. Move it explicitly before installing a managed bundle")
        current = managed is not None and managed["package_sha256"] == release["archive_sha256"] and runtime_files_ready(destination)
        allow_download = not current or requested != "auto" and managed["variant"] != requested
        bundle = _cache_bundle(base, release, callback, cancelled, allow_download)
        with _verified_bundle(bundle, release, cancelled) as (archive, inventory):
            with tempfile.TemporaryDirectory(prefix=".probe-", dir=base) as probe_temp:
                probe_dir = Path(probe_temp)
                _extract(archive, inventory, "cpu_probe/", probe_dir, cancelled)
                features = _probe_features(probe_dir / "rt_asr_cpu_probe.dll", cancelled, callback)
            variant = _select_variant(requested, features)
            expected_files = {
                name.removeprefix(f"variants/{variant}/"): entry
                for name, entry in inventory.items() if name.startswith(f"variants/{variant}/")
            }
            if manual:
                if variant != "avx2":
                    raise NativeRuntimeError("The preserved manual runtime requires AVX2 features. Move it explicitly before installing the compatible runtime")
                _emit(callback, "Using the verified existing manual AVX2 native ASR runtime")
                return destination / RUNTIME_DLL
            if current and managed["variant"] == variant and managed["files"] == expected_files:
                return destination / RUNTIME_DLL
            if backup.exists():
                raise NativeRuntimeError("A previous native runtime is still in use; close its session before replacing the runtime")
            _emit(callback, f"Installing the native ASR {variant} runtime...")
            with tempfile.TemporaryDirectory(prefix=".runtime-stage-", dir=base) as temporary:
                stage = Path(temporary) / "transcribe"
                stage.mkdir()
                entries = _extract(archive, inventory, f"variants/{variant}/", stage, cancelled)
                info = {
                    "schema_version": 1, "installer": "SubWave", "platform": PLATFORM,
                    "abi_version": 1, "package_sha256": release["archive_sha256"],
                    "upstream_revision": release["upstream_revision"], "variant": variant,
                    "files": entries,
                }
                (stage / INSTALL_MANIFEST).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
                if not runtime_files_ready(stage):
                    raise NativeRuntimeError("Staged native runtime is missing required sidecar files or metadata")
                _publish(stage, destination, backup, cancelled)
            if backup.exists():
                try:
                    _remove_owned(backup, base)
                except OSError:
                    _emit(callback, "Previous native runtime cleanup will be retried at the next session")
            _emit(callback, f"Native ASR {variant} runtime ready")
            return destination / RUNTIME_DLL


def _probe_main(library_path: str) -> int:
    try:
        library = ctypes.CDLL(library_path)
        library.rt_asr_cpu_probe_abi_version.argtypes = []
        library.rt_asr_cpu_probe_abi_version.restype = ctypes.c_int
        abi = library.rt_asr_cpu_probe_abi_version()
        features = 0
        if abi == 1:
            library.rt_asr_cpu_probe_features.argtypes = []
            library.rt_asr_cpu_probe_features.restype = ctypes.c_uint64
            features = library.rt_asr_cpu_probe_features()
        print(json.dumps({"abi_version": abi, "features": features}))
        return 0
    except (OSError, AttributeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--probe":
        raise SystemExit("This module is started automatically for a verified native CPU probe")
    raise SystemExit(_probe_main(sys.argv[2]))
