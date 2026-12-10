#!/usr/bin/env python3
"""Validate and stage the Windows x64 native ASR archive without publishing it."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import stat
import struct
import sys
import tempfile
import zipfile

if __package__:
    from .build_transcribe_asr import (
        GCC_VERSION, GGML_TREE_REVISION, REQUIRED_FEATURES, TOOLCHAIN_ID, UPSTREAM_REVISION,
    )
else:
    from build_transcribe_asr import (
        GCC_VERSION, GGML_TREE_REVISION, REQUIRED_FEATURES, TOOLCHAIN_ID, UPSTREAM_REVISION,
    )


ARCHIVE_NAME = "subwave-native-asr-windows-x64-v1.zip"
FEATURE_BITS = {name: bit for bit, name in enumerate(
    ["sse2", "sse42", "avx", "avx2", "fma", "f16c", "bmi2", "os_avx", "sse3"])}
RUNTIME_FILES = {
    "rt_asr_transcribe.dll", "libwinpthread-1.dll", "build_manifest.json",
    "LICENSE", "THIRD_PARTY_LICENSES.md",
}
PROBE_FILES = {
    "rt_asr_cpu_probe.dll", "build_manifest.json", "LICENSE", "THIRD_PARTY_LICENSES.md",
}


def digest(contents: bytes) -> str:
    return hashlib.sha256(contents).hexdigest()


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def verify_pe64(contents: bytes, label: str) -> None:
    if len(contents) < 64 or contents[:2] != b"MZ":
        raise ValueError(f"not a PE binary: {label}")
    offset = struct.unpack_from("<I", contents, 0x3c)[0]
    if (offset + 26 > len(contents) or contents[offset:offset + 4] != b"PE\0\0"
            or struct.unpack_from("<H", contents, offset + 4)[0] != 0x8664
            or struct.unpack_from("<H", contents, offset + 24)[0] != 0x20b):
        raise ValueError(f"not a Windows x86-64 PE32+ binary: {label}")


def read_build(directory: Path, variant: str | None) -> tuple[dict, dict[str, bytes]]:
    expected = RUNTIME_FILES if variant is not None else PROBE_FILES
    if (not directory.is_dir() or directory.is_symlink()
            or getattr(directory, "is_junction", lambda: False)()):
        raise ValueError(f"build input must be a plain directory: {directory}")
    children = list(directory.iterdir())
    if {child.name for child in children} != expected:
        raise ValueError(f"unexpected or missing build files in {directory}; require {sorted(expected)}")
    payload = {}
    for path in children:
        if not path.is_file() or path.is_symlink() or path.stat().st_size > 64 * 1024 * 1024:
            raise ValueError(f"invalid build file: {path}")
        payload[path.name] = path.read_bytes()
        if path.suffix.lower() == ".dll":
            verify_pe64(payload[path.name], str(path))
    manifest = json.loads(payload["build_manifest.json"].decode("utf-8"))
    for key, expected_value in (("schema_version", 1), ("abi_version", 1),
                                ("platform", "windows-x86_64")):
        if manifest.get(key) != expected_value:
            raise ValueError(f"invalid {key} in {directory}")
    compiler = manifest.get("compiler", {})
    if compiler.get("version") != GCC_VERSION or compiler.get("distribution") != TOOLCHAIN_ID:
        raise ValueError(f"unrecognized compiler pin in {directory}")
    artifact = "rt_asr_transcribe.dll" if variant is not None else "rt_asr_cpu_probe.dll"
    if (manifest.get("artifact") != artifact
            or manifest.get("artifact_sha256") != digest(payload[artifact])
            or manifest.get("artifact_size_bytes") != len(payload[artifact])):
        raise ValueError(f"artifact does not match its build manifest: {directory}")
    if manifest.get("license_files") != ["LICENSE", "THIRD_PARTY_LICENSES.md"]:
        raise ValueError(f"missing license declarations in {directory}")
    required = REQUIRED_FEATURES[variant] if variant is not None else ["sse2"]
    if manifest.get("required_features") != required:
        raise ValueError(f"unexpected CPU requirements in {directory}")
    if variant is None:
        if manifest.get("runtime_dependencies") != [] or manifest.get("feature_bits") != FEATURE_BITS:
            raise ValueError("CPU probe ABI or dependencies differ from the archive contract")
    else:
        if (manifest.get("cpu_variant") != variant
                or manifest.get("upstream", {}).get("revision") != UPSTREAM_REVISION
                or manifest.get("ggml_tree_revision") != GGML_TREE_REVISION):
            raise ValueError(f"unrecognized upstream or CPU variant in {directory}")
        sidecar = payload["libwinpthread-1.dll"]
        if manifest.get("runtime_dependencies") != [{
            "name": "libwinpthread-1.dll", "sha256": digest(sidecar), "size_bytes": len(sidecar),
        }]:
            raise ValueError(f"sidecar does not match its build manifest: {directory}")
        audit = manifest.get("compile_audit", {})
        if not audit.get("translation_units") or not audit.get("compiler_isa_macros"):
            raise ValueError(f"missing effective compiler ISA audit: {directory}")
    return manifest, payload


def verify_archive(path: Path) -> dict:
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("duplicate archive members")
        manifest = json.loads(archive.read("package_manifest.json"))
        expected_files = {f"variants/{variant}/{name}" for variant in REQUIRED_FEATURES
                          for name in RUNTIME_FILES} | {f"cpu_probe/{name}" for name in PROBE_FILES}
        if (manifest.get("schema_version") != 1 or manifest.get("abi_version") != 1
                or manifest.get("platform") != "windows-x86_64"
                or manifest.get("upstream_revision") != UPSTREAM_REVISION
                or set(manifest["files"]) != expected_files):
            raise ValueError("archive layout or schema differs from the release contract")
        if set(names) != {"package_manifest.json", *expected_files}:
            raise ValueError("archive members do not match the package manifest")
        for name, expected in manifest["files"].items():
            contents = archive.read(name)
            if expected != {"sha256": digest(contents), "size_bytes": len(contents)}:
                raise ValueError(f"archive payload failed integrity check: {name}")
    return manifest


def package(avx2_dir: Path, compat_dir: Path, probe_dir: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise ValueError(f"refusing to overwrite an existing output path: {output_dir}")
    payload: dict[str, bytes] = {}
    variants = {}
    for variant, directory in (("avx2", avx2_dir), ("compat", compat_dir)):
        _, files = read_build(directory, variant)
        prefix = f"variants/{variant}"
        payload.update({f"{prefix}/{name}": contents for name, contents in files.items()})
        variants[variant] = {"path": prefix, "required_features": REQUIRED_FEATURES[variant]}
    _, files = read_build(probe_dir, None)
    payload.update({f"cpu_probe/{name}": contents for name, contents in files.items()})
    manifest = {
        "schema_version": 1, "abi_version": 1, "platform": "windows-x86_64",
        "upstream_revision": UPSTREAM_REVISION, "ggml_tree_revision": GGML_TREE_REVISION,
        "cpu_probe": {"path": "cpu_probe/rt_asr_cpu_probe.dll", "abi_version": 1,
                      "feature_bits": FEATURE_BITS},
        "variants": variants,
        # The manifest itself is protected by the release archive hash; self-hashing is impossible.
        "files": {name: {"sha256": digest(contents), "size_bytes": len(contents)}
                  for name, contents in sorted(payload.items())},
    }
    payload["package_manifest.json"] = json_bytes(manifest)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".native-asr-package-", dir=output_dir.parent) as temporary:
        staged = Path(temporary) / "release"
        staged.mkdir()
        archive_path = staged / ARCHIVE_NAME
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED,
                             compresslevel=9, strict_timestamps=True) as archive:
            for name, contents in sorted(payload.items()):
                info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = (stat.S_IFREG | 0o644) << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(info, contents, compresslevel=9)
        verify_archive(archive_path)
        archive_contents = archive_path.read_bytes()
        metadata = {"schema_version": 1, "archive_name": ARCHIVE_NAME,
                    "sha256": digest(archive_contents), "size_bytes": len(archive_contents),
                    "platform": "windows-x86_64", "abi_version": 1,
                    "upstream_revision": UPSTREAM_REVISION}
        (staged / "SHA256SUMS").write_text(
            f"{metadata['sha256']}  {ARCHIVE_NAME}\n", encoding="ascii")
        (staged / "release_metadata.json").write_bytes(json_bytes(metadata))
        # Same-filesystem directory publication; Windows refuses an existing destination.
        staged.rename(output_dir)
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--avx2-dir", required=True, type=Path)
    parser.add_argument("--compat-dir", required=True, type=Path)
    parser.add_argument("--probe-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    try:
        metadata = package(args.avx2_dir.resolve(), args.compat_dir.resolve(),
                           args.probe_dir.resolve(), args.output_dir.resolve())
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        print(f"package_native_asr: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
