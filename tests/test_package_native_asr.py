from __future__ import annotations

import json
from pathlib import Path
import struct
import subprocess
import sys
import zipfile

import pytest

from scripts import package_native_asr as pack
from scripts import build_transcribe_asr as build


def pe_binary() -> bytes:
    data = bytearray(256)
    data[:2] = b"MZ"
    struct.pack_into("<I", data, 0x3c, 128)
    data[128:132] = b"PE\0\0"
    struct.pack_into("<H", data, 132, 0x8664)
    struct.pack_into("<H", data, 152, 0x20b)
    return bytes(data)


def fixture_build(directory: Path, variant: str | None) -> Path:
    directory.mkdir()
    artifact = "rt_asr_transcribe.dll" if variant else "rt_asr_cpu_probe.dll"
    contents = pe_binary()
    (directory / artifact).write_bytes(contents)
    (directory / "LICENSE").write_text("MIT fixture\n", encoding="ascii")
    (directory / "THIRD_PARTY_LICENSES.md").write_text("Runtime notices fixture\n", encoding="ascii")
    manifest = {
        "schema_version": 1, "abi_version": 1, "platform": "windows-x86_64",
        "artifact": artifact, "artifact_sha256": pack.digest(contents),
        "artifact_size_bytes": len(contents),
        "compiler": {"version": build.GCC_VERSION, "distribution": build.TOOLCHAIN_ID},
        "license_files": ["LICENSE", "THIRD_PARTY_LICENSES.md"],
        "required_features": build.REQUIRED_FEATURES[variant] if variant else ["sse2"],
        "runtime_dependencies": [],
    }
    if variant:
        (directory / "libwinpthread-1.dll").write_bytes(contents)
        manifest.update({
            "cpu_variant": variant, "upstream": {"revision": build.UPSTREAM_REVISION},
            "ggml_tree_revision": build.GGML_TREE_REVISION,
            "compile_audit": {"translation_units": 1, "compiler_isa_macros": ["__SSE2__"]},
            "runtime_dependencies": [{"name": "libwinpthread-1.dll",
                                      "sha256": pack.digest(contents), "size_bytes": len(contents)}],
        })
    else:
        manifest["feature_bits"] = pack.FEATURE_BITS
    (directory / "build_manifest.json").write_bytes(pack.json_bytes(manifest))
    return directory


@pytest.fixture
def inputs(tmp_path):
    return (fixture_build(tmp_path / "avx2", "avx2"),
            fixture_build(tmp_path / "compat", "compat"),
            fixture_build(tmp_path / "probe", None))


def test_archive_contract_integrity_and_reproducibility(inputs, tmp_path):
    first = pack.package(*inputs, tmp_path / "first")
    second = pack.package(*inputs, tmp_path / "second")
    assert first == second
    archive_path = tmp_path / "first" / pack.ARCHIVE_NAME
    manifest = pack.verify_archive(archive_path)
    assert manifest["variants"]["avx2"]["required_features"] == build.REQUIRED_FEATURES["avx2"]
    assert manifest["variants"]["compat"]["required_features"] == ["sse2", "sse3"]
    assert manifest["cpu_probe"]["feature_bits"] == pack.FEATURE_BITS
    assert len(manifest["files"]) == 14
    with zipfile.ZipFile(archive_path) as archive:
        assert set(archive.namelist()) == {"package_manifest.json", *manifest["files"]}
        assert all(info.date_time == (1980, 1, 1, 0, 0, 0) for info in archive.infolist())
    assert (tmp_path / "first" / "SHA256SUMS").read_text(encoding="ascii") == (
        first["sha256"] + "  " + pack.ARCHIVE_NAME + "\n")


def test_bundled_archive_matches_release_pin_and_fixed_decoder_provenance():
    root = Path(__file__).resolve().parents[1]
    assets = root / "assets/native_asr"
    release = json.loads((root / "services/runtime/native_runtime_release.json").read_text(encoding="utf-8"))
    metadata = json.loads((assets / "release_metadata.json").read_text(encoding="utf-8"))
    archive_path = assets / pack.ARCHIVE_NAME
    digest = pack.digest(archive_path.read_bytes())
    assert release["published"] is False
    assert release["release_tag"] == "native-asr-v1"
    assert digest == release["archive_sha256"] == metadata["sha256"]
    assert archive_path.stat().st_size == release["archive_size_bytes"] == metadata["size_bytes"]
    assert (assets / "SHA256SUMS").read_text(encoding="ascii") == f"{digest}  {pack.ARCHIVE_NAME}\n"
    assert "0104df84daedc711d79bb257f33fce713d6578aca65f2af499486721050cf1ac" in release["previous_archive_sha256"]
    pack.verify_archive(archive_path)
    expected_decoder = {
        "byte_fallback": "hf-tokenizers-per-run-per-byte-replacement",
        "patch_sha256": pack.digest((root / build.TOKENIZER_PATCH).read_bytes().replace(b"\r\n", b"\n")),
        "implementation_sha256": pack.digest((root / "native_asr/sentencepiece_byte_fallback.h").read_bytes().replace(b"\r\n", b"\n")),
    }
    with zipfile.ZipFile(archive_path) as archive:
        for variant in ("avx2", "compat"):
            manifest = json.loads(archive.read(f"variants/{variant}/build_manifest.json"))
            assert manifest["tokenizer_decoder"] == expected_decoder
            assert manifest["required_features"] == build.REQUIRED_FEATURES[variant]
        probe = json.loads(archive.read("cpu_probe/build_manifest.json"))
        # The original probe was built from LF source; Git Windows checkouts use CRLF.
        assert probe["source_sha256"] == pack.digest((root / "native_asr/cpu_probe.cpp").read_bytes().replace(b"\r\n", b"\n"))
        assert probe["required_features"] == ["sse2"]
        assert probe["runtime_dependencies"] == []
        assert probe["feature_bits"] == pack.FEATURE_BITS


@pytest.mark.parametrize("defect", ["unknown_file", "modified_dll", "wrong_variant", "missing_license", "wrong_pe"])
def test_rejects_invalid_payload_without_publishing(inputs, tmp_path, defect):
    compat = inputs[1]
    if defect == "unknown_file":
        (compat / "weights.gguf").write_bytes(b"not distributable")
    elif defect == "modified_dll":
        with (compat / "rt_asr_transcribe.dll").open("ab") as stream:
            stream.write(b"changed")
    elif defect == "wrong_variant":
        path = compat / "build_manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["required_features"] = ["avx2"]
        path.write_bytes(pack.json_bytes(manifest))
    elif defect == "missing_license":
        (compat / "LICENSE").unlink()
    elif defect == "wrong_pe":
        (compat / "rt_asr_transcribe.dll").write_bytes(b"MZ")
    destination = tmp_path / "release"
    with pytest.raises(ValueError):
        pack.package(*inputs, destination)
    assert not destination.exists()


def test_refuses_existing_release_and_preserves_unknown_files(inputs, tmp_path):
    destination = tmp_path / "release"
    destination.mkdir()
    keep = destination / "keep.txt"
    keep.write_text("keep", encoding="ascii")
    with pytest.raises(ValueError, match="refusing to overwrite"):
        pack.package(*inputs, destination)
    assert keep.read_text(encoding="ascii") == "keep"


@pytest.mark.parametrize("args", [["scripts/package_native_asr.py", "--help"],
                                  ["-m", "scripts.package_native_asr", "--help"]])
def test_direct_and_module_cli(args):
    subprocess.run([sys.executable, *args], cwd=Path(__file__).resolve().parents[1],
                   check=True, capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def test_probe_cpuid_and_xgetbv_logic(tmp_path):
    compiler = Path("C:/mingw64/bin/g++.exe")
    if not compiler.is_file():
        pytest.skip("requires the pinned Windows compiler for the tiny probe logic harness")
    source = Path(__file__).resolve().parents[1] / "native_asr/cpu_probe.cpp"
    harness = tmp_path / "probe_logic.cpp"
    harness.write_text(
        '#include "' + source.as_posix() + '"\n'
        'int main() {\n'
        ' using namespace rt_asr_cpu;\n'
        ' const uint32_t xsave = (1u << 26), osxsave = (1u << 27);\n'
        ' if (supports_xgetbv(0) || supports_xgetbv(xsave) || supports_xgetbv(osxsave)) return 1;\n'
        ' if (!supports_xgetbv(xsave | osxsave)) return 2;\n'
        ' if (decode_features(1u << 26, 0, 0, 0) != 1) return 3;\n'
        ' if (decode_features(0, 0, 0, 6) != 0) return 4;\n'
        ' if (decode_features(0, xsave | osxsave, 0, 2) != 0) return 5;\n'
        ' if (decode_features(0, xsave | osxsave, 0, 6) != 128) return 6;\n'
        ' if (decode_features(0, 1, 0, 0) != 256) return 8;\n'
        ' if (decode_features(1u << 26, xsave | osxsave | (1u << 20) | (1u << 28) |\n'
        '     (1u << 12) | (1u << 29), (1u << 5) | (1u << 8), 6) != 255) return 7;\n'
        ' return rt_asr_cpu_probe_abi_version() != 1;\n}\n', encoding="ascii")
    executable = tmp_path / "probe_logic.exe"
    subprocess.run([str(compiler), *build.BASELINE_FLAGS, "-O2", "-static-libgcc", "-static-libstdc++",
                    str(harness), "-o", str(executable)], check=True, capture_output=True,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    subprocess.run([str(executable)], check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
