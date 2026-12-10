from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import stat
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock
import zipfile

import pytest

from services.runtime import native_runtime as runtime


REVISION = "4d7c1ccefd39e5a9ea36cca5f8fefc6dcc14b99b"
GGML_REVISION = "a" * 40


def test_final_release_pin_is_valid_and_unpublished():
    release = runtime._release(runtime.RELEASE_PATH)
    assert release["archive_sha256"] == "f3e6a3f271e623297270f68abb0c3b0d2626c613b95b30ccbeecddd7365ce341"
    assert release["archive_size_bytes"] == 5359745
    assert release["upstream_revision"] == REVISION
    assert release["published"] is False
    assert release["previous_archive_sha256"] == ["0104df84daedc711d79bb257f33fce713d6578aca65f2af499486721050cf1ac"]


def entry(payload: bytes) -> dict:
    return {"sha256": hashlib.sha256(payload).hexdigest(), "size_bytes": len(payload)}


def make_bundle(root: Path, mutate=None):
    root.mkdir(parents=True, exist_ok=True)
    payloads = {
        "cpu_probe/rt_asr_cpu_probe.dll": b"baseline probe fixture",
        "cpu_probe/LICENSE": b"probe notice",
    }
    probe_entry = entry(payloads[runtime.PROBE_DLL])
    payloads["cpu_probe/build_manifest.json"] = json.dumps({
        "schema_version": 1, "abi_version": 1, "platform": runtime.PLATFORM,
        "artifact": "rt_asr_cpu_probe.dll", "artifact_sha256": probe_entry["sha256"],
        "artifact_size_bytes": probe_entry["size_bytes"], "required_features": ["sse2"],
        "feature_bits": runtime.FEATURE_BITS, "runtime_dependencies": [], "license_files": ["LICENSE"],
    }).encode()
    for variant in ("avx2", "compat"):
        dll = f"runtime fixture {variant}".encode()
        sidecar = b"pthread fixture"
        payloads.update({
            f"variants/{variant}/{runtime.RUNTIME_DLL}": dll,
            f"variants/{variant}/libwinpthread-1.dll": sidecar,
            f"variants/{variant}/LICENSE": b"upstream notice",
            f"variants/{variant}/build_manifest.json": json.dumps({
                "schema_version": 1, "abi_version": 1, "platform": runtime.PLATFORM,
                "artifact": runtime.RUNTIME_DLL,
                "artifact_sha256": entry(dll)["sha256"],
                "artifact_size_bytes": len(dll), "required_features": runtime.REQUIRED_FEATURES[variant],
                "cpu_variant": variant, "upstream": {"revision": REVISION},
                "ggml_tree_revision": GGML_REVISION,
                "license_files": ["LICENSE"],
                "runtime_dependencies": [{"name": "libwinpthread-1.dll", **entry(sidecar)}],
            }).encode(),
        })
    inventory = {name: entry(payload) for name, payload in payloads.items()}
    manifest = {
        "schema_version": 1, "abi_version": 1, "platform": runtime.PLATFORM,
        "upstream_revision": REVISION, "files": inventory,
        "ggml_tree_revision": GGML_REVISION,
        "cpu_probe": {"path": runtime.PROBE_DLL, "abi_version": 1, "feature_bits": runtime.FEATURE_BITS},
        "variants": {variant: {"path": f"variants/{variant}", "required_features": required} for variant, required in runtime.REQUIRED_FEATURES.items()},
    }
    members = list(payloads.items())
    if mutate:
        mutate(members, manifest)
    archive = root / "bundle.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as output:
        for name, payload in members:
            output.writestr(name, payload)
        output.writestr("package_manifest.json", json.dumps(manifest))
    release = {
        "schema_version": 1, "abi_version": 1, "platform": runtime.PLATFORM,
        "upstream_revision": REVISION, "archive_name": "subwave-native-asr-windows-x64-v1.zip",
        "archive_sha256": runtime._sha256(archive), "archive_size_bytes": archive.stat().st_size,
        "release_tag": "native-asr-v1", "published": False, "previous_archive_sha256": [],
        "url": "https://github.com/17slever17/SubWave/releases/download/native-asr-v1/subwave-native-asr-windows-x64-v1.zip",
    }
    release_path = root / "release.json"
    release_path.write_text(json.dumps(release), encoding="utf-8")
    return SimpleNamespace(archive=archive, release_path=release_path, release=release, payloads=payloads)


@pytest.fixture
def setup_runtime(tmp_path, monkeypatch):
    bundle = make_bundle(tmp_path / "bundle")
    monkeypatch.setenv("SUBWAVE_NATIVE_ASR_BUNDLE", str(bundle.archive))
    monkeypatch.delenv("SUBWAVE_NATIVE_ASR_VARIANT", raising=False)
    monkeypatch.setattr(runtime, "_check_platform", lambda: None)
    probe = Mock(return_value=runtime.COMPAT_REQUIRED | runtime.AVX2_REQUIRED)
    monkeypatch.setattr(runtime, "_probe_features", probe)
    return SimpleNamespace(project=tmp_path / "app", probe=probe, **vars(bundle))


def install(context, **kwargs):
    return runtime.ensure_native_runtime(context.project, release_path=context.release_path, **kwargs)


@pytest.mark.parametrize("features,requested,expected", [
    (511, "auto", "avx2"),
    (511 & ~(1 << 7), "auto", "compat"),
    (runtime.COMPAT_REQUIRED, "auto", "compat"),
    (255, "auto", "avx2"),
    (511, "compat", "compat"),
    (511, "avx2", "avx2"),
])
def test_selects_safe_variant_and_stages_only_selected_payload(setup_runtime, monkeypatch, features, requested, expected):
    context = setup_runtime
    context.probe.return_value = features
    monkeypatch.setenv("SUBWAVE_NATIVE_ASR_VARIANT", requested)
    dll = install(context)
    assert dll.read_bytes() == context.payloads[f"variants/{expected}/{runtime.RUNTIME_DLL}"]
    metadata = json.loads((dll.parent / runtime.INSTALL_MANIFEST).read_text(encoding="utf-8"))
    assert metadata["variant"] == expected
    assert set(path.name for path in dll.parent.iterdir()) == {
        runtime.RUNTIME_DLL, "libwinpthread-1.dll", "build_manifest.json", "LICENSE", runtime.INSTALL_MANIFEST,
    }
    assert runtime.runtime_files_ready(dll.parent)
    assert not list(dll.parent.parent.glob(".probe-*"))
    assert not list(dll.parent.parent.glob(".runtime-stage-*"))
    assert len(list((dll.parent.parent / ".cache").glob("*.zip"))) == 1


@pytest.mark.parametrize("missing_bit", range(1, 8))
def test_forcing_avx2_rejects_each_missing_required_feature(setup_runtime, monkeypatch, missing_bit):
    context = setup_runtime
    context.probe.return_value = 511 & ~(1 << missing_bit)
    monkeypatch.setenv("SUBWAVE_NATIVE_ASR_VARIANT", "avx2")
    with pytest.raises(runtime.NativeRuntimeError, match="Forced AVX2"):
        install(context)
    assert not (context.project / "runtime/native_asr/transcribe").exists()


@pytest.mark.parametrize("target,word_size,machine", [("linux", 8, "x86_64"), ("win32", 4, "AMD64"), ("win32", 8, "ARM64")])
def test_rejects_unsupported_platform_before_binary_or_network(monkeypatch, tmp_path, target, word_size, machine):
    monkeypatch.setattr(runtime.sys, "platform", target)
    monkeypatch.setattr(runtime.struct, "calcsize", lambda _format: word_size)
    monkeypatch.setattr(runtime.platform, "machine", lambda: machine)
    with pytest.raises(runtime.NativeRuntimeError, match="Windows x64"):
        runtime.ensure_native_runtime(tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("unsafe", ["../escape.dll", "/absolute.dll", "C:/escape.dll", "variants/compat/../escape.dll", "variants/compat/CON", "variants/compat/trailing.", "variants\\compat\\evil.dll"])
def test_rejects_unsafe_zip_members_before_probe(setup_runtime, monkeypatch, unsafe):
    context = setup_runtime
    bad = make_bundle(context.archive.parent, lambda members, _manifest: members.append((unsafe, b"bad")))
    with pytest.raises(runtime.NativeRuntimeError):
        install(context)
    context.probe.assert_not_called()
    assert not (context.project / "escape.dll").exists()


@pytest.mark.parametrize("kind", ["symlink", "unlisted", "corrupt_file", "oversize", "case_collision", "file_directory_collision", "wrong_identity", "missing_compat"])
def test_rejects_invalid_inventory_before_probe(setup_runtime, kind):
    context = setup_runtime

    def mutate(members, manifest):
        if kind == "symlink":
            link = zipfile.ZipInfo("variants/compat/link.dll")
            link.create_system = 3
            link.external_attr = (stat.S_IFLNK | 0o777) << 16
            members.append((link, b"../../../outside.dll"))
        elif kind == "unlisted":
            members.append(("variants/compat/unknown.dll", b"unlisted"))
        elif kind == "corrupt_file":
            manifest["files"][runtime.PROBE_DLL]["sha256"] = "0" * 64
        elif kind == "oversize":
            manifest["files"][runtime.PROBE_DLL]["size_bytes"] = runtime.MAX_FILE_BYTES + 1
        elif kind == "case_collision":
            members.append(("CPU_PROBE/RT_ASR_CPU_PROBE.DLL", b"duplicate"))
        elif kind == "file_directory_collision":
            for name in ("variants/compat/file", "variants/compat/file/nested.dll"):
                members.append((name, b"conflict"))
                manifest["files"][name] = entry(b"conflict")
        elif kind == "wrong_identity":
            manifest["abi_version"] = 2
        elif kind == "missing_compat":
            name = f"variants/compat/{runtime.RUNTIME_DLL}"
            members[:] = [(key, payload) for key, payload in members if key != name]
            del manifest["files"][name]

    make_bundle(context.archive.parent, mutate)
    with pytest.raises(runtime.NativeRuntimeError):
        install(context)
    context.probe.assert_not_called()


def test_corrupt_archive_never_runs_cpu_probe(setup_runtime):
    context = setup_runtime
    context.archive.write_bytes(b"x" * context.release["archive_size_bytes"])
    with pytest.raises(runtime.NativeRuntimeError, match="ZIP checksum mismatch"):
        install(context)
    context.probe.assert_not_called()


def test_unknown_custom_runtime_is_preserved_without_probe_or_download(setup_runtime):
    context = setup_runtime
    destination = context.project / "runtime/native_asr/transcribe"
    destination.mkdir(parents=True)
    custom = destination / runtime.RUNTIME_DLL
    custom.write_bytes(b"custom user runtime")
    with pytest.raises(runtime.NativeRuntimeError, match="custom native runtime"):
        install(context)
    assert custom.read_bytes() == b"custom user runtime"
    context.probe.assert_not_called()


def test_known_manual_runtime_is_preserved_only_for_supported_avx2(setup_runtime, monkeypatch):
    context = setup_runtime
    destination = context.project / "runtime/native_asr/transcribe"
    destination.mkdir(parents=True)
    for name, payload in context.payloads.items():
        if name.startswith("variants/avx2/"):
            (destination / name.removeprefix("variants/avx2/")).write_bytes(payload)
    monkeypatch.setattr(runtime, "KNOWN_MANUAL_AVX2_SHA256", runtime._sha256(destination / runtime.RUNTIME_DLL))
    monkeypatch.setattr(runtime, "KNOWN_MANUAL_SIDECAR", entry((destination / "libwinpthread-1.dll").read_bytes()))
    bundled = context.project / "assets/native_asr" / context.release["archive_name"]
    bundled.parent.mkdir(parents=True)
    bundled.write_bytes(context.archive.read_bytes())
    monkeypatch.delenv("SUBWAVE_NATIVE_ASR_BUNDLE")
    assert install(context) == destination / runtime.RUNTIME_DLL
    assert not (destination / runtime.INSTALL_MANIFEST).exists()
    context.probe.return_value = runtime.COMPAT_REQUIRED
    with pytest.raises(runtime.NativeRuntimeError, match="preserved manual runtime requires AVX2"):
        install(context)
    assert not (destination / runtime.INSTALL_MANIFEST).exists()


def test_concurrent_startups_share_complete_install_and_cached_archive(setup_runtime, monkeypatch):
    context = setup_runtime
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(lambda _: install(context), range(4)))
    assert len(set(results)) == 1
    monkeypatch.delenv("SUBWAVE_NATIVE_ASR_BUNDLE")
    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(runtime.urllib.request, "urlopen", lambda *_args, **_kwargs: pytest.fail("Ready runtime downloaded again"))
        assert install(context) == results[0]
    assert runtime.runtime_files_ready(results[0].parent)


def test_missing_managed_sidecar_is_repaired_and_readiness_rechecks_it(setup_runtime):
    context = setup_runtime
    dll = install(context)
    sidecar = dll.parent / "libwinpthread-1.dll"
    sidecar.unlink()
    assert not runtime.runtime_files_ready(dll.parent)
    install(context)
    assert runtime.runtime_files_ready(dll.parent)


def test_custom_files_added_to_managed_runtime_prevent_overwrite(setup_runtime):
    context = setup_runtime
    dll = install(context)
    custom = dll.parent / "custom-notes.txt"
    custom.write_text("user data", encoding="utf-8")
    with pytest.raises(runtime.NativeRuntimeError, match="custom files"):
        install(context)
    assert custom.read_text(encoding="utf-8") == "user data"


@pytest.mark.parametrize("cancel", [False, True])
def test_failed_or_cancelled_publication_rolls_back_complete_previous_runtime(setup_runtime, monkeypatch, cancel):
    context = setup_runtime
    dll = install(context)
    old = {path.name: path.read_bytes() for path in dll.parent.iterdir()}
    monkeypatch.setenv("SUBWAVE_NATIVE_ASR_VARIANT", "compat")
    backup = dll.parent.parent / ".transcribe-backup"
    if cancel:
        with pytest.raises(runtime.NativeRuntimeCancelled):
            install(context, cancelled=backup.exists)
    else:
        replace = Path.replace

        def fail_publish(path, target):
            if path.name == "transcribe" and path.parent.name.startswith(".runtime-stage-"):
                raise OSError("simulated publication failure")
            return replace(path, target)

        monkeypatch.setattr(Path, "replace", fail_publish)
        with pytest.raises(OSError, match="publication failure"):
            install(context)
    assert {path.name: path.read_bytes() for path in dll.parent.iterdir()} == old
    assert not backup.exists()
    assert runtime.runtime_files_ready(dll.parent)


def test_recovers_interrupted_directory_swap_before_reusing_install(setup_runtime):
    context = setup_runtime
    dll = install(context)
    dll.parent.replace(dll.parent.parent / ".transcribe-backup")
    assert install(context) == dll
    assert runtime.runtime_files_ready(dll.parent)


def test_auto_reselects_compatibility_variant_on_changed_cpu_capabilities(setup_runtime):
    context = setup_runtime
    dll = install(context)
    context.probe.return_value = runtime.COMPAT_REQUIRED
    assert install(context) == dll
    assert dll.read_bytes() == context.payloads[f"variants/compat/{runtime.RUNTIME_DLL}"]
    context.probe.return_value = runtime.SSE2
    with pytest.raises(runtime.NativeRuntimeError, match="requires verified SSE2 and SSE3"):
        install(context)
    assert dll.read_bytes() == context.payloads[f"variants/compat/{runtime.RUNTIME_DLL}"]


def test_only_recognized_previous_managed_release_can_be_upgraded(setup_runtime, monkeypatch):
    context = setup_runtime
    dll = install(context)
    old_sha = context.release["archive_sha256"]

    def updated_payload(members, manifest):
        path = f"variants/avx2/{runtime.RUNTIME_DLL}"
        build_path = "variants/avx2/build_manifest.json"
        payload = b"updated verified AVX2 runtime"
        build = json.loads(dict(members)[build_path])
        build["artifact_sha256"] = entry(payload)["sha256"]
        build["artifact_size_bytes"] = len(payload)
        build_data = json.dumps(build).encode()
        replacements = {path: payload, build_path: build_data}
        members[:] = [(name, replacements.get(name, contents)) for name, contents in members]
        manifest["files"].update({name: entry(contents) for name, contents in replacements.items()})

    newer = make_bundle(context.archive.parent / "newer", updated_payload)
    newer.release["previous_archive_sha256"] = [old_sha]
    newer.release_path.write_text(json.dumps(newer.release), encoding="utf-8")
    monkeypatch.setenv("SUBWAVE_NATIVE_ASR_BUNDLE", str(newer.archive))
    runtime.ensure_native_runtime(context.project, release_path=newer.release_path)
    assert dll.read_bytes() == b"updated verified AVX2 runtime"
    marker_path = dll.parent / runtime.INSTALL_MANIFEST
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    marker["package_sha256"] = "0" * 64
    marker_path.write_text(json.dumps(marker), encoding="utf-8")
    with pytest.raises(runtime.NativeRuntimeError, match="Unrecognized native runtime management metadata"):
        runtime.ensure_native_runtime(context.project, release_path=newer.release_path)
    assert dll.read_bytes() == b"updated verified AVX2 runtime"


def test_cancel_before_start_leaves_project_untouched(setup_runtime):
    context = setup_runtime
    with pytest.raises(runtime.NativeRuntimeCancelled):
        install(context, cancelled=lambda: True)
    assert not context.project.exists()


def test_unpublished_release_has_clear_offline_help_and_never_downloads(setup_runtime, monkeypatch):
    context = setup_runtime
    monkeypatch.delenv("SUBWAVE_NATIVE_ASR_BUNDLE")
    download = Mock(side_effect=AssertionError("unpublished release network request"))
    monkeypatch.setattr(runtime.urllib.request, "urlopen", download)
    with pytest.raises(runtime.NativeRuntimeError, match="not published.*SUBWAVE_NATIVE_ASR_BUNDLE"):
        install(context)
    download.assert_not_called()


def test_published_download_verifies_and_caches_archive(setup_runtime, monkeypatch):
    context = setup_runtime
    monkeypatch.delenv("SUBWAVE_NATIVE_ASR_BUNDLE")
    context.release["published"] = True
    context.release_path.write_text(json.dumps(context.release), encoding="utf-8")
    download = Mock(return_value=io.BytesIO(context.archive.read_bytes()))
    monkeypatch.setattr(runtime.urllib.request, "urlopen", download)
    dll = install(context)
    assert runtime.runtime_files_ready(dll.parent)
    assert install(context) == dll
    download.assert_called_once_with(context.release["url"], timeout=30)


def test_cpu_probe_is_a_bounded_subprocess_and_unknown_features_fall_back(monkeypatch):
    run = Mock(return_value=SimpleNamespace(returncode=1, stdout=b"", stderr=b"unavailable"))
    monkeypatch.setattr(runtime.subprocess, "run", run)
    assert runtime._probe_features(Path("verified-probe.dll"), None, None) == runtime.SSE2
    with pytest.raises(runtime.NativeRuntimeError, match="requires verified SSE2 and SSE3"):
        runtime._select_variant("auto", runtime.SSE2)
    assert run.call_args.kwargs["timeout"] == 10
    assert "--probe" in run.call_args.args[0]


@pytest.mark.parametrize("features", [0, runtime.SSE2, runtime.SSE3])
@pytest.mark.parametrize("requested", ["auto", "compat"])
def test_missing_compatibility_features_refuse_install_without_assuming_sse3(setup_runtime, monkeypatch, features, requested):
    context = setup_runtime
    context.probe.return_value = features
    monkeypatch.setenv("SUBWAVE_NATIVE_ASR_VARIANT", requested)
    with pytest.raises(runtime.NativeRuntimeError, match="requires verified SSE2 and SSE3"):
        install(context)
    assert not (context.project / "runtime/native_asr/transcribe").exists()


def test_fresh_project_discovers_bundled_zip_without_override_or_network(setup_runtime, monkeypatch):
    context = setup_runtime
    bundled = context.project / "assets/native_asr" / context.release["archive_name"]
    bundled.parent.mkdir(parents=True)
    bundled.write_bytes(context.archive.read_bytes())
    monkeypatch.delenv("SUBWAVE_NATIVE_ASR_BUNDLE")
    download = Mock(side_effect=AssertionError("bundled install used network"))
    monkeypatch.setattr(runtime.urllib.request, "urlopen", download)
    assert runtime.runtime_files_ready(install(context).parent)
    download.assert_not_called()


def test_modified_bundle_is_rejected_instead_of_using_valid_cache(setup_runtime, monkeypatch):
    context = setup_runtime
    dll = install(context)
    bundled = context.project / "assets/native_asr" / context.release["archive_name"]
    bundled.parent.mkdir(parents=True)
    bundled.write_bytes(b"x" * context.release["archive_size_bytes"])
    monkeypatch.delenv("SUBWAVE_NATIVE_ASR_BUNDLE")
    context.probe.reset_mock()
    with pytest.raises(runtime.NativeRuntimeError, match="ZIP checksum mismatch"):
        install(context)
    context.probe.assert_not_called()
    assert runtime.runtime_files_ready(dll.parent)


def test_explicit_bundle_override_precedes_bundled_asset(setup_runtime):
    context = setup_runtime
    bundled = context.project / "assets/native_asr" / context.release["archive_name"]
    bundled.parent.mkdir(parents=True)
    bundled.write_bytes(b"modified bundled archive")
    assert runtime.runtime_files_ready(install(context).parent)


@pytest.mark.parametrize("defect", ["probe_bits", "variant_features", "missing_sidecar", "build_digest"])
def test_inconsistent_build_contract_is_rejected_before_any_binary_load(setup_runtime, defect):
    context = setup_runtime

    def mutate(members, manifest):
        if defect == "probe_bits":
            manifest["cpu_probe"] = {**manifest["cpu_probe"], "feature_bits": {"sse2": 7}}
        elif defect == "variant_features":
            manifest["variants"]["compat"]["required_features"] = ["avx2"]
        else:
            path = "variants/compat/build_manifest.json"
            build = json.loads(dict(members)[path])
            if defect == "missing_sidecar":
                build["runtime_dependencies"][0]["name"] = "missing.dll"
            else:
                build["artifact_sha256"] = "0" * 64
            payload = json.dumps(build).encode()
            members[:] = [(name, payload if name == path else contents) for name, contents in members]
            manifest["files"][path] = entry(payload)

    make_bundle(context.archive.parent, mutate)
    with pytest.raises(runtime.NativeRuntimeError):
        install(context)
    context.probe.assert_not_called()


def test_cancel_during_cache_copy_removes_partial_zip(setup_runtime):
    context = setup_runtime
    cache = context.project / "runtime/native_asr/.cache"
    with pytest.raises(runtime.NativeRuntimeCancelled):
        install(context, cancelled=lambda: cache.exists() and bool(list(cache.glob(".bundle-*"))))
    assert list(cache.iterdir()) == []
    assert not (context.project / "runtime/native_asr/transcribe").exists()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows process locking contract")
def test_separate_process_holds_installer_lock_and_timeout_preserves_runtime(setup_runtime):
    context = setup_runtime
    base = context.project / "runtime/native_asr"
    base.mkdir(parents=True)
    lock_path, ready = base / ".install.lock", base / "holder-ready"
    script = context.archive.parent / "lock_holder.py"
    script.write_text(
        "import msvcrt, sys\nfrom pathlib import Path\n"
        "with Path(sys.argv[1]).open('a+b') as stream:\n"
        " stream.write(b'0'); stream.flush(); stream.seek(0)\n"
        " msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)\n"
        " Path(sys.argv[2]).write_text('ready', encoding='ascii')\n"
        " sys.stdin.read(1)\n", encoding="ascii",
    )
    process = subprocess.Popen(
        [sys.executable, str(script), str(lock_path), str(ready)], stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        deadline = time.monotonic() + 5
        while not ready.exists() and time.monotonic() < deadline and process.poll() is None:
            time.sleep(0.01)
        assert ready.exists(), "Lock holder did not become ready"
        with pytest.raises(runtime.NativeRuntimeError, match="Timed out waiting"):
            install(context, lock_timeout_s=0.1)
        context.probe.assert_not_called()
    finally:
        process.communicate(b"x", timeout=5)
    assert runtime.runtime_files_ready(install(context).parent)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows junction path contract")
def test_runtime_root_junction_cannot_redirect_installation_outside_project(setup_runtime):
    context = setup_runtime
    outside = context.archive.parent / "outside"
    outside.mkdir()
    sentinel = outside / "keep.txt"
    sentinel.write_text("untouched", encoding="ascii")
    context.project.mkdir()
    script = context.archive.parent / "junction.ps1"
    script.write_text(
        "param([string]$Link, [string]$Target)\n"
        "$ErrorActionPreference = 'Stop'\n"
        "New-Item -ItemType Junction -Path $Link -Target $Target | Out-Null\n",
        encoding="ascii",
    )
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-File", str(script), "-Link", str(context.project / "runtime"), "-Target", str(outside)],
        capture_output=True, timeout=10, check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", errors="replace")
    with pytest.raises(runtime.NativeRuntimeError, match="installation path must stay inside"):
        install(context)
    context.probe.assert_not_called()
    assert list(outside.iterdir()) == [sentinel]
    assert sentinel.read_text(encoding="ascii") == "untouched"
