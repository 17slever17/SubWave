import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.benchmark_japanese_asr import cpu_delta, load_inputs, native_backend_class, summarize, validate_args


def fixture_files(tmp_path, dtype=np.float32):
    pcm = np.zeros(32000, dtype=dtype)
    npz = tmp_path / "inputs.npz"
    np.savez(npz, ja=pcm, short=np.zeros(16000, dtype=np.float32))
    row = {"array_key": "ja", "language": "ja", "duration_s": 2, "sample_count": 32000,
           "sample_rate": 16000, "input_pcm_sha256": hashlib.sha256(pcm.tobytes()).hexdigest()}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"sample_rate": 16000, "windows": [row, {**row, "array_key": "short", "duration_s": 1}]}), encoding="utf-8")
    return npz, manifest


def test_same_pcm_and_duration_filter(tmp_path):
    npz, manifest = fixture_files(tmp_path)
    rows, arrays, selection = load_inputs(npz, manifest)
    assert len(rows) == 1 and selection == {"all_ja_count": 2, "eligible_count": 1}
    assert arrays["ja"].dtype == np.float32 and not arrays["ja"].flags.writeable
    assert hashlib.sha256(arrays["ja"].tobytes()).hexdigest() == rows[0]["input_pcm_sha256"]


def test_reject_float64_instead_of_silently_converting(tmp_path):
    with pytest.raises(ValueError, match="mono float32"):
        load_inputs(*fixture_files(tmp_path, np.float64))


def test_reject_wrong_pcm_hash(tmp_path):
    npz, manifest = fixture_files(tmp_path)
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["windows"][0]["input_pcm_sha256"] = "bad"
    manifest.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_inputs(npz, manifest)


def test_weighted_rtf_is_not_mean_of_clip_rtfs():
    stats = summarize([{"array_key": "a", "wall_s": 1, "text": "ok"},
                       {"array_key": "b", "wall_s": 1, "text": ""}], {"a": 2, "b": 8})
    assert stats["corpus_weighted_rtf"] == 0.2
    assert stats["corpus_weighted_rtfx"] == 5
    assert stats["blank_calls"] == 1
    assert stats["median_wall_s"] == stats["p95_wall_s"] == 1


def test_external_cpu_subtracts_benchmark_processes():
    assert cpu_delta({"total": 100, "busy": 50, "process": 10},
                     {"total": 300, "busy": 150, "process": 70}) == {
                         "system_busy_pct": 50, "external_busy_pct": 20}


def test_incomplete_child_accounting_does_not_claim_external_cpu():
    assert cpu_delta({"total": 100, "busy": 50, "process": 10},
                     {"total": 300, "busy": 150, "process": 70}, process_tree_complete=False) == {
                         "system_busy_pct": 50, "external_busy_pct": None}


@pytest.mark.parametrize("override", [{"threads": 0}, {"warmups": 2}, {"passes": 3}, {"passes": 0}, {"limit": -1}, {"quiet_wait_s": 0}])
def test_bad_arguments(tmp_path, override):
    args = argparse.Namespace(threads=4, warmups=3, passes=4, limit=0, quiet_threshold=10, quiet_wait_s=3)
    vars(args).update(override)
    with pytest.raises(ValueError):
        validate_args(args)


def test_refuse_existing_output(tmp_path):
    npz, manifest = fixture_files(tmp_path)
    args = argparse.Namespace(threads=4, warmups=3, passes=4, limit=0, quiet_threshold=10, quiet_wait_s=3,
                              project_root=tmp_path, inputs_npz=npz, inputs_manifest=manifest, output_dir=tmp_path)
    with pytest.raises(FileExistsError):
        validate_args(args)


def test_staged_library_inherits_production_behavior_and_changes_only_path(tmp_path):
    class ProductionBackend:
        _DLL_RELATIVE_PATHS = {"transcribe_cpp": "runtime/default.dll"}

        def __init__(self, root):
            self.library_path = (root / self._DLL_RELATIVE_PATHS["transcribe_cpp"]).resolve()

    library = tmp_path / "staged" / "rt_asr_transcribe.dll"
    subclass = native_backend_class(ProductionBackend, "transcribe_cpp", library)
    assert subclass.__init__ is ProductionBackend.__init__
    assert subclass(tmp_path / "unchanged-primary-root").library_path == library.resolve()
    assert ProductionBackend._DLL_RELATIVE_PATHS == {"transcribe_cpp": "runtime/default.dll"}
    assert native_backend_class(ProductionBackend, "transcribe_cpp", None) is ProductionBackend


def test_missing_override_rejected_without_creating_output(tmp_path):
    npz, manifest = fixture_files(tmp_path)
    output = tmp_path / "out"
    args = argparse.Namespace(threads=4, warmups=3, passes=4, limit=0, quiet_threshold=10, quiet_wait_s=3,
                              project_root=tmp_path, inputs_npz=npz, inputs_manifest=manifest, output_dir=output,
                              native_library=tmp_path / "missing.dll")
    with pytest.raises(ValueError, match="Staged native DLL"):
        validate_args(args)
    assert not output.exists()
