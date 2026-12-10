"""Compare current production Japanese ASR service boundaries, without preprocessing.

Run with the application's explicit Python environment. Inputs must be a cached
NPZ plus fixed_inputs_manifest.json; this tool never downloads or resamples audio.
Each ABBA block is a fresh process; Granite uses the production persistent child.
"""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import time

PARAKEET = "sherpa-onnx-nemo-parakeet-tdt_ctc-0.6b-ja-35000-int8"
GRANITE = "native-granite-turboctc-q8_0"
BLOCKS = ("parakeet", "granite", "granite", "parakeet")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def load_inputs(npz_path: Path, manifest_path: Path, limit: int = 0, seed: int = 20261024):
    import numpy as np

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("sample_rate") != 16000:
        raise ValueError("Manifest must specify 16000 Hz")
    candidates = [w for w in manifest["windows"] if w["language"] == "ja"]
    rows = [w for w in candidates if 2 <= w["duration_s"] <= 10]
    if limit and len(rows) > limit:
        selected = set(random.Random(seed).sample(range(len(rows)), limit))
        rows = [w for i, w in enumerate(rows) if i in selected]
    if not rows:
        raise ValueError("No Japanese windows between 2 and 10 seconds")
    arrays = {}
    with np.load(npz_path, allow_pickle=False) as archive:
        for row in rows:
            key = row["array_key"]
            if key in arrays:
                raise ValueError(f"Duplicate input key: {key}")
            pcm = archive[key]
            if pcm.dtype != np.dtype("float32") or pcm.ndim != 1:
                raise ValueError(f"{key}: expected mono float32, not {pcm.dtype}/{pcm.shape}")
            if not np.isfinite(pcm).all() or len(pcm) != row["sample_count"]:
                raise ValueError(f"{key}: invalid samples or count")
            if row.get("sample_rate") != 16000 or abs(len(pcm) / 16000 - row["duration_s"]) > 1e-7:
                raise ValueError(f"{key}: inconsistent sample rate/duration")
            if hashlib.sha256(pcm.tobytes()).hexdigest() != row["input_pcm_sha256"]:
                raise ValueError(f"{key}: PCM hash mismatch")
            pcm = np.ascontiguousarray(pcm)
            pcm.flags.writeable = False
            arrays[key] = pcm
    return rows, arrays, {"all_ja_count": len(candidates), "eligible_count": sum(2 <= w["duration_s"] <= 10 for w in candidates)}


def cpu_snapshot(pids=()):
    """Windows cumulative 100ns counters; kernel time includes idle time."""
    if os.name != "nt":
        return None
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    pointer = ctypes.POINTER(ctypes.c_uint64)
    kernel.GetSystemTimes.argtypes = [pointer, pointer, pointer]
    kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.GetProcessTimes.argtypes = [ctypes.c_void_p, pointer, pointer, pointer, pointer]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    idle, kt, ut = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint64()
    if not kernel.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kt), ctypes.byref(ut)):
        raise ctypes.WinError(ctypes.get_last_error())
    process = 0
    for pid in pids:
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            values = [ctypes.c_uint64() for _ in range(4)]
            if not kernel.GetProcessTimes(handle, *(ctypes.byref(v) for v in values)):
                raise ctypes.WinError(ctypes.get_last_error())
            process += values[2].value + values[3].value
        finally:
            kernel.CloseHandle(handle)
    return {"total": kt.value + ut.value, "busy": kt.value + ut.value - idle.value, "process": process}


def cpu_delta(before, after, *, process_tree_complete=True):
    if before is None or after is None:
        return {"system_busy_pct": None, "external_busy_pct": None}
    total = after["total"] - before["total"]
    if total <= 0:
        raise ValueError("CPU counter did not advance")
    busy = after["busy"] - before["busy"]
    own = after["process"] - before["process"]
    return {"system_busy_pct": 100 * busy / total,
            "external_busy_pct": max(0, 100 * (busy - own) / total) if process_tree_complete else None}


def wait_for_quiet(threshold: float, max_wait_s: float):
    samples = []
    deadline = time.monotonic() + max_wait_s
    while True:
        before = cpu_snapshot()
        time.sleep(1)
        sample = cpu_delta(before, cpu_snapshot())["system_busy_pct"]
        samples.append(sample)
        if sample is None:
            return {"samples_pct": samples, "quiet": False, "reason": "Windows counters unavailable"}
        if len(samples) >= 3 and all(x <= threshold for x in samples[-3:]):
            return {"samples_pct": samples, "quiet": True}
        if time.monotonic() >= deadline:
            return {"samples_pct": samples, "quiet": False, "reason": "quiet wait expired; no processes killed"}


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def native_backend_class(base, engine: str, library: Path | None):
    """Override only class path data, inheriting all production behavior."""
    if library is None:
        return base

    class LibraryOverrideBackend(base):
        _DLL_RELATIVE_PATHS = {**base._DLL_RELATIVE_PATHS, engine: str(library.resolve())}

    return LibraryOverrideBackend


def run_worker(config: dict):
    import numpy as np

    root = Path(config["project_root"])
    sys.path.insert(0, str(root))
    from services.stt.models import create_recognizer, get_sherpa_model, resolve_model_files
    from services.stt.native_backend import NativeASRBackend
    from services.stt.service import STTService

    raw_responses = []
    native_class = NativeASRBackend
    if config.get("trace_native_responses", False):
        class CapturingBackend(NativeASRBackend):
            def _receive(self, timeout_s, phase):
                response = super()._receive(timeout_s, phase)
                raw_responses.append({"phase": phase, "response": response})
                return response
        native_class = CapturingBackend

    rows, arrays, _ = load_inputs(Path(config["inputs_npz"]), Path(config["inputs_manifest"]), config["limit"], config["seed"])
    model_id = PARAKEET if config["model"] == "parakeet" else GRANITE
    spec = get_sherpa_model(model_id, "ja", "cpu")
    files = resolve_model_files(spec, root / "models")
    metadata = {"model_id": model_id, "backend": spec.backend, "architecture": spec.architecture,
                "threads": config["threads"], "provider": "cpu", "language": "ja",
                "pcm_dtype": "float32", "sample_rate": 16000,
                "model_files": {k: {"path": v, "sha256": sha256(Path(v)), "size_bytes": Path(v).stat().st_size} for k, v in files.items()},
                "python": sys.version, "numpy": np.__version__,
                "standalone_python_onnxruntime": package_version("onnxruntime"),
                "boundary": "STTService._transcribe_selected_backend (includes clean_text; native includes IPC)"}
    service = STTService.__new__(STTService)
    service._native_backend = None
    service._active_asr_backend = spec.backend
    service._sherpa_online = False
    service.sampling_rate = 16000
    native = None
    override = Path(config["native_library"]) if config.get("native_library") else None
    if spec.backend != "sherpa" and override is not None:
        native_class = native_backend_class(native_class, spec.backend, override)
    load_start = time.perf_counter()
    if spec.backend == "sherpa":
        service._sherpa_recognizer = create_recognizer(spec, files, provider="cpu", num_threads=config["threads"], sample_rate=16000)
    else:
        native = native_class(engine=spec.backend, model_path=files["model"], threads=config["threads"], device="cpu", language="ja", sample_rate=16000, project_root=root)
        service._native_backend = native
    metadata["backend_load_s"] = time.perf_counter() - load_start
    if native:
        library = native.library_path
        metadata["production_default_library_path"] = str((root / NativeASRBackend._DLL_RELATIVE_PATHS[spec.backend]).resolve())
        metadata["library_override"] = override is not None
        metadata["runtime_origin"] = "staged fixed runtime, not installed primary DLL" if override else "currently installed primary runtime"
        metadata["library"] = {"path": str(library), "sha256": sha256(library)}
        sidecar = library.parent / "libwinpthread-1.dll"
        metadata["pthread_sha256"] = sha256(sidecar) if sidecar.exists() else None
        metadata["worker_command"] = native._default_command()
    else:
        import sherpa_onnx
        metadata["sherpa_onnx"] = {"version": sherpa_onnx.__version__, "git_sha1": sherpa_onnx.git_sha1,
                                  "git_date": sherpa_onnx.git_date, "embedded_onnxruntime_version": sherpa_onnx.onnxruntime_version,
                                  "recognizer_config": str(service._sherpa_recognizer.config)}
        # These setters were verified against session.cc at this installed SHA.
        # Do not infer hidden ORT options for a different sherpa build.
        metadata["sherpa_onnx"]["session_options"] = {
            "intra_op_num_threads": config["threads"] if sherpa_onnx.git_sha1 == "11afbd00" else None,
            "inter_op_num_threads": config["threads"] if sherpa_onnx.git_sha1 == "11afbd00" else None,
            "execution_mode": "ORT default; no CPU override in inspected source",
            "graph_optimization": "ORT default; production provider cpu has no options file",
            "verification": "source-derived, not runtime SessionOptions introspection",
            "source_url": f"https://github.com/k2-fsa/sherpa-onnx/blob/{sherpa_onnx.git_sha1}/sherpa-onnx/csrc/session.cc",
        }
    output = {"status": "in_progress", "model": config["model"], "block": config["block"], "metadata": metadata,
              "diagnostic_trace_enabled": bool(config.get("trace_native_responses")), "warmups": [], "passes": [], "calls": []}
    try:
        keys = [w["array_key"] for w in sorted(rows, key=lambda w: w["duration_s"])]
        warm_keys = [keys[0], keys[len(keys) // 2], keys[-1]]
        for index in range(config["warmups"]):
            key = warm_keys[index % len(warm_keys)]
            output["pending_call"] = {"phase": "warmup", "call_1based": index + 1, "array_key": key}
            start = time.perf_counter()
            text = service._transcribe_selected_backend(arrays[key]).text
            output["warmups"].append({"array_key": key, "wall_s": time.perf_counter() - start, "text": text})
        output["quiet_before_measurement"] = wait_for_quiet(config["quiet_threshold"], config["quiet_wait_s"])
        pids = [os.getpid()] + ([native._process.pid] if native else [])
        for pass_index, order in enumerate(config["orders"]):
            before = cpu_snapshot(pids)
            for key in order:
                output["pending_call"] = {"phase": "measured", "pass": pass_index,
                                          "measured_call_1based": len(output["calls"]) + 1, "array_key": key}
                start = time.perf_counter()
                text = service._transcribe_selected_backend(arrays[key]).text
                elapsed = time.perf_counter() - start
                output["calls"].append({"pass": pass_index, "array_key": key, "wall_s": elapsed, "text": text})
            # Windows venv Popen.pid can be a launcher, not the native interpreter.
            # Do not label uncounted descendant CPU as external background load.
            output["passes"].append({"pass": pass_index, "order": order,
                                     "external_cpu_accounting_valid": native is None,
                                     **cpu_delta(before, cpu_snapshot(pids), process_tree_complete=native is None)})
        if native:
            output["native_stderr_tail"] = native._stderr_summary()
        output.pop("pending_call", None)
        output["status"] = "complete"
    except BaseException as exc:
        output.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        if native:
            output["native_stderr_tail"] = native._stderr_summary()
        if raw_responses:
            output["raw_native_responses"] = raw_responses
        pending_key = output.get("pending_call", {}).get("array_key")
        output["failing_input"] = next((r for r in rows if r["array_key"] == pending_key), None)
        write_json(Path(config["result_path"]), output)
        raise
    finally:
        if native:
            native.close()
    # Guard against future production code mutating any shared fixture in place.
    for row in rows:
        if hashlib.sha256(arrays[row["array_key"]].tobytes()).hexdigest() != row["input_pcm_sha256"]:
            raise ValueError("Production inference mutated input PCM")
    if raw_responses:
        output["raw_native_responses"] = raw_responses
    write_json(Path(config["result_path"]), output)


def summarize(calls, durations):
    import numpy as np

    times = [c["wall_s"] for c in calls]
    audio_s = sum(durations[c["array_key"]] for c in calls)
    total_s = sum(times)
    return {"call_count": len(calls), "audio_s": audio_s, "total_wall_s": total_s,
            "median_wall_s": statistics.median(times), "p95_wall_s": float(np.percentile(times, 95)),
            "corpus_weighted_rtf": total_s / audio_s, "corpus_weighted_rtfx": audio_s / total_s,
            "blank_calls": sum(not c["text"].strip() for c in calls)}


def make_report(result):
    lines = ["# Japanese ASR Service-Wall Benchmark", "", f"Created: {result['created_utc']}", "",
             "Same cached mono float32 16 kHz PCM; no extra resampling, gain, denoise, or VAD.",
             "One model at a time, ABBA fresh-process blocks, model resident per block.",
             "Service method wall time includes feature extraction/decoding/text cleanup and Granite IPC.",
             "Imports, fixture I/O/hashes, warmups, and backend load are excluded from inference timing.",
             "Backend load is fresh-context initialization, not cold-disk-cache: model hashing warms file cache; no cache flush.", "",
             f"Threads: {result['settings']['threads']}; {len(result['inputs'])} windows; "
             f"unique audio {result['duration_stats']['total_s']:.3f} s; order seed {result['settings']['seed']}.", "",
             "| Model | Calls | Total wall s | Median s | p95 s | Weighted RTF | RTFx | Blank calls |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for model, stats in result["summary"].items():
        lines.append(f"| {model} | {stats['call_count']} | {stats['total_wall_s']:.4f} | {stats['median_wall_s']:.4f} | {stats['p95_wall_s']:.4f} | {stats['corpus_weighted_rtf']:.4f} | {stats['corpus_weighted_rtfx']:.2f} | {stats['blank_calls']} |")
    lines += ["", f"Granite / Parakeet total-wall ratio: {result['granite_over_parakeet_wall_ratio']:.4f} (below 1 means Granite faster).", "",
              f"Quiet qualification (all block checks and measured-pass external CPU <= threshold): {result['quiet_qualified']}.",
              f"Duration min/median/max: {result['duration_stats']['min_s']:.3f}/{result['duration_stats']['median_s']:.3f}/{result['duration_stats']['max_s']:.3f} s.", "",
              "## Load And Background CPU", "", "CPU percentages are whole-machine, not one-core percentages.",
              "External CPU is reported only for the in-process Parakeet model. Native external CPU is unavailable: Windows venv launcher PID does not cover the interpreter descendant doing inference.",
              "No user process was killed; failed quiet checks are reported, not hidden.", ""]
    for block in result["blocks"]:
        external = [p["external_busy_pct"] for p in block["passes"]]
        lines.append(f"- Block {block['block']} {block['model']}: load {block['metadata']['backend_load_s']:.4f} s; quiet={block['quiet_before_measurement']['quiet']}; idle samples={block['quiet_before_measurement']['samples_pct']}; external CPU/pass={external}.")
    lines += ["", "## Duration Bins", "", "| Model | Duration bin | Calls | Median s | p95 s | RTF |", "|---|---|---:|---:|---:|---:|"]
    for model, bins in result["duration_bins"].items():
        for label, s in bins.items():
            lines.append(f"| {model} | {label} | {s['call_count']} | {s['median_wall_s']:.4f} | {s['p95_wall_s']:.4f} | {s['corpus_weighted_rtf']:.4f} |")
    lines += ["", "## Reproduction And Inputs", "", "```", subprocess.list2cmdline(result["command"]), "```", "",
              "Exact paths, model/runtime/source hashes, all calls/transcripts, warmups, per-window results, orders, versions and recognizer configuration are in results.json.",
              "Corpus is one Japanese stream, not a broad language benchmark. Two out-of-duration windows are excluded by the stated duration rule when using the full cache.",
              "Reference text is carried through for inspection only; no WER/CER or quality ranking is claimed.", ""]
    for block in result["blocks"][:2]:
        meta = block["metadata"]
        lines.append(f"- {block['model']}: `{meta['model_id']}`; CPU threads={meta['threads']}; backend={meta['backend']}.")
        for item in meta["model_files"].values():
            lines.append(f"- File `{item['path']}`; SHA256 `{item['sha256']}`.")
        if "library" in meta:
            lines.append(f"- Runtime `{meta['library']['path']}`; SHA256 `{meta['library']['sha256']}`.")
            lines.append(f"- Runtime origin: {meta['runtime_origin']}; production source/models still read from --project-root.")
        if "sherpa_onnx" in meta:
            sherpa = meta["sherpa_onnx"]
            lines.append(f"- Sherpa {sherpa['version']} ({sherpa['git_sha1']}), embedded ORT {sherpa['embedded_onnxruntime_version']}; standalone Python ORT {meta['standalone_python_onnxruntime']} is not the sherpa engine.")
            lines.append(f"- ORT session settings: `{json.dumps(sherpa['session_options'])}`.")
    lines += ["", "## Sample Transcripts", ""]
    for row in result["per_window"][:5]:
        lines += [f"- {row['array_key']} ({row['duration_s']:.3f} s):", f"  Parakeet: {row['parakeet']['texts'][0]}", f"  Granite: {row['granite']['texts'][0]}"]
    return "\n".join(lines) + "\n"


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--inputs-npz", type=Path, required=True)
    p.add_argument("--inputs-manifest", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--passes", type=int, default=4, help="Total per model, even for ABBA (half per resident block)")
    p.add_argument("--warmups", type=int, default=3, help="Per block, at least 3")
    p.add_argument("--seed", type=int, default=20261024)
    p.add_argument("--limit", type=int, default=0, help="Seeded subset for smoke only; 0 means all eligible windows")
    p.add_argument("--quiet-threshold", type=float, default=10)
    p.add_argument("--quiet-wait-s", type=float, default=30)
    p.add_argument("--native-library", type=Path, help="Staged DLL override only; imports, cwd and worker module stay in --project-root; no installation")
    p.add_argument("--trace-native-responses", action="store_true", help="Diagnostic only: record worker payloads before id validation; timings not for performance comparison")
    return p


def validate_args(args):
    if args.threads < 1 or args.warmups < 3 or args.passes < 2 or args.passes % 2:
        raise ValueError("threads >=1, warmups >=3, passes even and >=2 required")
    if args.limit < 0 or not 0 < args.quiet_threshold <= 100 or args.quiet_wait_s < 3:
        raise ValueError("limit >=0, threshold in (0,100], quiet wait >=3 required")
    for name in ("project_root", "inputs_npz", "inputs_manifest", "output_dir"):
        setattr(args, name, getattr(args, name).resolve())
    if getattr(args, "native_library", None) is not None:
        args.native_library = args.native_library.resolve()
        if not args.native_library.is_file():
            raise ValueError("Staged native DLL must exist")
    if not args.project_root.is_dir() or not args.inputs_npz.is_file() or not args.inputs_manifest.is_file():
        raise ValueError("Project and fixed input files must exist")
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing existing output directory: {args.output_dir}")


def main(argv=None):
    args = parser().parse_args(argv)
    validate_args(args)
    rows, _, selection = load_inputs(args.inputs_npz, args.inputs_manifest, args.limit, args.seed)
    args.output_dir.mkdir(parents=True)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    write_json(args.output_dir / "settings.json", settings)
    durations = {w["array_key"]: w["duration_s"] for w in rows}
    orders = []
    for index in range(args.passes // 2):
        order = list(durations)
        random.Random(args.seed + index).shuffle(order)
        orders.append(order)
    blocks = []
    source_paths = ["services/stt/models.py", "services/stt/service.py", "services/stt/native_backend.py", "services/stt/native_worker.py", "configs/config.yaml"]
    source_hashes = {p: sha256(args.project_root / p) for p in source_paths}
    for index, model in enumerate(BLOCKS):
        config = {**settings, "block": index, "model": model, "orders": orders,
                  "result_path": str(args.output_dir / f"block_{index}_{model}.json")}
        config_path = args.output_dir / f"block_{index}_request.json"
        write_json(config_path, config)
        start = time.perf_counter()
        print(f"Block {index + 1}/4 {model}: loading, {args.warmups} warmups, quiet check, {len(orders)} passes", flush=True)
        with (args.output_dir / f"block_{index}_{model}.log").open("w", encoding="utf-8") as log:
            subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "--worker-config", str(config_path)],
                           check=True, stdout=log, stderr=subprocess.STDOUT,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), env={**os.environ, "PYTHONUTF8": "1"})
        block = json.loads(Path(config["result_path"]).read_text(encoding="utf-8"))
        block["whole_block_process_wall_s"] = time.perf_counter() - start
        blocks.append(block)
        print(f"Block {index + 1} finished; inference wall {sum(c['wall_s'] for c in block['calls']):.3f} s", flush=True)
    by_model = {m: [c for b in blocks if b["model"] == m for c in b["calls"]] for m in set(BLOCKS)}
    summary = {m: summarize(by_model[m], durations) for m in ("parakeet", "granite")}
    bins = {}
    for model, calls in by_model.items():
        bins[model] = {}
        for label, lo, hi in (("[2,4)", 2, 4), ("[4,6)", 4, 6), ("[6,10]", 6, 10.000001)):
            selected = [c for c in calls if lo <= durations[c["array_key"]] < hi]
            if selected:
                bins[model][label] = summarize(selected, durations)
    per_window = []
    for row in rows:
        item = {"array_key": row["array_key"], "duration_s": row["duration_s"]}
        for model, calls in by_model.items():
            selected = [c for c in calls if c["array_key"] == row["array_key"]]
            item[model] = {**summarize(selected, durations), "texts": sorted(set(c["text"] for c in selected))}
        per_window.append(item)
    if source_hashes != {p: sha256(args.project_root / p) for p in source_paths}:
        raise RuntimeError("Production source/config changed during benchmark; block evidence retained, comparison invalid")
    for model in ("parakeet", "granite"):
        metadata = [b["metadata"] for b in blocks if b["model"] == model]
        if metadata[0]["model_files"] != metadata[1]["model_files"] or metadata[0].get("library") != metadata[1].get("library"):
            raise RuntimeError("Model/runtime changed between blocks; comparison invalid")
    result = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(), "settings": settings,
              "command": [sys.executable, str(Path(__file__).resolve()), *(argv if argv is not None else sys.argv[1:])],
              "host": {"platform": platform.platform(), "processor": platform.processor(), "logical_cpu_count": os.cpu_count()},
              "source_files": source_hashes,
              "benchmark_script_sha256": sha256(Path(__file__)),
              "input_files": {str(p): sha256(p) for p in (args.inputs_npz, args.inputs_manifest)},
              "selection": selection, "inputs": rows,
              "duration_stats": {"min_s": min(durations.values()), "max_s": max(durations.values()), "median_s": statistics.median(durations.values()), "total_s": sum(durations.values())},
              "blocks": blocks, "summary": summary, "duration_bins": bins, "per_window": per_window,
              "granite_over_parakeet_wall_ratio": summary["granite"]["total_wall_s"] / summary["parakeet"]["total_wall_s"],
              "quiet_qualified": all(b["quiet_before_measurement"]["quiet"] and all(p["external_busy_pct"] is not None and p["external_busy_pct"] <= args.quiet_threshold for p in b["passes"]) for b in blocks)}
    result["diagnostic_only"] = args.trace_native_responses
    write_json(args.output_dir / "results.json", result)
    (args.output_dir / "report.md").write_text(make_report(result), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) == 3 and sys.argv[1] == "--worker-config":
        run_worker(json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")))
    else:
        main()
