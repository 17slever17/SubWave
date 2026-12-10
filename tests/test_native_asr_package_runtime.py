"""Opt-in release evidence: RT_ASR_RELEASE_TEST_CONFIG points to a local JSON config."""
from __future__ import annotations

import array
import ctypes
from difflib import SequenceMatcher
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys
import time

import pytest


MODELS = {
    "ultra": "parakeet-ultra-Q8_0.gguf",
    "unified": "parakeet-unified-en-0.6b-Q8_0.gguf",
    "fun": "Fun-ASR-Nano-2512-Q8_0.gguf",
    "sensevoice": "SenseVoiceSmall-Q8_0.gguf",
    "granite": "granite-speech-5.0-470m-turboctc-Q8_0.gguf",
}


def config():
    path = os.environ.get("RT_ASR_RELEASE_TEST_CONFIG")
    if not path:
        pytest.skip("set RT_ASR_RELEASE_TEST_CONFIG for actual release DLL/model checks")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def read_pcm(fixture):
    contents = Path(fixture["path"]).read_bytes()
    pcm = contents
    if fixture["format"] == "wav":
        assert contents[:4] == b"RIFF" and contents[8:12] == b"WAVE"
        chunks = {}
        offset = 12
        while offset + 8 <= len(contents):
            size = struct.unpack_from("<I", contents, offset + 4)[0]
            chunks[contents[offset:offset + 4]] = contents[offset + 8:offset + 8 + size]
            offset += 8 + size + (size & 1)
        encoding, channels, rate, _, _, bits = struct.unpack_from("<HHIIHH", chunks[b"fmt "])
        assert channels == 1 and rate == 16000
        pcm = chunks[b"data"]
        if encoding == 1 and bits == 16:
            integers = array.array("h")
            integers.frombytes(pcm)
            pcm = array.array("f", (value / 32768.0 for value in integers)).tobytes()
        else:
            assert encoding == 3 and bits == 32
    else:
        assert fixture["format"] == "raw-f32le"
    assert sys.byteorder == "little" and len(pcm) % 4 == 0
    assert hashlib.sha256(pcm).hexdigest() == fixture["pcm_sha256"]
    return pcm


def system_times():
    idle, kernel, user = ctypes.c_ulonglong(), ctypes.c_ulonglong(), ctypes.c_ulonglong()
    assert ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
    return idle.value, kernel.value + user.value


def idle_load_sample():
    before = system_times()
    time.sleep(0.3)
    after = system_times()
    return round(100 * (1 - (after[0] - before[0]) / max(1, after[1] - before[1])), 3)


def run_child(request, destination):
    from test_native_asr_transcribe_abi import load_bridge

    os.environ["RT_ASR_TRANSCRIBE_DLL"] = request["dll"]
    raw = read_pcm(request["fixture"])
    pcm = (ctypes.c_float * (len(raw) // 4)).from_buffer_copy(raw)
    result = {"request": request, "dll_sha256": sha(request["dll"]),
              "model_sha256": sha(request["model"]), "samples": len(pcm),
              "duration_seconds": len(pcm) / 16000, "threads": 4, "device": "cpu",
              "system_load_percent_before_load": idle_load_sample()}
    bridge = load_bridge()
    assert bridge.rt_asr_abi_version() == 1
    result["engine_version"] = bridge.rt_asr_engine_version().decode("ascii")
    err = ctypes.create_string_buffer(2048)
    started = time.perf_counter()
    ctx = bridge.rt_asr_create(os.fsencode(request["model"]), 4, b"cpu",
                               request["language"].encode("ascii"), err, len(err))
    assert ctx, err.value.decode("utf-8", errors="replace")
    result["load_seconds"] = time.perf_counter() - started
    try:
        texts = []
        durations = []
        for index in range(request["warmups"] + request["repetitions"]):
            if index == request["warmups"]:
                result["system_load_percent_before_measured_calls"] = idle_load_sample()
            out = ctypes.create_string_buffer(131072)
            started = time.perf_counter()
            status = bridge.rt_asr_transcribe(ctx, pcm, len(pcm), out, len(out), err, len(err))
            elapsed = time.perf_counter() - started
            assert status == 0, err.value.decode("utf-8", errors="replace")
            texts.append(out.value.decode("utf-8"))
            if index >= request["warmups"]:
                durations.append(elapsed)
        result.update({"texts": texts, "measured_seconds": durations,
                       "median_seconds": statistics.median(durations),
                       "output_stable": len(set(texts)) == 1, "nonempty": all(texts)})
    finally:
        bridge.rt_asr_free(ctx)
    write_json(destination, result)
    assert result["nonempty"] and result["output_stable"]


def test_release_models_and_matched_ultra_timings():
    cfg = config()
    evidence = Path(cfg["evidence_dir"])
    evidence.mkdir(parents=True, exist_ok=True)
    probe = ctypes.CDLL(str(Path(cfg["probe_dir"]) / "rt_asr_cpu_probe.dll"))
    probe.rt_asr_cpu_probe_abi_version.restype = ctypes.c_int
    probe.rt_asr_cpu_probe_features.restype = ctypes.c_uint64
    assert probe.rt_asr_cpu_probe_abi_version() == 1
    features = probe.rt_asr_cpu_probe_features()
    assert features & 511 == 511, "matched fast/compat timing requires an AVX2/SSE3-capable host"
    summary = {"schema_version": 1, "probe_features": features,
               "old_physical_cpu_tested": False, "host_cpu": os.environ.get("PROCESSOR_IDENTIFIER"),
               "logical_processors": os.cpu_count(), "runs": {}, "comparisons": {}}
    for model, filename in MODELS.items():
        fixtures = ["en", "es"] if model == "ultra" else ["en"]
        for language in fixtures:
            key = f"{model}_{language}"
            summary["runs"][key] = {}
            for variant in ("avx2", "compat"):
                request = {
                    "dll": str(Path(cfg[f"{variant}_dir"]) / "rt_asr_transcribe.dll"),
                    "model": str(Path(cfg["models_dir"]) / filename),
                    "language": language, "fixture": cfg["fixtures"][language],
                    "warmups": 3 if model == "ultra" else 0,
                    "repetitions": 5 if model == "ultra" else 1,
                }
                request_path = evidence / f"{key}_{variant}_request.json"
                result_path = evidence / f"{key}_{variant}.json"
                write_json(request_path, request)
                with (evidence / f"{key}_{variant}.log").open("w", encoding="utf-8") as log:
                    completed = subprocess.run(
                        [sys.executable, str(Path(__file__).resolve()), "--child", str(request_path), str(result_path)],
                        stdout=log, stderr=subprocess.STDOUT, timeout=300,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                assert completed.returncode == 0, f"see {key}_{variant}.log"
                summary["runs"][key][variant] = json.loads(result_path.read_text(encoding="utf-8"))
                write_json(evidence / "runtime_summary.json", summary)
            fast, compat = (summary["runs"][key][variant] for variant in ("avx2", "compat"))
            a, b = fast["texts"][-1], compat["texts"][-1]
            summary["comparisons"][key] = {
                "exact_text_equal": a == b, "character_similarity": SequenceMatcher(None, a, b).ratio(),
                "avx2_median_seconds": fast["median_seconds"],
                "compat_median_seconds": compat["median_seconds"],
                "compat_over_avx2": compat["median_seconds"] / fast["median_seconds"],
            }
            write_json(evidence / "runtime_summary.json", summary)


def test_release_instruction_audit():
    cfg = config()
    evidence = Path(cfg["evidence_dir"])
    evidence.mkdir(parents=True, exist_ok=True)
    reports = {}
    forbidden = re.compile(
        r"^(?:v(?!err$|erw$)|crc32|pcmp[ei]str|pcmpgtq|popcnt|lzcnt|pdep$|pext$|mulx|bzhi|rorx|sarx|shlx|shrx|"
        r"addsub|hadd|hsub|lddqu|movddup|movsldup|movshdup|pabs[bwd]|palignr|phadd|phsub|pmaddubsw|pmulhrsw|pshufb|psign|"
        r"blend|dpp[sd]|extractps|insertps|movntdqa|mpsadbw|packusdw|pblend|pcmpeqq|pextr[b dq]|phminposuw|pinsr[bdq]|"
        r"pmax(?:sb|sd|ud|uw)|pmin(?:sb|sd|ud|uw)|pmov[sxz]|pmuldq|pmulld|ptest|round|"
        r"aes|pclmul|sha(?:1|256)|rdrand|rdseed|adcx|adox|movbe|clflushopt|clwb|cmpxchg16b|"
        r"andn$|bextr|blsi|blsmsk|blsr|fisttp)")
    sse3 = re.compile(r"^(?:addsub|hadd|hsub|lddqu|movddup|movsldup|movshdup|fisttp)")
    guarded_random_helpers = {
        "_ZNSt12_GLOBAL__N_1L12__x86_rdrandEPv",
        "_ZNSt12_GLOBAL__N_1L12__x86_rdseedEPv",
        "_ZNSt12_GLOBAL__N_1L19__x86_rdseed_rdrandEPv",
    }
    for key, dll in (
        ("probe", Path(cfg["probe_dir"]) / "rt_asr_cpu_probe.dll"),
        ("compat", Path(cfg["compat_dir"]) / "rt_asr_transcribe.dll"),
        ("pthread", Path(cfg["compat_dir"]) / "libwinpthread-1.dll"),
        ("avx2", Path(cfg["avx2_dir"]) / "rt_asr_transcribe.dll"),
    ):
        output = subprocess.run(
            [cfg["objdump"], "-d", "-Mintel", "--no-show-raw-insn", str(dll)],
            check=True, capture_output=True, text=True, encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        matches = []
        function = ""
        instructions = 0
        tzcnt = 0
        avx512 = []
        for line in output.splitlines():
            symbol = re.match(r"^[0-9a-f]+ <(.+)>:", line)
            if symbol:
                function = symbol.group(1)
            instruction = re.match(r"^\s*[0-9a-f]+:\s+([a-z][a-z0-9.]*)\s*(.*)", line)
            if not instruction:
                continue
            instructions += 1
            mnemonic, operands = instruction.groups()
            if mnemonic == "tzcnt":
                tzcnt += 1  # REP BSF encoding is backward compatible for nonzero ctz inputs.
            if forbidden.match(mnemonic):
                matches.append({"function": function, "instruction": line.strip()})
            if re.search(r"\bzmm\d|\bk[0-7]\b", operands):
                avx512.append({"function": function, "instruction": line.strip()})
        guarded = []
        dispatch_evidence = None
        if key in {"compat", "avx2"}:
            init = re.search(
                r"^[0-9a-f]+ <_ZNSt13random_device7_M_initERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE>:\n"
                r"(.*?)(?=^[0-9a-f]+ <|\Z)", output, re.MULTILINE | re.DOTALL)
            assert init, "the pinned random_device dispatcher must be inspected before accepting optional instructions"
            body = init.group(1)
            assert len(re.findall(r"\bcpuid\b", body)) >= 3
            assert re.search(r"and\s+ebx,0x40000\s*\n\s*[0-9a-f]+:\s+j(?:e|ne)\b", body)
            assert re.search(r"and\s+ecx,0x40000000\s*\n\s*[0-9a-f]+:\s+j(?:e|ne)\b", body)
            assert "__winxp_rand_s" in body
            (evidence / f"{key}_random_device_dispatch.txt").write_text(body, encoding="utf-8")
            dispatch_evidence = {
                "source": "https://github.com/gcc-mirror/gcc/blob/releases/gcc-15.2.0/libstdc%2B%2B-v3/src/c%2B%2B11/random.cc#L362",
                "default_windows_source": "rand_s",
                "rdseed_cpuid_mask": "CPUID.7.0:EBX & 0x40000",
                "rdrand_cpuid_mask": "CPUID.1:ECX & 0x40000000",
                "compiled_guard_verified": True,
            }
            guarded = [item for item in matches
                       if item["function"] in guarded_random_helpers
                       and item["instruction"].split()[1] in {"rdrand", "rdseed"}]
        unsupported = [item for item in matches if item not in guarded
                       and not (key == "compat" and sse3.match(item["instruction"].split()[1]))]
        reports[key] = {"dll_sha256": sha(dll), "instructions_scanned": instructions,
                        "above_baseline_match_count": len(matches),
                        "above_baseline_matches": matches[:50], "avx512_matches": avx512[:50],
                        "unsupported_for_declared_variant": unsupported[:50] if key != "avx2" else [],
                        "guarded_optional_instructions": guarded,
                        "guarded_dispatch_evidence": dispatch_evidence,
                        "rep_bsf_alias_tzcnt_count": tzcnt}
        write_json(evidence / "instruction_audit.json", reports)
    for key in ("probe", "compat", "pthread"):
        assert not reports[key]["unsupported_for_declared_variant"], f"inspect instruction_audit.json: {key}"
    assert not reports["avx2"]["avx512_matches"]


if __name__ == "__main__":
    assert len(sys.argv) == 4 and sys.argv[1] == "--child"
    run_child(json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")), sys.argv[3])
