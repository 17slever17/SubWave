#!/usr/bin/env python3
"""Build the pinned transcribe.cpp CPU runtime and the rt_asr ABI DLL."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request


UPSTREAM_URL = "https://github.com/handy-computer/transcribe.cpp.git"
UPSTREAM_REVISION = "4d7c1ccefd39e5a9ea36cca5f8fefc6dcc14b99b"
CONVERTER_PATCH = Path("native_asr/patches/granite5_ctc_multilingual.patch")
BRIDGE_CMAKE_PATCH = Path("native_asr/patches/transcribe_cpp_bridge.patch")
TOKENIZER_PATCH = Path("native_asr/patches/sentencepiece_byte_fallback.patch")
UPSTREAM_PATCHED_PATHS = ["CMakeLists.txt", "scripts/convert-granite5_ctc.py", "src/transcribe-tokenizer.cpp"]
GGML_TREE_REVISION = "417a338844d35617ec0cc5fd70ee39b0f98cd93f"
GCC_VERSION = "15.2.0"
TOOLCHAIN_ID = "gcc-15.2.0-mingw-w64msvcrt-13.0.0-r1"
TOOLCHAIN_RELEASE = "https://github.com/brechtsanders/winlibs_mingw/releases/tag/15.2.0posix-13.0.0-msvcrt-r1"
LICENSE_SOURCES = [
    ("MinGW-w64", "https://raw.githubusercontent.com/mingw-w64/mingw-w64/v13.0.0/COPYING",
     "99a69660981156c21336fdb5661f89341b013c94e4bf9e1c7467b4745718397f"),
    ("MinGW-w64 runtime", "https://raw.githubusercontent.com/mingw-w64/mingw-w64/v13.0.0/COPYING.MinGW-w64-runtime/COPYING.MinGW-w64-runtime.txt",
     "e9b2dc02451ea29092a1f25fa0f3c07207ed421f1807dffb0c4e6dce69dee7bd"),
    ("winpthreads", "https://raw.githubusercontent.com/mingw-w64/mingw-w64/v13.0.0/mingw-w64-libraries/winpthreads/COPYING",
     "63263614cdd29f2f93cba85e992f041b31f9fc7b4033692f31269489a8a1b177"),
    ("GCC runtime exception", "https://raw.githubusercontent.com/gcc-mirror/gcc/releases/gcc-15.2.0/COPYING.RUNTIME",
     "9d6b43ce4d8de0c878bf16b54d8e7a10d9bd42b75178153e3af6a815bdc90f74"),
    ("GCC GPLv3", "https://raw.githubusercontent.com/gcc-mirror/gcc/releases/gcc-15.2.0/COPYING3",
     "8ceb4b9ee5adedde47b31e975c1d90c73ad27b6b165a1dcd80c7c545eb65b903"),
]
REQUIRED_FEATURES = {
    "avx2": ["sse42", "avx", "avx2", "fma", "f16c", "bmi2", "os_avx"],
    "compat": ["sse2", "sse3"],
}
BASELINE_FLAGS = [
    "-march=x86-64", "-mtune=generic", "-mno-sse3", "-mno-ssse3",
    "-mno-sse4.1", "-mno-sse4.2", "-mno-avx", "-mno-avx2", "-mno-fma",
    "-mno-f16c", "-mno-bmi", "-mno-bmi2", "-mno-avx512f", "-mno-popcnt",
    "-mno-lzcnt",
]
ISA_OPTIONS = ["SSE42", "AVX", "AVX2", "FMA", "F16C", "BMI2"]
EXTRA_ISA_OPTIONS = [
    "AVX_VNNI", "AVX512", "AVX512_VBMI", "AVX512_VNNI", "AVX512_BF16",
    "AMX_TILE", "AMX_INT8", "AMX_BF16",
]
LOG_PATH: Path | None = None
PROBE_LICENSE = """MIT License

Copyright (c) 2026 Subwave contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def cpu_flags(variant: str) -> list[str]:
    flags = list(BASELINE_FLAGS)
    if variant == "avx2":
        flags += ["-msse4.2", "-mavx", "-mavx2", "-mfma", "-mf16c", "-mbmi2"]
    elif variant != "compat":
        raise ValueError(f"unknown CPU variant: {variant}")
    return flags


def cpu_cmake_options(variant: str) -> list[str]:
    enabled = "ON" if variant == "avx2" else "OFF"
    return [f"-DGGML_{name}={enabled}" for name in ISA_OPTIONS] + [
        f"-DGGML_{name}=OFF" for name in EXTRA_ISA_OPTIONS
    ]


def run(command: list[str], *, cwd: Path | None = None, capture: bool = False) -> str:
    if LOG_PATH is not None:
        with LOG_PATH.open("a", encoding="utf-8") as log:
            log.write(json.dumps({"command": command, "cwd": str(cwd) if cwd else None}) + "\n")
            log.flush()
            process = subprocess.Popen(
                command, cwd=cwd, text=True, encoding="utf-8", errors="replace",
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            lines = []
            assert process.stdout is not None
            for line in process.stdout:
                log.write(line)
                log.flush()
                lines.append(line)
                if not capture:
                    print(line, end="", flush=True)
            code = process.wait()
            output = "".join(lines)
            if code:
                raise RuntimeError(f"command failed ({code}): {command!r}\n{output[-8000:]}")
            return output.rstrip("\r\n") if capture else ""
    result = subprocess.run(
        command,
        cwd=cwd,
        check=False,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None,
    )
    if result.returncode != 0:
        output = result.stdout or "" if capture else ""
        raise RuntimeError(f"command failed ({result.returncode}): {' '.join(command)}\n{output}")
    return result.stdout.rstrip("\r\n") if capture and result.stdout else ""


def find_tool(value: str | None, name: str) -> str:
    resolved = value or shutil.which(name)
    if not resolved:
        raise RuntimeError(f"required build tool not found: {name}")
    return str(Path(resolved).resolve())


def source_status(source: Path) -> list[str]:
    output = run(
        ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"],
        capture=True,
    )
    return [line[3:] for line in output.splitlines() if line.strip()]


def parse_submodule_status(output: str) -> list[str]:
    lines = [line for line in output.splitlines() if line]
    if any(line[0] in "-+U" for line in lines):
        raise RuntimeError("transcribe.cpp submodules are missing or do not match the pinned gitlinks")
    return [line[1:] for line in lines]


def expected_patched_source(source: Path, git: str, patch_path: Path, target: str) -> tuple[bytes, bytes]:
    blob = subprocess.run(
        [git, "-C", str(source), "show", f"{UPSTREAM_REVISION}:{target}"],
        check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if blob.returncode:
        raise RuntimeError(f"cannot read pinned upstream blob: {target}")
    # Reconstruct approved bytes separately; never reset or rewrite an existing checkout.
    with tempfile.TemporaryDirectory(prefix="rt-asr-source-check-") as temporary:
        root = Path(temporary)
        candidate = root / target
        candidate.parent.mkdir(parents=True, exist_ok=True)
        pristine = blob.stdout.replace(b"\r\n", b"\n")
        candidate.write_bytes(pristine)
        command = [git, "-c", "core.autocrlf=false", "-c", "core.eol=lf", "apply"]
        run([*command, "--check", str(patch_path)], cwd=root)
        run([*command, str(patch_path)], cwd=root)
        return pristine, candidate.read_bytes()


def source_content_matches(actual: bytes, approved_lf: bytes) -> bool:
    return actual in (approved_lf, approved_lf.replace(b"\n", b"\r\n"))


def ensure_upstream(source: Path, git: str) -> list[str]:
    is_new_checkout = not source.exists()
    if is_new_checkout:
        source.parent.mkdir(parents=True, exist_ok=True)
        run([git, "clone", "--config", "core.autocrlf=false", "--config", "core.eol=lf",
             "--no-checkout", UPSTREAM_URL, str(source)])
        run([git, "-C", str(source), "checkout", "--detach", UPSTREAM_REVISION])
        run([git, "-C", str(source), "submodule", "update", "--init", "--recursive"])

    actual = run([git, "-C", str(source), "rev-parse", "HEAD"], capture=True)
    if actual != UPSTREAM_REVISION:
        raise RuntimeError(
            f"transcribe.cpp checkout is {actual}, expected pinned {UPSTREAM_REVISION}; "
            "refusing to change an existing checkout"
        )

    submodules = run([git, "-C", str(source), "submodule", "status", "--recursive"], capture=True)
    submodule_entries = parse_submodule_status(submodules)

    repo_root = Path(__file__).resolve().parents[1]
    patches = [
        (repo_root / CONVERTER_PATCH, "scripts/convert-granite5_ctc.py"),
        (repo_root / BRIDGE_CMAKE_PATCH, "CMakeLists.txt"),
        (repo_root / TOKENIZER_PATCH, "src/transcribe-tokenizer.cpp"),
    ]
    changed = source_status(source)
    changed_paths = set(changed)
    expected_paths = {target for _, target in patches}
    unexpected = changed_paths - expected_paths
    if unexpected:
        raise RuntimeError(f"unexpected modified upstream files: {sorted(unexpected)}")

    pending = []
    approved_contents = {}
    for patch_path, target in patches:
        pristine, approved = expected_patched_source(source, git, patch_path, target)
        actual = source / target
        if actual.is_symlink() or not actual.is_file():
            raise RuntimeError(f"unexpected upstream edit; target is not a regular file: {target}")
        contents = actual.read_bytes()
        approved_contents[target] = approved
        if source_content_matches(contents, approved):
            continue
        if source_content_matches(contents, pristine) and target not in changed_paths:
            run([git, "-C", str(source), "apply", "--check", str(patch_path)])
            pending.append(patch_path)
        else:
            raise RuntimeError(f"unexpected upstream edit; complete content differs from pinned blob plus patch: {target}")

    for patch_path in pending:
        run([git, "-C", str(source), "apply", str(patch_path)])
    for target, approved in approved_contents.items():
        if not source_content_matches((source / target).read_bytes(), approved):
            raise RuntimeError(f"applied patch did not produce the exact approved bytes: {target}")

    return submodule_entries


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_runtime_dependencies(dll: Path, gxx: str, output: Path) -> list[dict[str, object]]:
    objdump = Path(gxx).with_name("objdump.exe")
    if not objdump.is_file():
        raise RuntimeError(f"MinGW objdump.exe not found next to the C++ compiler: {objdump}")

    imports = run([str(objdump), "-p", str(dll)], capture=True)
    system_dlls = {"advapi32.dll", "kernel32.dll", "msvcrt.dll", "user32.dll"}
    dependencies = []
    for match in re.finditer(r"^\s*DLL Name:\s*(\S+)\s*$", imports, re.MULTILINE | re.IGNORECASE):
        name = match.group(1)
        lowered = name.lower()
        if lowered in system_dlls or lowered.startswith(("api-ms-win-", "ext-ms-win-")):
            continue

        source = Path(gxx).parent / name
        if not source.is_file():
            raise RuntimeError(f"required non-system DLL import is missing from the toolchain: {name}")
        target = output / name
        if source.resolve() != target.resolve():
            shutil.copy2(source, target)
        dependencies.append({
            "name": name,
            "sha256": sha256(target),
            "size_bytes": target.stat().st_size,
        })
    return dependencies


def compiler_identity(gcc: str, gxx: str) -> dict[str, object]:
    version = run([gcc, "-dumpfullversion"], capture=True).strip()
    target = run([gcc, "-dumpmachine"], capture=True).strip()
    if version != GCC_VERSION or target != "x86_64-w64-mingw32":
        raise RuntimeError(f"require MinGW-w64 x64 GCC {GCC_VERSION}; got {target} {version}")
    distribution = Path(gcc).parent.parent / "version_info.txt"
    if not distribution.is_file() or TOOLCHAIN_ID not in distribution.read_text(encoding="utf-8"):
        raise RuntimeError(f"require pinned WinLibs distribution {TOOLCHAIN_ID}")
    tools = {}
    for name, path in (("c", gcc), ("cxx", gxx)):
        if (run([path, "-dumpfullversion"], capture=True).strip() != version
                or run([path, "-dumpmachine"], capture=True).strip() != target):
            raise RuntimeError("C and C++ compilers must have the same pinned version")
        tools[name] = {"path": path, "sha256": sha256(Path(path))}
    for name, driver in (("cc1", gcc), ("cc1plus", gxx)):
        path = Path(run([driver, f"-print-prog-name={name}"], capture=True).strip())
        tools[name] = {"path": str(path.resolve()), "sha256": sha256(path)}
    archives = {}
    for name in ("libgcc.a", "libgcc_eh.a", "libstdc++.a", "libmingw32.a", "libmingwex.a"):
        path = Path(run([gxx, f"-print-file-name={name}"], capture=True).strip()).resolve()
        if not path.is_file():
            raise RuntimeError(f"required pinned static runtime archive is missing: {name}")
        archives[name] = {"path": str(path), "sha256": sha256(path), "size_bytes": path.stat().st_size}
    return {"version": version, "target": target, "distribution": TOOLCHAIN_ID,
            "distribution_manifest_sha256": sha256(distribution), "release": TOOLCHAIN_RELEASE,
            "banner": run([gcc, "--version"], capture=True).splitlines()[0], "tools": tools,
            "static_runtime_archives": archives}


def toolchain_notices(cache: Path) -> str:
    cache.mkdir(parents=True, exist_ok=True)
    sections = ["\n# MinGW and GCC runtime notices\n"]
    for title, url, expected in LICENSE_SOURCES:
        path = cache / f"{expected}.txt"
        if not path.exists():
            with urllib.request.urlopen(url, timeout=30) as response:
                contents = response.read(100_001)
            if len(contents) > 100_000 or hashlib.sha256(contents).hexdigest() != expected:
                raise RuntimeError(f"license download does not match its pinned hash: {url}")
            path.write_bytes(contents)
        if path.is_symlink() or sha256(path) != expected:
            raise RuntimeError(f"invalid cached license file: {path}")
        sections.append(f"\n## {title}\n\nSource: {url}\n\n" + path.read_text(encoding="utf-8"))
    return "\n".join(sections)


def audit_compiler_macros(gcc: str, build: Path, variant: str) -> list[str]:
    empty = build / "rt_asr_isa_audit.c"
    empty.write_text("/* Compiler ISA audit input. */\n", encoding="ascii")
    macros = run([gcc, *cpu_flags(variant), "-dM", "-E", str(empty)], capture=True)
    names = {line.split()[1] for line in macros.splitlines() if line.startswith("#define ")}
    isa = {name for name in names if re.match(r"__(?:AVX|SSE|SSSE|FMA|F16C|BMI|POPCNT|LZCNT)", name)}
    if "__SSE2__" not in isa:
        raise RuntimeError("compiler did not target x86-64 SSE2")
    if variant == "compat" and isa - {"__SSE__", "__SSE2__", "__SSE_MATH__", "__SSE2_MATH__"}:
        raise RuntimeError(f"unexpected compat compiler ISA macros: {sorted(isa)}")
    if variant == "avx2" and not {"__AVX2__", "__FMA__", "__F16C__", "__BMI2__", "__SSE4_2__"} <= isa:
        raise RuntimeError(f"required AVX2 compiler ISA macros missing: {sorted(isa)}")
    return sorted(isa)


def audit_compile_commands(build: Path, variant: str) -> dict[str, object]:
    path = build / "compile_commands.json"
    entries = json.loads(path.read_text(encoding="utf-8"))
    forbidden = re.compile(r"(?<!\S)-m(?:arch=(?!x86-64(?:\s|\"|$))\S+|"
                           r"(?:avx\S*|sse3|ssse3|sse4\S*|fma|f16c|bmi\S*|popcnt|lzcnt))(?=\s|\"|$)")
    for entry in entries:
        command = entry.get("command", " ".join(entry.get("arguments", [])))
        if "-march=x86-64" not in command or "-march=native" in command:
            raise RuntimeError(f"uncontrolled CPU target in compile command: {entry['file']}")
        if variant == "compat" and forbidden.search(command):
            raise RuntimeError(f"non-baseline ISA in compat compile command: {entry['file']}")
    return {"compile_commands_sha256": sha256(path), "translation_units": len(entries)}


def require_new_output(path: Path) -> None:
    if path.exists():
        raise RuntimeError(f"refusing to overwrite an existing output path: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)


def write_manifest(output: Path, manifest: dict[str, object]) -> None:
    (output / "build_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def main() -> int:
    global LOG_PATH
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=repo_root,
                        help="checkout root that owns .local, runtime, and model directories")
    parser.add_argument("--source-dir", type=Path, help="override .local/native-asr/transcribe")
    parser.add_argument("--build-dir", type=Path, help="override the upstream build directory")
    parser.add_argument("--output-dir", type=Path, help="override runtime/native_asr/transcribe")
    parser.add_argument("--cpu-variant", choices=tuple(REQUIRED_FEATURES), default="avx2")
    parser.add_argument("--probe-output-dir", type=Path, help="also build the baseline CPUID probe here")
    parser.add_argument("--runtime-only", action="store_true", help="omit the developer quantizer")
    parser.add_argument("--log-file", type=Path, help="persist commands and combined build output")
    parser.add_argument("--cmake", help="explicit cmake executable")
    parser.add_argument("--ninja", help="explicit ninja executable")
    parser.add_argument("--gcc", help="explicit MinGW gcc executable")
    parser.add_argument("--gxx", help="explicit MinGW g++ executable")
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    source = (args.source_dir or project_root / ".local/native-asr/transcribe").resolve()
    build = (args.build_dir or source / f"build/rt_asr_transcribe_{args.cpu_variant}").resolve()
    output = (args.output_dir or project_root / "runtime/native_asr/transcribe").resolve()
    git = find_tool(None, "git")
    cmake = find_tool(args.cmake, "cmake")
    ninja = find_tool(args.ninja, "ninja")
    gcc = find_tool(args.gcc, "gcc")
    gxx = find_tool(args.gxx, "g++")

    try:
        require_new_output(output)
        probe_output = args.probe_output_dir.resolve() if args.probe_output_dir else None
        if probe_output is not None:
            require_new_output(probe_output)
            if probe_output == output or output in probe_output.parents or probe_output in output.parents:
                raise RuntimeError("probe and runtime output directories must be separate")
        build.mkdir(parents=True, exist_ok=True)
        LOG_PATH = (args.log_file or build / "build.log").resolve()
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        compiler = compiler_identity(gcc, gxx)
        submodules = ensure_upstream(source, git)
        notices = toolchain_notices(build.parent / "license-cache")
        ggml_tree = run([git, "-C", str(source), "rev-parse", "HEAD:ggml"], capture=True).strip()
        if ggml_tree != GGML_TREE_REVISION:
            raise RuntimeError(f"unexpected vendored GGML tree: {ggml_tree}")
        with tempfile.TemporaryDirectory(prefix=".rt-asr-build-", dir=output.parent) as temporary:
            staged = Path(temporary) / "variant"
            staged.mkdir()
            staged_probe = Path(temporary) / "cpu_probe"
            staged_probe.mkdir()
            flags = cpu_flags(args.cpu_variant)
            configure = [
                cmake, "-S", str(source), "-B", str(build), "-G", "Ninja",
                f"-DCMAKE_MAKE_PROGRAM={ninja}", f"-DCMAKE_C_COMPILER={gcc}",
                f"-DCMAKE_CXX_COMPILER={gxx}",
                f"-DRT_ASR_BRIDGE_CMAKE={repo_root / 'native_asr/transcribe/CMakeLists.txt'}",
                f"-DRT_ASR_RUNTIME_OUTPUT_DIR={staged}",
                f"-DRT_ASR_PROBE_OUTPUT_DIR={staged_probe}",
                f"-DRT_ASR_BASELINE_FLAGS={' '.join(BASELINE_FLAGS)}",
                f"-DRT_ASR_UPSTREAM_COMMIT={UPSTREAM_REVISION}",
                f"-DCMAKE_C_FLAGS={' '.join(flags)}", f"-DCMAKE_CXX_FLAGS={' '.join(flags)}",
                "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON", "-DCMAKE_BUILD_TYPE=Release",
                "-DTRANSCRIBE_BUILD_SHARED=OFF", "-DTRANSCRIBE_BUILD_TESTS=OFF",
                "-DTRANSCRIBE_BUILD_EXAMPLES=OFF", "-DTRANSCRIBE_BUILD_REAL_MODEL_TESTS=OFF",
                f"-DTRANSCRIBE_BUILD_TOOLS={'OFF' if args.runtime_only else 'ON'}",
                "-DTRANSCRIBE_GGML_BACKEND_DL=OFF", "-DGGML_BACKEND_DL=OFF",
                "-DTRANSCRIBE_USE_SYSTEM_BLAS=OFF", "-DTRANSCRIBE_USE_OPENMP=OFF",
                "-DTRANSCRIBE_CUDA=OFF", "-DTRANSCRIBE_VULKAN=OFF", "-DTRANSCRIBE_METAL=OFF",
                "-DGGML_NATIVE=OFF", "-DGGML_CPU_ALL_VARIANTS=OFF", "-DBUILD_SHARED_LIBS=OFF",
                "-DGGML_CUDA=OFF", "-DGGML_VULKAN=OFF", "-DGGML_METAL=OFF",
                "-DGGML_BLAS=OFF", "-DGGML_OPENMP=OFF", *cpu_cmake_options(args.cpu_variant),
            ]
            run(configure)
            audit = audit_compile_commands(build, args.cpu_variant)
            audit["compiler_isa_macros"] = audit_compiler_macros(gcc, build, args.cpu_variant)
            targets = ["rt_asr_transcribe"]
            if not args.runtime_only:
                targets.append("transcribe-quantize")
            if probe_output is not None:
                targets.append("rt_asr_cpu_probe")
            run([cmake, "--build", str(build), "--target", *targets,
                 "--parallel", str(max(1, args.jobs))])
            dll = staged / "rt_asr_transcribe.dll"
            if not dll.is_file():
                raise RuntimeError(f"build succeeded but the required DLL is missing: {dll}")
            runtime_dependencies = copy_runtime_dependencies(dll, gxx, staged)
            if {item["name"].lower() for item in runtime_dependencies} != {"libwinpthread-1.dll"}:
                raise RuntimeError("release contract requires exactly the libwinpthread-1.dll sidecar")
            license_files = []
            for relative in ("LICENSE", "THIRD-PARTY-LICENSES.md"):
                candidate = source / relative
                if not candidate.is_file():
                    raise RuntimeError(f"required upstream license file is missing: {candidate}")
                target = staged / relative.replace("-", "_")
                shutil.copy2(candidate, target)
                license_files.append(target.name)
            with (staged / "THIRD_PARTY_LICENSES.md").open("a", encoding="utf-8") as stream:
                stream.write(notices)
            version = run([git, "-C", str(source), "describe", "--tags", "--always"], capture=True)
            manifest = {
                "schema_version": 1, "abi_version": 1, "platform": "windows-x86_64",
                "artifact": dll.name, "artifact_sha256": sha256(dll),
                "artifact_size_bytes": dll.stat().st_size, "build_type": "Release",
                "cpu_variant": args.cpu_variant, "required_features": REQUIRED_FEATURES[args.cpu_variant],
                "compiler": compiler, "compiler_flags": flags, "compile_audit": audit,
                "cpu_backend": "explicit CPU; static upstream libraries; static libgcc/libstdc++",
                "compatibility_floor_reason": (
                    "Pinned static libstdc++ contains SSE3 instructions" if args.cpu_variant == "compat"
                    else "Explicit AVX2/FMA/F16C/BMI2 GGML and compiler options"),
                "ggml_tree_revision": ggml_tree, "ggml_options": cpu_cmake_options(args.cpu_variant),
                "license_files": license_files, "runtime_dependencies": runtime_dependencies,
                "submodules": submodules,
                "toolchain_license_sources": [{"url": url, "sha256": digest}
                                              for _, url, digest in LICENSE_SOURCES],
                "upstream": {"repository": UPSTREAM_URL, "revision": UPSTREAM_REVISION, "version": version},
                "tokenizer_decoder": {
                    "byte_fallback": "hf-tokenizers-per-run-per-byte-replacement",
                    "patch_sha256": sha256(repo_root / TOKENIZER_PATCH),
                    "implementation_sha256": sha256(repo_root / "native_asr/sentencepiece_byte_fallback.h"),
                },
            }
            write_manifest(staged, manifest)
            if probe_output is not None:
                probe_dll = staged_probe / "rt_asr_cpu_probe.dll"
                if copy_runtime_dependencies(probe_dll, gxx, staged_probe):
                    raise RuntimeError("the CPU probe must have no non-system DLL dependencies")
                (staged_probe / "LICENSE").write_text(PROBE_LICENSE, encoding="utf-8")
                (staged_probe / "THIRD_PARTY_LICENSES.md").write_text(notices, encoding="utf-8")
                write_manifest(staged_probe, {
                    "schema_version": 1, "abi_version": 1, "platform": "windows-x86_64",
                    "artifact": probe_dll.name, "artifact_sha256": sha256(probe_dll),
                    "artifact_size_bytes": probe_dll.stat().st_size, "compiler": compiler,
                    "compiler_flags": BASELINE_FLAGS, "required_features": ["sse2"],
                    "runtime_dependencies": [], "license_files": ["LICENSE", "THIRD_PARTY_LICENSES.md"],
                    "feature_bits": {name: bit for bit, name in enumerate(
                        ["sse2", "sse42", "avx", "avx2", "fma", "f16c", "bmi2", "os_avx", "sse3"])},
                    "source_sha256": sha256(repo_root / "native_asr/cpu_probe.cpp"),
                })
                staged_probe.rename(probe_output)
            staged.rename(output)
            print(json.dumps(manifest, indent=2))
    except (OSError, RuntimeError) as exc:
        print(f"build_transcribe_asr: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
