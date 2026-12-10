# Native CPU ASR

The STT service supports sherpa-onnx and the isolated Transcribe.cpp CPU engine.
The native engine runs in a persistent child process, outside the LLM process.
This prevents collisions between independent GGML libraries and bounds native
crashes, request timeouts and shutdown. One selected model stays loaded across
utterances. No HTTP server or per-utterance WAV/FFmpeg subprocess is involved.

## Runtime Requirements

The Windows x64 archive contains two CPU variants. `avx2` requires SSE4.2,
AVX, AVX2, FMA, F16C, BMI2 and OS support for saving AVX state. `compat`
requires SSE2 and SSE3, covering older pre-AVX CPUs. Both disable AVX-512
and GPU backends. CPU vendor and GPU hardware do not determine selection.
The compatibility variant trades inference speed for a lower instruction
requirement. Execution on a modern CPU does not establish testing on an old
physical CPU or on every historical Windows version.

`GGML_NATIVE=OFF` alone does not establish compatibility. The builder also
sets every GGML x86 ISA option explicitly, starts GCC at `-march=x86-64`,
compiles project/upstream source at the SSE2 baseline for `compat`, and audits
the actual compiler commands and predefined ISA macros. The pinned static
libstdc++ contains SSE3 `movddup` instructions, so the complete compat DLL
honestly declares an SSE3 requirement. The separate probe remains SSE2-only.
See the
[GCC x86 target documentation](https://gcc.gnu.org/onlinedocs/gcc/x86-Options.html).

The runtime statically links libgcc and libstdc++. Its required non-system
sidecar is `libwinpthread-1.dll`; Windows supplies the system DLLs. Installing
a compatible prebuilt runtime bundle requires no compiler on the user's PC.

## Developer Build On Windows

Prerequisites: Git, CMake, Ninja, and the pinned
[WinLibs GCC 15.2.0 / MinGW-w64 13.0.0 MSVCRT POSIX SEH release 1](https://github.com/brechtsanders/winlibs_mingw/releases/tag/15.2.0posix-13.0.0-msvcrt-r1).
Use its x86-64 compiler, not the i686 package. The builder checks the compiler
version, target and distribution identity and records compiler executable
hashes. Python needs only the standard library to build/package; the existing
application environment remains sufficient, without Torch or model weights.

The source pin is transcribe.cpp `4d7c1ccefd39e5a9ea36cca5f8fefc6dcc14b99b`;
its vendored GGML tree is `417a338844d35617ec0cc5fd70ee39b0f98cd93f`.
The builder verifies both and applies only the checked-in converter/bridge patches.
It reconstructs the complete approved files from pinned Git blobs in a temporary
directory and compares full contents, allowing only complete LF or CRLF checkout
serialization. Extra edits elsewhere in an approved file are rejected too.
Build each variant in a separate tree and use new output paths:

```powershell
.\.venv\Scripts\python.exe -m scripts.build_transcribe_asr `
  --cpu-variant avx2 --runtime-only `
  --output-dir runtime\native_asr_build\avx2 `
  --probe-output-dir runtime\native_asr_build\cpu_probe `
  --gcc C:\mingw64\bin\gcc.exe --gxx C:\mingw64\bin\g++.exe `
  --ninja C:\mingw64\bin\ninja.exe

.\.venv\Scripts\python.exe -m scripts.build_transcribe_asr `
  --cpu-variant compat --runtime-only `
  --output-dir runtime\native_asr_build\compat `
  --gcc C:\mingw64\bin\gcc.exe --gxx C:\mingw64\bin\g++.exe `
  --ninja C:\mingw64\bin\ninja.exe
```

Sources/build trees live under `.local/native-asr/`. Each build saves commands
and combined stdout/stderr in its `build.log`; `--log-file` overrides this.
`--source-dir`, `--build-dir` and `--output-dir` are explicit path overrides.
Existing output paths are refused. DLLs, notices and metadata are prepared in
a temporary sibling directory before publication. An interrupted compile leaves
the destination absent. Keep each DLL with its sidecar and notices.

Omit `--runtime-only` to build the developer quantizer too. The default AVX2
build tree is `.local/native-asr/transcribe/build/rt_asr_transcribe_avx2`.

## Models

`services/stt/native_models.json` defines the canonical local paths and pinned
download checksums. Models download on demand, not all at startup. For example:

```powershell
.\.venv\Scripts\python.exe -m scripts.download_native_asr_models native-parakeet-ultra-q8_0
```

Weights, local builds and benchmark artifacts are not Git distribution assets.
The updated seven-language Granite conversion is published in
[Granite Speech TurboCTC multilingual GGUF](https://huggingface.co/17slever17/granite-speech-5.0-470m-turboctc-multilingual-GGUF).
The application downloads its pinned Q8_0 file on demand; an older English-only
GGUF is not a substitute. Local conversion remains available for developers.

For a local Granite export, prepare a separate converter environment with
matching Torch/torchaudio, Transformers, safetensors and gguf dependencies; do
not add Torch to the lightweight application environment just for conversion.
The wrapper verifies the pinned HF weights and patched converter revision:

```powershell
.\.venv\Scripts\python.exe scripts\convert_granite_asr.py `
  --model-dir models\granite-speech-5.0-470m-turboctc `
  --output-dir models\native_asr\transcribe `
  --transcribe-source-dir .local\native-asr\transcribe `
  --quantizer .local\native-asr\transcribe\build\rt_asr_transcribe_avx2\bin\transcribe-quantize.exe `
  --python-executable C:\path\to\converter-env\Scripts\python.exe
```

Use a new output directory if the GGUF already exists. Conversion refuses to
overwrite existing output and publishes Q8_0 only after staged GGUF validation.

Existing `sherpa_model_id`, provider and thread settings remain compatible.
Automatic CPU selection may use native models; automatic CUDA selection retains
the sherpa defaults. Selecting a CPU-only native model with CUDA is an explicit
configuration error, never an implicit device fallback. Model readiness requires
both weights and the corresponding native runtime.

## PCM And Lifecycle Contract

- ABI version 1: `rt_asr_abi_version`, `rt_asr_engine_version`, `rt_asr_create`,
  `rt_asr_transcribe`, `rt_asr_free`; no upstream C++ structures cross ctypes.
- Input is the existing mono 16 kHz float32 ASR window. This layer adds no VAD,
  denoising, normalization, gain, padding, trimming or resampling.
- Requests are serialized. Binary little-endian PCM and length-prefixed UTF-8
  metadata travel through pipes. Native diagnostics are isolated from framing.
- A genuine blank transcript is successful recognition. Native errors, output
  truncation and protocol failures remain errors, not fabricated blank text.
- Startup, inference and shutdown are bounded. A timed-out worker is terminated;
  it must not be reused as though a delayed result belonged to the next request.
- The existing application text-acceptance filter still runs after recognition.
  A raw model transcript is not proof that the overlay will accept that text.

## Local Package And Distribution

Package the three validated build outputs into a new directory:

```powershell
.\.venv\Scripts\python.exe -m scripts.package_native_asr `
  --avx2-dir runtime\native_asr_build\avx2 `
  --compat-dir runtime\native_asr_build\compat `
  --probe-dir runtime\native_asr_build\cpu_probe `
  --output-dir artifacts\native_asr_release\v1
```

The output contains `subwave-native-asr-windows-x64-v1.zip`, `SHA256SUMS`, and
`release_metadata.json` with the ZIP hash and byte size. No GitHub release or
other network publication occurs. Separate release-asset upload is optional.
Source distributions can include the same ZIP at
`assets/native_asr/subwave-native-asr-windows-x64-v1.zip`; the installer discovers
that bundled asset before downloading a separate release asset. Its explicit
environment override has priority, and archive hashes remain pinned.
Including the ZIP lets a GitHub checkout/one-click distribution install a
prebuilt runtime without requiring a compiler on the user's PC.

No environment override is required for the included archive. Developers can set
`SUBWAVE_NATIVE_ASR_BUNDLE` to an absolute local ZIP path and
`SUBWAVE_NATIVE_ASR_VARIANT` to `auto` (default), `compat`, or `avx2`.
Forced variants still require the corresponding detected CPU/OS capabilities.
Unknown custom runtime directories are preserved rather than overwritten.

`services/runtime/native_runtime_release.json` pins the archive hash and size.
After rebuilding, update both these pins and the bundled asset/checksum files.
Keep `published=false` until the optional external GitHub Release is actually
uploaded and verified; bundled installation does not need that publication.

The archive has no enclosing directory:

```text
package_manifest.json
cpu_probe/rt_asr_cpu_probe.dll
cpu_probe/build_manifest.json
cpu_probe/LICENSE
cpu_probe/THIRD_PARTY_LICENSES.md
variants/avx2/rt_asr_transcribe.dll
variants/avx2/libwinpthread-1.dll
variants/avx2/build_manifest.json
variants/avx2/LICENSE
variants/avx2/THIRD_PARTY_LICENSES.md
variants/compat/  (same five files)
```

The root manifest uses `schema_version: 1`, `abi_version: 1`,
`platform: windows-x86_64`, `upstream_revision`, a `variants` mapping with
`path` and `required_features`, and a `files` mapping from POSIX relative paths
to `sha256`/`size_bytes`. The manifest excludes itself from that mapping;
the external archive hash protects it. The packager accepts only the listed
files, verifies PE x64 headers and build-manifest hashes, checks the ZIP again,
and refuses existing output paths. Sorted entries, fixed timestamps and
permissions make identical input payloads produce identical ZIPs. A source
rebuild may produce different native binary bytes; the release metadata records
the actual payload rather than claiming binary reproducibility across hosts.

The CPU probe has no GGML or non-system DLL dependency and is compiled for the
SSE2 baseline even when built alongside `avx2`. Its C ABI is:

```c
int rt_asr_cpu_probe_abi_version(void);       /* returns 1 */
uint64_t rt_asr_cpu_probe_features(void);
```

Feature bits are SSE2=0, SSE42=1, AVX=2, AVX2=3, FMA=4, F16C=5, BMI2=6,
OS_AVX=7, SSE3=8. Hardware AVX features are reported separately from OS_AVX. XGETBV is
executed only when CPUID reports both XSAVE and OSXSAVE; OS_AVX additionally
requires `(XCR0 & 6) == 6`. Installers validate the ZIP first, load this probe
before any AVX2 library, then select a variant whose requirements are met.
The selected variant installs to `runtime/native_asr/transcribe/`.

Both variants include upstream MIT/component notices and the pinned GCC
runtime exception, MinGW runtime and winpthreads notices. Model-weight licenses
are separate. Weights, Python environments, compiler/build trees and source
files are excluded from the archive.

Focused packaging checks use `tests/test_build_transcribe_asr.py` and
`tests/test_package_native_asr.py`. Opt-in native evidence uses
`tests/test_native_asr_package_runtime.py` with `RT_ASR_RELEASE_TEST_CONFIG`
pointing to explicit DLL/model/fixture paths. That gate checks all five model
families on both variants, records the actual transcripts, and compares Ultra
with 4 CPU threads, 3 warmups and 5 measured calls on unchanged English/Spanish
PCM. It records host load samples and keeps model loading out of warm timings.
