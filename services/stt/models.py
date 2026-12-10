from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path


GIGAAM_V4_ID = "sherpa-onnx-nemo-ctc-giga-am-v4-russian-int8"
LEGACY_GIGAAM_V3_ID = "sherpa-onnx-nemo-transducer-punct-giga-am-v3-russian-2025-12-16"
GIGAAM_V4_FILES = {
    "model.int8.onnx": "0f61ec8ca69517cb68e24531c5000053b80ab84cf7071cc294571edfae493462",
    "tokens.txt": "c6a37fab667d53c37e66835c90083808daa116c3993c5e93ce518b5a3896de6e",
}


def normalize_model_id(model_id: str) -> str:
    return "auto" if model_id.strip() == LEGACY_GIGAAM_V3_ID else model_id


def gigaam_v4_verified_files(directory: Path) -> set[str]:
    try:
        receipt = json.loads((directory / ".verified-sha256.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    if not isinstance(receipt, dict):
        return set()
    verified = set()
    for name, digest in GIGAAM_V4_FILES.items():
        try:
            path = directory / name
            if not path.is_file():
                continue
            stat = path.stat()
            if receipt.get(name) == {"sha256": digest, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}:
                verified.add(name)
        except OSError:
            continue
    return verified


@dataclass(frozen=True)
class SherpaModelSpec:
    model_id: str
    label: str
    languages: tuple[str, ...]
    architecture: str
    model_type: str = ""
    blank_penalty: float = 0.0
    feature_dim: int = 80
    prompt_language: str = ""
    tail_padding_ms: int = 0
    backend: str = "sherpa"
    model_file: str = ""
    devices: tuple[str, ...] = ()
    search_terms: tuple[str, ...] = ()
    visible: bool = True
    downloadable: bool = True
    help_text: str = ""
    # Menu curation must not narrow recognition or saved explicit selections.
    selection_languages: tuple[str, ...] | None = None
    selection_tier: str = "better"

    @property
    def directory(self) -> Path:
        return Path("models") / self.model_id

    def is_installed(self, root: Path) -> bool:
        if self.model_id == GIGAAM_V4_ID:
            return gigaam_v4_verified_files(root / self.model_id) == set(GIGAAM_V4_FILES)
        if self.backend != "sherpa" and self.model_file:
            return _model_file_path(self, root).is_file()
        return (root / self.model_id).is_dir()


SHERPA_MODELS: tuple[SherpaModelSpec, ...] = (
    SherpaModelSpec(
        "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
        "European languages - Parakeet v3 (25 languages)",
        (
            "bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de",
            "el", "hu", "it", "lv", "lt", "mt", "pl", "pt", "ro", "sk",
            "sl", "es", "sv", "ru", "uk",
        ),
        "transducer",
        "nemo_transducer",
        visible=False,
    ),
    SherpaModelSpec(
        "sherpa-onnx-parakeet-ultra-int8",
        "Spanish - Parakeet Ultra 0.6B",
        ("es",),
        "transducer",
        "nemo_transducer",
        feature_dim=128,
        visible=False,
    ),
    SherpaModelSpec(
        "sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03",
        "Chinese - Zipformer CTC",
        ("zh", "cmn"),
        "zipformer_ctc",
        visible=False,
    ),
    SherpaModelSpec(
        GIGAAM_V4_ID,
        "Russian - GigaAM v4 CTC (better)",
        ("ru",),
        "nemo_ctc",
        feature_dim=64,
        devices=("cpu", "cuda"),
    ),
    SherpaModelSpec(
        "sherpa-onnx-nemo-parakeet-tdt_ctc-0.6b-ja-35000-int8",
        "Japanese - Parakeet 0.6B (better)",
        ("ja",),
        "nemo_ctc",
    ),
    SherpaModelSpec(
        "sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-non-streaming",
        "English - Sherpa Parakeet Unified 0.6B (legacy)",
        ("en",),
        "transducer",
        "nemo_transducer",
        blank_penalty=0.3,
        visible=False,
    ),
    SherpaModelSpec(
        "sherpa-onnx-zipformer-thai-2024-06-20",
        "Thai - Zipformer",
        ("th",),
        "transducer",
    ),
    SherpaModelSpec(
        "sherpa-onnx-zipformer-vi-int8-2025-04-20",
        "Vietnamese - Zipformer (better)",
        ("vi",),
        "transducer",
    ),
    SherpaModelSpec(
        "sherpa-onnx-zipformer-vi-30M-int8-2026-02-09",
        "Vietnamese - Zipformer 30M (faster)",
        ("vi",),
        "transducer",
        selection_tier="faster",
    ),
    SherpaModelSpec(
        "sherpa-onnx-streaming-zipformer-bn-vosk-2026-02-09",
        "Bengali - Streaming Zipformer",
        ("bn",),
        "online_transducer",
    ),
    SherpaModelSpec(
        "sherpa-onnx-wenetspeech-wu-u2pp-conformer-ctc-zh-int8-2026-02-03",
        "Wu Chinese - WeNetSpeech CTC",
        ("wuu", "wu"),
        "wenet_ctc",
    ),
    SherpaModelSpec(
        "sherpa-onnx-paraformer-zh-int8-2025-10-07",
        "Chinese (Sichuanese) - Paraformer",
        ("zh", "cmn"),
        "paraformer",
        visible=False,
    ),
    SherpaModelSpec(
        "sherpa-onnx-wenetspeech-yue-u2pp-conformer-ctc-zh-en-cantonese-int8-2025-09-10",
        "Cantonese - WeNetSpeech CTC",
        ("yue",),
        "wenet_ctc",
        visible=False,
    ),
    SherpaModelSpec(
        "native-parakeet-ultra-q8_0",
        "European languages - Parakeet Ultra (better)",
        (
            "bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de",
            "el", "hu", "it", "lv", "lt", "mt", "pl", "pt", "ro", "sk",
            "sl", "es", "sv", "ru", "uk",
        ),
        "native",
        backend="transcribe_cpp",
        model_file="native_asr/transcribe/parakeet-ultra-Q8_0.gguf",
        devices=("cpu",),
        search_terms=("parakeet", "ultra", "q8_0", "european", "v3"),
        selection_languages=(
            "bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de",
            "el", "hu", "it", "lv", "lt", "mt", "pl", "pt", "ro", "sk",
            "sl", "es", "sv", "uk",
        ),
    ),
    SherpaModelSpec(
        "native-parakeet-unified-en-q8_0",
        "English - Parakeet Unified 0.6B (alternative)",
        ("en",),
        "native",
        backend="transcribe_cpp",
        model_file="native_asr/transcribe/parakeet-unified-en-0.6b-Q8_0.gguf",
        devices=("cpu",),
        search_terms=("parakeet", "unified", "english", "alternative", "q8_0"),
        selection_tier="alternative",
    ),
    SherpaModelSpec(
        "native-fun-asr-nano-q8_0",
        "Chinese and dialects - Fun-ASR Nano 2512 (better)",
        ("zh", "cmn", "yue", "en", "ja"),
        "native",
        backend="transcribe_cpp",
        model_file="native_asr/transcribe/Fun-ASR-Nano-2512-Q8_0.gguf",
        devices=("cpu",),
        search_terms=(
            "fun-asr", "funasr", "nano", "2512", "chinese", "dialects",
            "cantonese", "yue", "mandarin",
        ),
        selection_languages=("zh", "cmn", "yue"),
    ),
    SherpaModelSpec(
        "native-sensevoice-small-q8_0",
        "Japanese and Korean - SenseVoice Small (faster)",
        ("zh", "cmn", "yue", "en", "ja", "ko"),
        "native",
        backend="transcribe_cpp",
        model_file="native_asr/transcribe/SenseVoiceSmall-Q8_0.gguf",
        devices=("cpu",),
        search_terms=("sensevoice", "small", "korean", "japanese"),
        selection_languages=("ja", "ko"),
        selection_tier="faster",
    ),
    SherpaModelSpec(
        "native-granite-turboctc-q8_0",
        "Granite Speech TurboCTC (alternative)",
        ("en", "fr", "de", "es", "pt", "it", "ja"),
        "native",
        backend="transcribe_cpp",
        model_file="native_asr/transcribe/granite-speech-5.0-470m-turboctc-Q8_0.gguf",
        devices=("cpu",),
        search_terms=("granite", "speech", "turboctc", "multilingual", "alternative"),
        downloadable=True,
        selection_tier="alternative",
    ),
)

SHERPA_MODELS_BY_ID = {spec.model_id: spec for spec in SHERPA_MODELS}

DEFAULT_MODEL_BY_LANGUAGE = {
    "bn": "sherpa-onnx-streaming-zipformer-bn-vosk-2026-02-09",
    "cmn": "sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03",
    "en": "sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-non-streaming",
    "ja": "sherpa-onnx-nemo-parakeet-tdt_ctc-0.6b-ja-35000-int8",
    "th": "sherpa-onnx-zipformer-thai-2024-06-20",
    "vi": "sherpa-onnx-zipformer-vi-int8-2025-04-20",
    "wu": "sherpa-onnx-wenetspeech-wu-u2pp-conformer-ctc-zh-int8-2026-02-03",
    "wuu": "sherpa-onnx-wenetspeech-wu-u2pp-conformer-ctc-zh-int8-2026-02-03",
    "yue": "sherpa-onnx-wenetspeech-yue-u2pp-conformer-ctc-zh-en-cantonese-int8-2025-09-10",
    "zh": "sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03",
}

_EUROPEAN_PARAKEET_ID = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
for _language in SHERPA_MODELS_BY_ID[_EUROPEAN_PARAKEET_ID].languages:
    DEFAULT_MODEL_BY_LANGUAGE.setdefault(_language, _EUROPEAN_PARAKEET_ID)

DEFAULT_MODEL_BY_LANGUAGE["ru"] = GIGAAM_V4_ID
# Keep legacy CUDA behavior for other languages while CPU defaults evolve.
CUDA_DEFAULT_MODEL_BY_LANGUAGE = dict(DEFAULT_MODEL_BY_LANGUAGE)

_NATIVE_PARAKEET_ULTRA_ID = "native-parakeet-ultra-q8_0"
for _language in SHERPA_MODELS_BY_ID[_NATIVE_PARAKEET_ULTRA_ID].languages:
    if _language != "ru":
        DEFAULT_MODEL_BY_LANGUAGE[_language] = _NATIVE_PARAKEET_ULTRA_ID

_NATIVE_FUN_ASR_ID = "native-fun-asr-nano-q8_0"
DEFAULT_MODEL_BY_LANGUAGE.update(
    {
        "zh": _NATIVE_FUN_ASR_ID,
        "cmn": _NATIVE_FUN_ASR_ID,
        "yue": _NATIVE_FUN_ASR_ID,
        "ko": "native-sensevoice-small-q8_0",
    }
)


_NATIVE_RUNTIME_FILES = {
    "transcribe_cpp": Path("runtime/native_asr/transcribe/rt_asr_transcribe.dll"),
}


def _model_file_path(spec: SherpaModelSpec, root: Path) -> Path:
    relative = Path(spec.model_file)
    if not spec.model_file or relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe native model path for {spec.model_id!r}")
    resolved_root = root.resolve()
    resolved_path = (resolved_root / relative).resolve()
    if not resolved_path.is_relative_to(resolved_root):
        raise ValueError(f"Native model path escapes models root: {spec.model_file!r}")
    return resolved_path


def _native_runtime_available(root: Path, backend: str) -> bool:
    relative = _NATIVE_RUNTIME_FILES.get(backend)
    if relative is None:
        return True
    from services.runtime.native_runtime import runtime_files_ready

    return runtime_files_ready((root.parent / relative).parent)


def get_sherpa_model(
    model_id: str,
    language: str,
    provider: str = "cpu",
) -> SherpaModelSpec:
    selected = normalize_model_id(model_id).strip()
    language_key = language.strip().lower().split("-", 1)[0]
    provider_key = provider.strip().lower()
    if provider_key not in {"cpu", "cuda"}:
        raise ValueError(f"Unsupported STT device: {provider!r}")
    if not selected or selected == "auto":
        defaults = (
            CUDA_DEFAULT_MODEL_BY_LANGUAGE
            if provider_key == "cuda"
            else DEFAULT_MODEL_BY_LANGUAGE
        )
        selected = defaults.get(language_key, "")
        if not selected:
            supported = ", ".join(sorted(DEFAULT_MODEL_BY_LANGUAGE))
            raise ValueError(
                f"No automatic sherpa-onnx model for language {language!r}. "
                f"Select a model explicitly; supported auto languages: {supported}"
            )
    try:
        spec = SHERPA_MODELS_BY_ID[selected]
    except KeyError as exc:
        raise ValueError(f"Unknown ASR model: {selected!r}") from exc
    if spec.devices and provider_key not in spec.devices:
        raise ValueError(
            f"{spec.label} is CPU-only; select CPU or choose a CUDA-compatible model"
        )
    if spec.model_id == _NATIVE_FUN_ASR_ID and language_key in {"zh", "cmn", "yue"}:
        return replace(spec, prompt_language="zh")
    return spec


def model_options(root: Path | None = None) -> list[dict[str, object]]:
    options: list[dict[str, object]] = []
    tier_order = {"better": 0, "alternative": 1, "faster": 2}
    for spec in sorted(SHERPA_MODELS, key=lambda spec: tier_order[spec.selection_tier]):
        weights_installed = spec.is_installed(root) if root is not None else True
        runtime_available = (
            _native_runtime_available(root, spec.backend)
            if root is not None and spec.backend != "sherpa"
            else True
        )
        ready = weights_installed and runtime_available
        option: dict[str, object] = {
            "value": spec.model_id,
            "label": spec.label,
            "languages": list(
                spec.languages if spec.selection_languages is None else spec.selection_languages
            ),
            "recognition_languages": list(spec.languages),
            "selection_tier": spec.selection_tier,
            "architecture": spec.architecture,
            "prompt_language": spec.prompt_language,
            "backend": spec.backend,
            "devices": list(spec.devices or (("cpu", "cuda") if spec.backend == "sherpa" else ("cpu",))),
            "search_terms": list(spec.search_terms),
            "visible": spec.visible,
            "downloadable": spec.downloadable,
            "weights_installed": weights_installed,
            "runtime_available": runtime_available,
            "ready": ready,
            "installed": ready,
        }
        if spec.model_file:
            option["model_file"] = spec.model_file
        if spec.help_text:
            option["help_text"] = spec.help_text
        options.append(option)
    return options


def models_for_language(language: str, root: Path | None = None) -> list[SherpaModelSpec]:
    language_key = language.strip().lower().split("-", 1)[0]
    return [
        spec
        for spec in SHERPA_MODELS
        if language_key in spec.languages and (root is None or spec.is_installed(root))
    ]


def resolve_model_files(spec: SherpaModelSpec, root: Path) -> dict[str, str]:
    if spec.backend != "sherpa":
        model_file = _model_file_path(spec, root)
        if not model_file.is_file():
            raise FileNotFoundError(
                f"Native ASR model is not installed: {model_file}. "
                f"Run `python -m scripts.download_native_asr_models {spec.model_id}` "
                "from the realtime_translator directory, or run "
                f"`python scripts/download_native_asr_models.py {spec.model_id}`."
            )
        return {"model": str(model_file)}

    directory = root / spec.model_id
    if spec.model_id == GIGAAM_V4_ID:
        if not spec.is_installed(root):
            raise FileNotFoundError(f"GigaAM v4 model files are missing or unverified: {directory}")
        return {"model": str(directory / "model.int8.onnx"), "tokens": str(directory / "tokens.txt")}
    if not directory.is_dir():
        raise FileNotFoundError(
            f"Sherpa model is not installed: {directory}. "
            "Run realtime_translator/scripts/download_sherpa_models.py"
        )

    def first(label: str, patterns: tuple[str, ...]) -> str:
        for pattern in patterns:
            matches = sorted(directory.rglob(pattern))
            if matches:
                return str(matches[0])
        raise FileNotFoundError(f"No {label} file found in {directory}")

    files = {"tokens": first("tokens", ("tokens.txt",))}
    if spec.architecture in {"transducer", "online_transducer"}:
        files.update(
            encoder=first("encoder", ("*encoder*.int8.onnx", "*encoder*.onnx")),
            decoder=first("decoder", ("*decoder*.int8.onnx", "*decoder*.onnx")),
            joiner=first("joiner", ("*joiner*.int8.onnx", "*joiner*.onnx")),
        )
    else:
        files["model"] = first("model", ("model.int8.onnx", "*model*.int8.onnx", "model.onnx", "*.onnx"))
    return files


def create_recognizer(
    spec: SherpaModelSpec,
    files: dict[str, str],
    provider: str = "cpu",
    num_threads: int = 4,
    sample_rate: int = 16000,
    blank_penalty: float | None = None,
    decoding_method: str = "greedy_search",
    max_active_paths: int = 4,
):
    if spec.backend != "sherpa":
        raise ValueError(
            f"{spec.label} uses the {spec.backend} backend, not sherpa-onnx"
        )

    import sherpa_onnx

    provider = provider.strip().lower()
    if spec.devices and provider not in spec.devices:
        raise ValueError(f"{spec.label} is CPU-only; select CPU or choose another model")
    if spec.model_id == GIGAAM_V4_ID and sample_rate != 16000:
        raise ValueError("GigaAM v4 requires 16 kHz audio")
    if provider == "cuda":
        if "+cuda" not in str(getattr(sherpa_onnx, "__version__", "")).lower():
            raise RuntimeError(
                "STT GPU mode requires a CUDA-enabled sherpa-onnx wheel"
            )
    elif provider != "cpu":
        raise ValueError(f"Unsupported sherpa-onnx provider: {provider!r}")

    common = {
        "tokens": files["tokens"],
        "num_threads": num_threads,
        "provider": provider,
        "sample_rate": sample_rate,
        "feature_dim": spec.feature_dim,
        "decoding_method": decoding_method,
    }
    transducer_options = {
        **common,
        "blank_penalty": (
            spec.blank_penalty if blank_penalty is None else float(blank_penalty)
        ),
        "max_active_paths": max(1, int(max_active_paths)),
    }
    if spec.architecture == "online_transducer":
        return sherpa_onnx.OnlineRecognizer.from_transducer(
            encoder=files["encoder"],
            decoder=files["decoder"],
            joiner=files["joiner"],
            **transducer_options,
        )
    if spec.architecture == "transducer":
        return sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=files["encoder"],
            decoder=files["decoder"],
            joiner=files["joiner"],
            model_type=spec.model_type or "transducer",
            **transducer_options,
        )
    if spec.architecture == "paraformer":
        return sherpa_onnx.OfflineRecognizer.from_paraformer(
            paraformer=files["model"], **common
        )
    factory = getattr(sherpa_onnx.OfflineRecognizer, f"from_{spec.architecture}")
    return factory(model=files["model"], **common)
