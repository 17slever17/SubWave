from copy import deepcopy
from dataclasses import replace
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from configs.model_catalog import (
    TRANSLATION_MODELS,
    capabilities,
    compatible_translation_models,
    validate_runtime_config,
)
from services.stt.models import (
    CUDA_DEFAULT_MODEL_BY_LANGUAGE,
    DEFAULT_MODEL_BY_LANGUAGE,
    SHERPA_MODELS,
    create_recognizer,
    get_sherpa_model,
    model_options,
    models_for_language,
    resolve_model_files,
)


class TestModelCompatibility(unittest.TestCase):
    def test_cpu_and_cuda_auto_defaults_are_provider_specific(self):
        ultra = "native-parakeet-ultra-q8_0"
        legacy_european = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
        unified_english = "sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-non-streaming"

        self.assertEqual(DEFAULT_MODEL_BY_LANGUAGE["de"], ultra)
        self.assertEqual(get_sherpa_model("auto", "de", provider="cpu").model_id, ultra)
        self.assertEqual(CUDA_DEFAULT_MODEL_BY_LANGUAGE["de"], legacy_european)
        self.assertEqual(
            get_sherpa_model("auto", "de", provider="cuda").model_id,
            legacy_european,
        )
        self.assertEqual(get_sherpa_model("auto", "en", provider="cpu").model_id, ultra)
        self.assertEqual(
            get_sherpa_model("auto", "en", provider="cuda").model_id,
            unified_english,
        )
        self.assertEqual(
            get_sherpa_model("auto", "ru", provider="cpu").model_id,
            "sherpa-onnx-nemo-ctc-giga-am-v4-russian-int8",
        )
        legacy_ru = "sherpa-onnx-nemo-transducer-punct-giga-am-v3-russian-2025-12-16"
        v4 = DEFAULT_MODEL_BY_LANGUAGE["ru"]
        self.assertEqual(get_sherpa_model("auto", "ru", provider="cuda").model_id, v4)
        self.assertEqual(get_sherpa_model(legacy_ru, "ru").model_id, DEFAULT_MODEL_BY_LANGUAGE["ru"])
        self.assertEqual(get_sherpa_model(legacy_ru, "ru", "cuda").model_id, v4)
        self.assertEqual(get_sherpa_model(v4, "ru", "cuda").model_id, v4)
        self.assertEqual(
            get_sherpa_model("auto", "ja", provider="cpu").model_id,
            "sherpa-onnx-nemo-parakeet-tdt_ctc-0.6b-ja-35000-int8",
        )

    def test_native_language_defaults_and_yue_prompt_hint(self):
        fun_asr = "native-fun-asr-nano-q8_0"
        sensevoice = "native-sensevoice-small-q8_0"

        self.assertEqual(get_sherpa_model("auto", "zh").model_id, fun_asr)
        self.assertEqual(get_sherpa_model("auto", "cmn").model_id, fun_asr)
        self.assertEqual(get_sherpa_model("auto", "yue").model_id, fun_asr)
        self.assertEqual(get_sherpa_model("auto", "yue").prompt_language, "zh")
        self.assertEqual(get_sherpa_model(fun_asr, "zh").prompt_language, "zh")
        self.assertEqual(get_sherpa_model(fun_asr, "en").prompt_language, "")
        self.assertEqual(get_sherpa_model(fun_asr, "ja").prompt_language, "")
        self.assertEqual(get_sherpa_model("auto", "ko").model_id, sensevoice)
        self.assertEqual(
            get_sherpa_model("auto", "ja").model_id,
            "sherpa-onnx-nemo-parakeet-tdt_ctc-0.6b-ja-35000-int8",
        )
        self.assertEqual(
            get_sherpa_model("auto", "zh", provider="cuda").model_id,
            "sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03",
        )
        with self.assertRaisesRegex(ValueError, "CPU-only"):
            get_sherpa_model(fun_asr, "zh", provider="cuda")

    def test_transcribe_catalog_entries_match_pinned_download_manifest(self):
        manifest = json.loads(
            (Path(__file__).parents[1] / "services/stt/native_models.json").read_text(
                encoding="utf-8"
            )
        )["models"]
        specs = {
            spec["value"]: spec
            for spec in model_options()
            if spec["value"].startswith("native-")
        }
        expected = {
            "native-parakeet-ultra-q8_0",
            "native-parakeet-unified-en-q8_0",
            "native-fun-asr-nano-q8_0",
            "native-sensevoice-small-q8_0",
            "native-granite-turboctc-q8_0",
        }
        self.assertEqual(set(specs), expected)
        self.assertEqual(set(manifest), expected)
        self.assertNotIn("native-parakeet-redux-packed", specs)
        self.assertNotIn("native-parakeet-redux-packed", manifest)
        for model_id in expected:
            self.assertEqual(specs[model_id]["model_file"], manifest[model_id]["model_file"])
        ultra = specs["native-parakeet-ultra-q8_0"]
        self.assertEqual(ultra["backend"], "transcribe_cpp")
        self.assertEqual(
            ultra["model_file"],
            "native_asr/transcribe/parakeet-ultra-Q8_0.gguf",
        )
        ultra_manifest = manifest["native-parakeet-ultra-q8_0"]
        self.assertEqual(
            ultra_manifest["url"],
            "https://huggingface.co/handy-computer/parakeet-ultra-gguf/resolve/"
            "a1539be1b849ea7463b88343e5277b373d0c4ea9/parakeet-ultra-Q8_0.gguf",
        )
        self.assertEqual(
            ultra_manifest["revision"],
            "a1539be1b849ea7463b88343e5277b373d0c4ea9",
        )
        self.assertEqual(ultra_manifest["size_bytes"], 740363168)
        self.assertEqual(
            ultra_manifest["sha256"],
            "007a59761e9258779f189df396b50d12b83bb5b79e66df4b955c230d2f2a0a59",
        )
        granite = manifest["native-granite-turboctc-q8_0"]
        self.assertTrue(granite["downloadable"])
        self.assertTrue(specs["native-granite-turboctc-q8_0"]["downloadable"])
        self.assertEqual(granite["model_file"], "native_asr/transcribe/granite-speech-5.0-470m-turboctc-Q8_0.gguf")
        self.assertEqual(granite["revision"], "62f64d9d5ad35989b06caf199cafe7155944a22b")
        self.assertEqual(granite["size_bytes"], 505663136)
        self.assertEqual(granite["sha256"], "f3efdc05b85b3a764bb5bb7022e69f61cafcecc11605c881c6396a6ed07ec91b")

    def test_hidden_legacy_model_ids_still_resolve(self):
        model_id = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
        self.assertEqual(get_sherpa_model(model_id, "de").model_id, model_id)
        with tempfile.TemporaryDirectory() as temp_dir:
            option = next(
                model for model in model_options(Path(temp_dir))
                if model["value"] == model_id
            )
        self.assertFalse(option["visible"])

    def test_fresh_install_exposes_downloadable_stt_languages_and_models(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            result = capabilities(Path(temp_dir))

        self.assertTrue({"en", "es", "ja"}.issubset(result["source_languages"]))
        self.assertTrue(result["stt_models"])
        self.assertTrue(all(not model["installed"] for model in result["stt_models"]))

    def test_chinese_dialect_aliases_do_not_create_language_codes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            result = capabilities(Path(temp_dir))
        languages = {language["value"] for language in result["languages"]}
        chinese = next(language for language in result["languages"] if language["value"] == "zh")

        self.assertTrue(
            {"yue", "nan", "hak", "hsn", "cjy", "wuu"}.issubset(
                set(chinese["search_terms"])
            )
        )
        self.assertTrue({"nan", "hak", "hsn", "cjy", "wuu"}.isdisjoint(languages))

    def test_native_model_is_not_ready_from_weights_alone_when_runtime_is_missing(self):
        spec = get_sherpa_model("native-parakeet-ultra-q8_0", "de")
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "models"
            model_path = root / spec.model_file
            model_path.parent.mkdir(parents=True)
            model_path.write_bytes(b"GGUF")

            option = next(
                model for model in model_options(root)
                if model["value"] == spec.model_id
            )
            self.assertTrue(option["weights_installed"])
            self.assertFalse(option["runtime_available"])
            self.assertFalse(option["ready"])
            self.assertFalse(option["installed"])
            self.assertEqual(resolve_model_files(spec, root), {"model": str(model_path)})

            runtime = root.parent / "runtime/native_asr/transcribe/rt_asr_transcribe.dll"
            runtime.parent.mkdir(parents=True)
            runtime.write_bytes(b"dll")
            option = next(
                model for model in model_options(root)
                if model["value"] == spec.model_id
            )
            self.assertFalse(option["runtime_available"])

            manifest = runtime.parent / "build_manifest.json"
            manifest.write_text(
                json.dumps({"runtime_dependencies": ["libwinpthread-1.dll"]}),
                encoding="utf-8",
            )
            option = next(
                model for model in model_options(root)
                if model["value"] == spec.model_id
            )
            self.assertFalse(option["runtime_available"])
            (runtime.parent / "libwinpthread-1.dll").write_bytes(b"dependency")
            option = next(
                model for model in model_options(root)
                if model["value"] == spec.model_id
            )
            self.assertTrue(option["ready"])
            self.assertTrue(option["installed"])

    def test_native_build_manifest_nested_sidecars_gate_runtime_readiness(self):
        spec = get_sherpa_model("native-parakeet-ultra-q8_0", "de")
        runtime_sidecars = ["asr-support.dll", "asr-math.dll"]
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "models"
            weight = root / spec.model_file
            weight.parent.mkdir(parents=True)
            weight.write_bytes(b"GGUF")

            runtime_dir = root.parent / "runtime/native_asr/transcribe"
            runtime_dir.mkdir(parents=True)
            (runtime_dir / "rt_asr_transcribe.dll").write_bytes(b"dll")
            (runtime_dir / "build_manifest.json").write_text(
                json.dumps({"build": {"runtime_dependencies": runtime_sidecars}}),
                encoding="utf-8",
            )
            option = next(
                model for model in model_options(root)
                if model["value"] == spec.model_id
            )
            self.assertTrue(option["weights_installed"])
            self.assertFalse(option["runtime_available"])
            self.assertFalse(option["ready"])

            (runtime_dir / "build_manifest.json").write_text(
                json.dumps({
                    "runtime_dependencies": [],
                    "build": {"runtime_dependencies": runtime_sidecars},
                }),
                encoding="utf-8",
            )
            option = next(
                model for model in model_options(root)
                if model["value"] == spec.model_id
            )
            self.assertFalse(option["runtime_available"])

            for sidecar in runtime_sidecars:
                (runtime_dir / sidecar).write_bytes(b"dependency")
            option = next(
                model for model in model_options(root)
                if model["value"] == spec.model_id
            )
            self.assertTrue(option["runtime_available"])
            self.assertTrue(option["ready"])

    def test_native_recognizer_cannot_be_created_by_the_sherpa_factory(self):
        native = get_sherpa_model("native-parakeet-ultra-q8_0", "de")
        with self.assertRaisesRegex(ValueError, "not sherpa-onnx"):
            create_recognizer(native, {"model": "model.gguf"})

    def test_unknown_saved_model_is_rejected_without_rewriting_config(self):
        for model_id in ("native-parakeet-redux-packed", "unknown-asr-model"):
            with self.subTest(model_id=model_id):
                config = {
                    "language": "en",
                    "stt": {"sherpa_model_id": model_id},
                    "translation": {
                        "model_path": "models/custom-translator.gguf",
                        "target_language": "ru",
                        "device": "gpu",
                    },
                }
                original = deepcopy(config)
                with self.assertRaisesRegex(ValueError, f"Unknown ASR model: '{model_id}'"):
                    get_sherpa_model(model_id, "en")
                with self.assertRaisesRegex(ValueError, f"Unknown ASR model: '{model_id}'"):
                    validate_runtime_config(config)
                self.assertEqual(config, original)

    def test_known_model_and_auto_validation_messages_are_preserved(self):
        unified = "native-parakeet-unified-en-q8_0"
        cases = (
            (unified, "de", "cpu", f"STT model '{unified}' does not support 'de'"),
            (unified, "de", "cuda", f"STT model '{unified}' does not support 'de'"),
            (unified, "en", "cuda", "CPU-only"),
            (unified, "en", "invalid", "Unsupported STT device: 'invalid'"),
            ("auto", "xx", "cpu", "No STT model supports source language 'xx'"),
        )
        for model_id, source, provider, message in cases:
            with self.subTest(model_id=model_id, source=source, provider=provider):
                config = {
                    "language": source,
                    "stt": {
                        "sherpa_model_id": model_id,
                        "sherpa_onnx_provider": provider,
                    },
                    "translation": {
                        "model_path": "models/custom-translator.gguf",
                        "target_language": "ru",
                        "device": "gpu",
                    },
                }
                original = deepcopy(config)
                with self.assertRaisesRegex(ValueError, message):
                    validate_runtime_config(config)
                self.assertEqual(config, original)

    def test_missing_native_model_error_shows_both_supported_cli_forms(self):
        native = get_sherpa_model("native-fun-asr-nano-q8_0", "zh")
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaises(FileNotFoundError) as raised:
                resolve_model_files(native, Path(temp_dir) / "models")

        message = str(raised.exception)
        self.assertIn("python -m scripts.download_native_asr_models", message)
        self.assertIn("python scripts/download_native_asr_models.py", message)

    def test_english_has_specialized_and_multilingual_stt(self):
        model_ids = {model.model_id for model in models_for_language("en")}
        self.assertIn(
            "sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-non-streaming",
            model_ids,
        )
        self.assertIn("sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8", model_ids)

    def test_spanish_has_alternative_recognizers(self):
        model_ids = {model.model_id for model in models_for_language("es")}
        self.assertIn("native-parakeet-ultra-q8_0", model_ids)
        self.assertIn("native-granite-turboctc-q8_0", model_ids)

    def test_visible_model_ids_and_order_for_every_menu_language(self):
        ultra = "native-parakeet-ultra-q8_0"
        granite = "native-granite-turboctc-q8_0"
        sensevoice = "native-sensevoice-small-q8_0"
        fun_asr = "native-fun-asr-nano-q8_0"
        expected = {
            language: [ultra] for language in (
                "bg", "hr", "cs", "da", "nl", "et", "fi", "el", "hu",
                "lv", "lt", "mt", "pl", "ro", "sk", "sl", "sv", "uk",
            )
        }
        expected.update({language: [ultra, granite] for language in ("fr", "de", "es", "pt", "it")})
        expected.update({
            "en": [ultra, "native-parakeet-unified-en-q8_0", granite],
            "ru": ["sherpa-onnx-nemo-ctc-giga-am-v4-russian-int8"],
            "ja": ["sherpa-onnx-nemo-parakeet-tdt_ctc-0.6b-ja-35000-int8", granite, sensevoice],
            "ko": [sensevoice],
            "zh": [fun_asr], "cmn": [fun_asr], "yue": [fun_asr],
            "th": ["sherpa-onnx-zipformer-thai-2024-06-20"],
            "vi": ["sherpa-onnx-zipformer-vi-int8-2025-04-20", "sherpa-onnx-zipformer-vi-30M-int8-2026-02-09"],
            "bn": ["sherpa-onnx-streaming-zipformer-bn-vosk-2026-02-09"],
            "wu": ["sherpa-onnx-wenetspeech-wu-u2pp-conformer-ctc-zh-int8-2026-02-03"],
            "wuu": ["sherpa-onnx-wenetspeech-wu-u2pp-conformer-ctc-zh-int8-2026-02-03"],
        })
        options = [model for model in model_options() if model["visible"]]
        self.assertEqual({language for model in options for language in model["languages"]}, set(expected))
        ranks = {"better": 0, "alternative": 1, "faster": 2}
        for language, ids in expected.items():
            with self.subTest(language=language):
                models = [model for model in options if language in model["languages"]]
                self.assertEqual([model["value"] for model in models], ids)
                tiers = [ranks[model["selection_tier"]] for model in models]
                self.assertEqual(tiers, sorted(tiers))

    def test_menu_assignment_does_not_change_technical_recognition_support(self):
        cases = {
            "native-fun-asr-nano-q8_0": (("zh", "cmn", "yue"), ("en", "ja")),
            "native-sensevoice-small-q8_0": (("ja", "ko"), ("en", "zh", "cmn", "yue")),
            "native-parakeet-ultra-q8_0": (None, ("ru",)),
        }
        options = {model["value"]: model for model in model_options()}
        for model_id, (menu_languages, custom_languages) in cases.items():
            if menu_languages is not None:
                self.assertEqual(options[model_id]["languages"], list(menu_languages))
            for language in custom_languages:
                with self.subTest(model=model_id, language=language):
                    self.assertNotIn(language, options[model_id]["languages"])
                    self.assertIn(language, options[model_id]["recognition_languages"])
                    self.assertIn(language, get_sherpa_model(model_id, language).languages)
                    self.assertIn(model_id, {model.model_id for model in models_for_language(language)})
                    config = {
                        "language": language,
                        "stt": {"sherpa_model_id": model_id, "sherpa_onnx_provider": "cpu"},
                        "translation": {"model_path": "models/custom.gguf", "target_language": "de"},
                    }
                    original = deepcopy(config)
                    validate_runtime_config(config)
                    self.assertEqual(config, original)

    def test_menu_sort_uses_explicit_tiers_not_display_labels(self):
        expected = [model["value"] for model in model_options()]
        with patch("services.stt.models.SHERPA_MODELS", tuple(
            replace(spec, label="No ranking words here") for spec in SHERPA_MODELS
        )):
            self.assertEqual([model["value"] for model in model_options()], expected)
        for spec in SHERPA_MODELS:
            self.assertIn(spec.selection_tier, {"better", "alternative", "faster"})
            if spec.selection_languages is not None:
                self.assertLessEqual(set(spec.selection_languages), set(spec.languages))

    def test_retired_models_are_unknown_and_absent_from_capabilities(self):
        retired = (
            "sherpa-onnx-orukeet-v0.1.0-int8",
            "sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-1120ms-2026-06-11",
            "sherpa-onnx-nemo-fast-conformer-ctc-es-1424-int8",
            "sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01",
        )
        ids = {model["value"] for model in capabilities(Path("models"))["stt_models"]}
        for model_id in retired:
            with self.subTest(model=model_id):
                self.assertNotIn(model_id, ids)
                with self.assertRaisesRegex(ValueError, "Unknown ASR model"):
                    get_sherpa_model(model_id, "en")
                config = {
                    "language": "en",
                    "stt": {"sherpa_model_id": model_id},
                    "translation": {"model_path": "models/custom.gguf", "target_language": "ru"},
                }
                original = deepcopy(config)
                with self.assertRaisesRegex(ValueError, "Unknown ASR model"):
                    validate_runtime_config(config)
                self.assertEqual(config, original)

    def test_hidden_sherpa_models_keep_cuda_defaults_and_explicit_support(self):
        expected = {
            "en": "sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-non-streaming",
            "es": "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
            "de": "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
            "zh": "sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03",
            "cmn": "sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03",
            "yue": "sherpa-onnx-wenetspeech-yue-u2pp-conformer-ctc-zh-en-cantonese-int8-2025-09-10",
        }
        for language, model_id in expected.items():
            with self.subTest(language=language):
                spec = get_sherpa_model("auto", language, provider="cuda")
                self.assertEqual(spec.model_id, model_id)
                self.assertEqual(spec.backend, "sherpa")
                self.assertFalse(spec.visible)
                config = {
                    "language": language,
                    "stt": {"sherpa_model_id": model_id, "sherpa_onnx_provider": "cuda"},
                    "translation": {"model_path": "models/custom.gguf", "target_language": "ru"},
                }
                original = deepcopy(config)
                with patch.dict(sys.modules, {"sherpa_onnx": types.SimpleNamespace(__version__="1.0+cuda")}):
                    validate_runtime_config(config)
                self.assertEqual(config, original)
        for model_id in ("sherpa-onnx-parakeet-ultra-int8", "sherpa-onnx-paraformer-zh-int8-2025-10-07"):
            spec = get_sherpa_model(model_id, "es" if "ultra" in model_id else "zh", provider="cuda")
            self.assertFalse(spec.visible)
            self.assertEqual(spec.backend, "sherpa")

    def test_english_parakeet_uses_tuned_blank_penalty(self):
        model = get_sherpa_model("auto", "en", provider="cuda")
        self.assertEqual(model.blank_penalty, 0.3)

    def test_english_parakeet_passes_tuned_blank_penalty_to_sherpa(self):
        offline_recognizer = types.SimpleNamespace(
            from_transducer=MagicMock(return_value=object())
        )
        fake_sherpa = types.SimpleNamespace(
            __version__="1.0",
            OfflineRecognizer=offline_recognizer,
        )
        model = get_sherpa_model("auto", "en", provider="cuda")
        files = {
            "encoder": "encoder.onnx",
            "decoder": "decoder.onnx",
            "joiner": "joiner.onnx",
            "tokens": "tokens.txt",
        }

        with patch.dict(sys.modules, {"sherpa_onnx": fake_sherpa}):
            create_recognizer(model, files)

        self.assertEqual(
            offline_recognizer.from_transducer.call_args.kwargs["blank_penalty"],
            0.3,
        )

    def test_bulgarian_is_supported_by_both_gemma_sizes(self):
        models = compatible_translation_models("bg", "ru")
        self.assertEqual(sum(model["family"] == "gemma" for model in models), 2)
        self.assertIn("plamo", {model["family"] for model in models})

    def test_plamo_language_coverage_is_conservative(self):
        model = next(model for model in TRANSLATION_MODELS if model["family"] == "plamo")
        self.assertTrue({"en", "ru", "zh", "zh-hant"} <= model["languages"])
        self.assertTrue({"yue", "wu", "wuu"}.isdisjoint(model["languages"]))
        self.assertNotIn(model, compatible_translation_models("yue", "en"))
        config = {"language": "en", "stt": {"sherpa_model_id": "auto"},
                  "translation": {"model_path": model["value"], "target_language": "yue", "device": "cpu"}}
        with self.assertRaisesRegex(ValueError, "does not support"):
            validate_runtime_config(config)

    def test_german_auto_selects_multilingual_parakeet(self):
        model = get_sherpa_model("auto", "de", provider="cuda")
        self.assertEqual(model.model_id, "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8")

    def test_custom_gguf_is_allowed_for_developers(self):
        config = {
            "language": "en",
            "stt": {"sherpa_model_id": "auto"},
            "translation": {
                "model_path": "models/custom-translator-Q4_K_M.gguf",
                "target_language": "ru",
                "device": "gpu",
            },
        }
        validate_runtime_config(config)

    def test_retired_gigaam_selection_validates_as_auto(self):
        config = {
            "language": "ru",
            "stt": {"sherpa_model_id": "sherpa-onnx-nemo-transducer-punct-giga-am-v3-russian-2025-12-16"},
            "translation": {"model_path": "models/custom-translator-Q4_K_M.gguf", "target_language": "en", "device": "gpu"},
        }
        with patch.dict(sys.modules, {"sherpa_onnx": types.SimpleNamespace(__version__="1.13.8+cuda")}):
            for provider in ("cpu", "cuda"):
                config["stt"]["sherpa_onnx_provider"] = provider
                validate_runtime_config(config)

    def test_non_gguf_custom_model_is_rejected(self):
        config = {
            "language": "en",
            "stt": {"sherpa_model_id": "auto"},
            "translation": {
                "model_path": "models/custom-model.bin",
                "target_language": "ru",
                "device": "gpu",
            },
        }
        with self.assertRaisesRegex(ValueError, "custom .gguf"):
            validate_runtime_config(config)

    def test_translate_gemma_japanese_to_russian_is_valid(self):
        config = {
            "language": "ja",
            "stt": {"sherpa_model_id": "auto"},
            "translation": {
                "model_path": "models/translate_gemma4_sub-E4B-Q4_K_XL.gguf",
                "target_language": "Russian",
                "device": "gpu",
            },
        }
        validate_runtime_config(config)

    def test_absolute_translate_gemma_path_is_valid(self):
        config = {
            "language": "en",
            "stt": {"sherpa_model_id": "auto"},
            "translation": {
                "model_path": (
                    r"C:\models\translate_gemma4_sub-E2B-Q4_K_XL.gguf"
                ),
                "target_language": "ru",
                "device": "gpu",
            },
        }
        validate_runtime_config(config)

    def test_bundled_translation_models_are_exposed(self):
        self.assertEqual(
            {model["value"] for model in TRANSLATION_MODELS},
            {
                "models/translate_gemma4_sub-E4B-Q4_K_XL.gguf",
                "models/translate_gemma4_sub-E2B-Q4_K_XL.gguf",
                "models/translate-plamo-3-sub-0.8b-Q4_K_M.gguf",
            },
        )

    def test_rejects_unsafe_runtime_numeric_values(self):
        base = {
            "language": "en",
            "audio": {
                "browser_audio_port": 8766,
                "sampling_rate": 16000,
                "buffer_max_chunks": 1024,
            },
            "overlay": {"browser_bridge_port": 8765},
            "stt": {
                "sherpa_model_id": "auto",
                "sherpa_onnx_provider": "cpu",
                "process_interval_s": 2,
                "chunk_size_ms": 60,
                "max_phrase_s": 10,
            },
            "translation": {
                "model_path": "models/custom-translator.gguf",
                "target_language": "ru",
                "device": "gpu",
                "n_batch": 256,
                "max_tokens": 128,
                "mtp_n": 1,
            },
        }
        invalid_values = (
            ("translation", "n_batch", 0),
            ("translation", "max_tokens", -1),
            ("translation", "mtp_n", 0),
            ("translation", "n_ctx", 0),
            ("translation", "context_subtitles", 6),
            ("audio", "browser_audio_port", 70000),
            ("audio", "buffer_max_chunks", 0),
            ("audio", "input_gain", -1),
            ("overlay", "opacity", 2),
            ("stt", "process_interval_s", 0),
            ("stt", "max_phrase_s", 1),
        )
        for section, key, value in invalid_values:
            with self.subTest(section=section, key=key, value=value):
                config = {
                    **base,
                    section: {**base[section], key: value},
                }
                with self.assertRaisesRegex(ValueError, key):
                    validate_runtime_config(config)

    def test_runtime_modes_are_validated(self):
        base = {
            "language": "en",
            "overlay": {
                "mode": "browser",
                "browser_bridge_port": 8765,
            },
            "audio": {
                "capture_mode": "browser_tab",
                "browser_audio_port": 8766,
                "sampling_rate": 16000,
                "buffer_max_chunks": 1024,
            },
            "stt": {
                "sherpa_model_id": "auto",
                "sherpa_onnx_provider": "cpu",
                "process_interval_s": 2,
                "chunk_size_ms": 60,
                "max_phrase_s": 10,
            },
            "translation": {
                "model_path": "models/custom-translator.gguf",
                "target_language": "ru",
                "device": "gpu",
            },
        }
        for section, key, value in (
            ("audio", "capture_mode", "system_magic"),
            ("overlay", "mode", "floating_magic"),
        ):
            with self.subTest(section=section, key=key):
                config = {
                    **base,
                    section: {**base[section], key: value},
                }
                with self.assertRaises(ValueError):
                    validate_runtime_config(config)


if __name__ == "__main__":
    unittest.main()
