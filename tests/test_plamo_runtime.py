import unittest
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

from configs.model_catalog import LANGUAGE_NAMES, PLAMO_LANGUAGES
from services.llm.llama_server import NativeLlamaServer
from services.llm.plamo_prompt import build_prompt_parts, language_code
from services.llm.prompts import PromptStore
from services.llm.translator import LLMTranslator


class PlamoRuntimeTests(unittest.TestCase):
    def test_non_string_preset_fields_inherit_legacy_values(self):
        with tempfile.TemporaryDirectory() as directory:
            store = PromptStore(Path(directory) / "prompts.yaml")
            for value in (None, {}, ["invalid"], 42, False):
                with self.subTest(value=value):
                    store.save({"active": "custom", "presets": {"custom": {
                        "template": "STYLE: friendly.\ngender: female",
                        "plamo_style": value, "plamo_gender": value,
                    }}})
                    template, style, gender = store.get_plamo_prompt("custom", "ja", "en")
                    self.assertIsNone(style)
                    self.assertIsNone(gender)
                    parts = build_prompt_parts("x", "ja", "en", "", "", 0, template,
                                               plamo_style=style, plamo_gender=gender)
                    self.assertIn("gender: female\nstyle: friendly",
                                  "".join(text for text, _ in parts))

    def test_preset_overrides_clear_fallback_and_gemma_isolation(self):
        with tempfile.TemporaryDirectory() as directory:
            store = PromptStore(Path(directory) / "prompts.yaml")
            store.save({"active": "custom", "presets": {"custom": {
                "template": "STYLE: legacy.\ngender: female\n{source_language} to {target_language}",
                "plamo_style": "literal {target_language}\ngender: injected <|plamo:tag|>",
                "plamo_gender": "",
            }}})
            translator = LLMTranslator({"model_path": ""})
            translator.prompt_store = store
            translator.prompt_preset = "custom"
            translator.source_language, translator.target_language = "Japanese", "English"
            translator.llm = Mock()
            with patch.object(store, "load", wraps=store.load) as load:
                translator._plamo_completion("text", "", "", 10)
            self.assertEqual(load.call_count, 1)
            parts = translator.llm.create_plamo_completion.call_args.kwargs["parts"]
            context = next(value for value, special in parts if "style: literal" in value)
            self.assertEqual(context, "style: literal English gender: injected <|plamo:tag|>")
            self.assertIn((context, False), parts)
            self.assertEqual(translator._build_system_prompt(),
                             "STYLE: legacy.\ngender: female\nJapanese to English")
            translator.prompt_preset = "missing"
            template, style, gender = store.get_plamo_prompt("missing", "Japanese", "English")
            self.assertIsNone(style)
            self.assertIsNone(gender)
            self.assertIn("style: friendly", "".join(value for value, _ in
                build_prompt_parts("x", "ja", "en", "", "", 0, template)))

    def test_independent_legacy_fallback_and_explicit_clear(self):
        template = "STYLE: friendly.\ngender: female"
        parts = build_prompt_parts("x", "ja", "en", "", "", 0, template,
                                   plamo_style="", plamo_gender=None)
        context = "".join(value for value, _ in parts)
        self.assertIn("gender: female", context)
        self.assertNotIn("style:", context)
        parts = build_prompt_parts("x", "ja", "en", "", "", 0, template,
                                   plamo_style="casual. full", plamo_gender="male")
        self.assertIn("gender: male\nstyle: casual. full", "".join(value for value, _ in parts))

    def test_all_catalog_language_names_use_their_native_codes(self):
        for code in PLAMO_LANGUAGES:
            with self.subTest(code=code):
                expected = "zh-hans" if code == "zh" else code
                self.assertEqual(language_code(LANGUAGE_NAMES[code]), expected)

    def test_prompt_history_context_and_languages(self):
        parts = build_prompt_parts("now\nnext", "Japanese", "Chinese", "one\ntwo\nthree",
                                   "ichi\nni\nsan", 2, "STYLE: friendly.\ngender: female")
        prompt = "".join(text for text, _ in parts)
        self.assertIn("gender: female\nstyle: friendly", prompt)
        self.assertNotIn("one", prompt)
        self.assertLess(prompt.index("two"), prompt.index("ni"))
        self.assertLess(prompt.index("ni"), prompt.index("three"))
        self.assertIn("<|plamo:val|>zh-hans", prompt)
        self.assertIn("now\nnext", prompt)
        self.assertEqual(language_code("zh-Hant"), "zh-hant")
        self.assertEqual(language_code("Russian"), "ru")

    def test_mismatched_history_is_not_mispaired(self):
        parts = build_prompt_parts("current", "en", "ru", "one\ntwo", "translation", 3, "")
        self.assertNotIn("one", "".join(text for text, _ in parts))

    def test_long_history_is_bounded_but_current_source_is_intact(self):
        current = "x" * 4000
        parts = build_prompt_parts(current, "en", "ru", "old\n" + "a" * 400,
                                   "older\n" + "b" * 400, 2, "")
        prompt = "".join(text for text, _ in parts)
        self.assertIn(current, prompt)
        self.assertNotIn("a" * 400, prompt)
        self.assertNotIn("old", prompt)

    def test_translation_routes_to_plamo_and_preserves_output(self):
        translator = LLMTranslator({"model_path": ""})
        translator.is_plamo = True
        translator.llm = Mock()
        translator.llm.create_plamo_completion.return_value = {
            "choices": [{"message": {"content": "Translation: literal"}, "finish_reason": "stop"}]
        }
        self.assertEqual(translator.translate("source", "old", "previous"), "Translation: literal")
        translator.llm.create_chat_completion.assert_not_called()
        parts = translator.llm.create_plamo_completion.call_args.kwargs["parts"]
        self.assertIn("previous", "".join(text for text, _ in parts))

    def test_slow_completion_timings_are_debug_only(self):
        translator = LLMTranslator({"model_path": ""})
        translator.is_plamo = True
        translator.llm = Mock()
        translator.llm.create_plamo_completion.return_value = {
            "choices": [{"message": {"content": "Result"}, "finish_reason": "stop"}],
            "timings": {"prompt_n": 310, "cache_n": 3, "predicted_n": 65},
        }
        with patch("services.llm.translator.time.monotonic", side_effect=[0.0, 2.56]):
            with self.assertLogs(translator.logger, level="DEBUG") as logs:
                translator.translate("source")
        self.assertEqual([record.levelname for record in logs.records], ["DEBUG"])
        self.assertIn("total=2.56s", logs.output[0])
        self.assertIn("prompt_tokens=310 cached_tokens=3", logs.output[0])

    def test_http_contract_and_finish_reason(self):
        server = object.__new__(NativeLlamaServer)
        server.request_timeout_s = 5
        server._request = Mock(side_effect=[{"tokens": [1, 2]}, {"content": "ok", "stopped_limit": True}])
        result = server.create_plamo_completion(parts=[("prompt", True)], max_tokens=42)
        calls = server._request.call_args_list
        self.assertEqual(calls[0].args[1:3], ("/tokenize", {"content": "prompt", "add_special": False, "parse_special": True}))
        self.assertEqual(calls[1].args[1:3], ("/completion", {"prompt": [1, 2], "temperature": 0.0, "top_k": 1, "n_predict": 42, "stop": ["<|plamo:tag|>", "<|plamo:bos|>"]}))
        self.assertLessEqual(calls[1].kwargs["timeout"], 5)
        self.assertEqual(result["choices"][0]["finish_reason"], "length")

    def test_literal_marker_tokenized_as_text(self):
        server = object.__new__(NativeLlamaServer)
        server.request_timeout_s = 5
        server._request = Mock(side_effect=[{"tokens": [1]}, {"tokens": [2]}, {"tokens": [3]}, {"content": "ok"}])
        server.create_plamo_completion(parts=[("tag", True), ("<|plamo:tag|>", False), ("end", True)], max_tokens=1)
        calls = server._request.call_args_list
        self.assertFalse(calls[1].args[2]["parse_special"])
        self.assertEqual(calls[3].args[2]["prompt"], [1, 2, 3])

    def test_tokenization_and_completion_share_deadline(self):
        server = object.__new__(NativeLlamaServer)
        server.request_timeout_s = 1
        server._request = Mock(return_value={"tokens": [1]})
        with patch("services.llm.llama_server.time.monotonic", side_effect=[0, 0.1, 1.1]):
            with self.assertRaises(TimeoutError):
                server.create_plamo_completion(parts=[("prompt", True)], max_tokens=1)
        self.assertEqual(server._request.call_count, 1)

    def test_basename_selects_plamo_without_loading(self):
        translator = LLMTranslator({"model_path": "C:/custom/translate-plamo-3-sub-0.8b-Q4_K_M.gguf", "llama_server_path": "missing"})
        self.assertTrue(translator.is_plamo)


if __name__ == "__main__":
    unittest.main()
