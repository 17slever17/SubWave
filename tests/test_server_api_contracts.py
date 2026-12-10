from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock
from unittest.mock import patch

from fastapi.testclient import TestClient

from server import app as app_module
from server.config_service import ConfigService
from services.llm.prompts import PromptStore


class ServerApiContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.service = ConfigService(
            root / "config.yaml",
            root / "config.reset.yaml",
        )
        self.service.ensure_current_config()
        self.service.ensure_reset_baseline()
        self.service.patch(
            {
                "language": "en",
                "translation": {
                    "model_path": "models/custom.gguf",
                    "target_language": "Russian",
                },
            }
        )
        self.client = TestClient(app_module.app)

    def tearDown(self) -> None:
        self.client.close()
        self.temp_dir.cleanup()

    def test_potato_preset_resolves_language_pair_without_changing_saved_config_on_list(self):
        plamo = "models/translate-plamo-3-sub-0.8b-Q4_K_M.gguf"
        gemma = "models/translate_gemma4_sub-E2B-Q4_K_XL.gguf"
        with (
            patch.object(app_module, "config_service", self.service),
            patch.object(app_module, "_push_overlay_preview"),
        ):
            for target, expected in (("ru", plamo), ("yue", gemma)):
                with self.subTest(target=target):
                    self.service.patch({"translation": {
                        "target_language": target, "model_path": "models/custom.gguf",
                    }})
                    before = self.service.read()["_hash"]
                    listed = self.client.get("/api/presets").json()["presets"]
                    potato = next(item for item in listed if item["id"] == "potato")
                    self.assertEqual(potato["patch"]["translation"]["model_path"], expected)
                    self.assertEqual(self.service.read()["_hash"], before)
                    response = self.client.post("/api/presets/apply", json={"id": "potato"})
                    self.assertEqual(response.status_code, 200, response.text)
                    result = response.json()
                    self.assertEqual(result["preset"], potato)
                    translation = result["config"]["translation"]
                    self.assertEqual(translation["model_path"], expected)
                    self.assertEqual(translation["device"], "cpu")
                    self.assertEqual(translation["n_gpu_layers"], 0)
                    self.assertFalse(translation["mtp_enabled"])

            for preset_id, expected in (
                ("max", "models/translate_gemma4_sub-E4B-Q4_K_XL.gguf"),
                ("medium", gemma),
            ):
                response = self.client.post("/api/presets/apply", json={"id": preset_id})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()["config"]["translation"]["model_path"], expected)
                self.assertEqual(response.json()["config"]["translation"]["device"], "gpu")

    def test_config_endpoints_reject_non_objects_instead_of_crashing(self):
        with patch.object(app_module, "config_service", self.service):
            response = self.client.post("/api/config", json=["not", "an", "object"])
            patch_response = self.client.post(
                "/api/config/patch",
                json={"patch": ["not", "an", "object"]},
            )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(patch_response.status_code, 400)

    def test_patch_persists_mtp_and_normalizes_context(self):
        with (
            patch.object(app_module, "config_service", self.service),
            patch.object(app_module, "validate_runtime_config"),
            patch.object(app_module, "_push_overlay_preview"),
        ):
            response = self.client.post(
                "/api/config/patch",
                json={
                    "patch": {
                        "translation": {
                            "mtp_enabled": False,
                            "mtp_model_path": r"D:\draft.gguf",
                            "mtp_n": 3,
                            "context_subtitles": 99,
                        }
                    }
                },
            )

        self.assertEqual(response.status_code, 200)
        translation = response.json()["config"]["translation"]
        self.assertFalse(translation["mtp_enabled"])
        self.assertEqual(translation["mtp_model_path"], r"D:\draft.gguf")
        self.assertEqual(translation["mtp_n"], 3)
        self.assertEqual(translation["context_subtitles"], 5)
        self.assertEqual(translation["n_ctx"], 1344)

    def test_validation_error_is_exposed_as_conflict_without_writing(self):
        before = self.service.read()["_hash"]
        with (
            patch.object(app_module, "config_service", self.service),
            patch.object(
                app_module,
                "validate_runtime_config",
                side_effect=ValueError("unsupported direction"),
            ),
        ):
            response = self.client.post(
                "/api/config/patch",
                json={"patch": {"language": "unsupported"}},
            )

        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json()["detail"], "unsupported direction")
        self.assertEqual(self.service.read()["_hash"], before)

    def test_overlay_preview_accepts_only_live_overlay_fields(self):
        captured = []
        with (
            patch.object(app_module, "config_service", self.service),
            patch.object(
                app_module,
                "_push_overlay_preview",
                side_effect=captured.append,
            ),
        ):
            response = self.client.post(
                "/api/config/overlay-preview",
                json={
                    "opacity": 0.5,
                    "font_size": 30,
                    "unknown": "must-not-pass",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(captured[0]["overlay"]["opacity"], 0.5)
        self.assertEqual(captured[0]["overlay"]["font_size"], 30)
        self.assertNotIn("unknown", captured[0]["overlay"])

    def test_unknown_preset_and_reset_section_have_stable_status_codes(self):
        with patch.object(app_module, "config_service", self.service):
            preset = self.client.post(
                "/api/presets/apply",
                json={"id": "does-not-exist"},
            )
            reset = self.client.post(
                "/api/config/reset-section",
                json={"section": "does-not-exist"},
            )

        self.assertEqual(preset.status_code, 404)
        self.assertEqual(reset.status_code, 404)

    def test_prompt_can_be_saved_before_its_stt_model_is_downloaded(self):
        prompt_store = PromptStore(Path(self.temp_dir.name) / "prompts.yaml")
        prompt_store.ensure_exists()
        payload = prompt_store.load()
        payload["presets"]["custom_spanish"] = {
            "name": "Shiro1213312",
            "source_language": "es",
            "target_language": "Russian",
            "template": "Translate Spanish subtitles into Russian.",
        }
        payload["active"] = "custom_spanish"

        with patch.object(app_module, "prompt_store", prompt_store):
            response = self.client.post("/api/prompts", json=payload)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["active"], "custom_spanish")

    def test_prompt_api_preserves_separate_plamo_fields_across_reload(self):
        prompt_store = PromptStore(Path(self.temp_dir.name) / "prompts.yaml")
        payload = prompt_store.load()
        gemma_template = payload["presets"]["ja_to_en"]["template"]
        payload["presets"]["ja_to_en"].update(plamo_style="casual", plamo_gender="")

        with patch.object(app_module, "prompt_store", prompt_store):
            saved = self.client.post("/api/prompts", json=payload)
            self.assertEqual(saved.status_code, 200)
            preset = self.client.get("/api/prompts").json()["presets"]["ja_to_en"]
            self.assertEqual(preset["template"], gemma_template)
            self.assertEqual(preset["plamo_style"], "casual")
            self.assertEqual(preset["plamo_gender"], "")
            reset = self.client.post("/api/prompts/reset", json={"id": "ja_to_en"})

        self.assertEqual(reset.status_code, 200)
        self.assertNotIn("plamo_style", reset.json()["presets"]["ja_to_en"])

    def test_model_status_uses_configured_stt_provider(self):
        config = self.service.read()
        config["language"] = "de"
        config["stt"].update(sherpa_model_id="auto", sherpa_onnx_provider="cuda")
        self.service.write(config)
        with patch.object(app_module, "config_service", self.service):
            response = self.client.get("/api/models/status")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            Path(response.json()["stt"]["path"]).name,
            "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
        )

    def test_frontend_root_redirects_to_control(self):
        response = self.client.get("/", follow_redirects=False)
        self.assertEqual(response.status_code, 307)
        self.assertEqual(response.headers["location"], "/control")

    def test_status_identifies_backend_for_extension_port_discovery(self):
        with patch.object(app_module, "config_service", self.service):
            response = self.client.get("/api/status?client=extension")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["service"], "realtime-translator")
        self.assertGreater(app_module._extension_last_seen, 0)

    def test_status_allows_chromium_extension_origin(self):
        origin = "chrome-extension://abcdefghijklmnopabcdefghijklmnop"
        with patch.object(app_module, "config_service", self.service):
            response = self.client.get(
                "/api/status?client=extension",
                headers={"Origin": origin},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers.get("access-control-allow-origin"), origin)

    def test_extension_health_falls_back_to_active_browser_bridge(self):
        bridge_response = mock.MagicMock()
        bridge_response.status = 200
        bridge_response.read.return_value = b'{"ok":true,"connected":true}'
        bridge_context = mock.MagicMock()
        bridge_context.__enter__.return_value = bridge_response
        previous_last_seen = app_module._extension_last_seen
        app_module._extension_last_seen = 0.0
        try:
            with patch.object(
                app_module.urllib_request,
                "urlopen",
                return_value=bridge_context,
            ):
                ok, detail = app_module._extension_health("127.0.0.1", 8765)
        finally:
            app_module._extension_last_seen = previous_last_seen

        self.assertTrue(ok)
        self.assertIn("active tab", detail)

    def test_preview_uses_running_address_and_never_posts_when_idle(self):
        with patch.object(app_module.urllib_request, "urlopen") as urlopen:
            with patch.object(app_module.runtime, "status", return_value={"browser_bridge_port": None}):
                app_module._push_overlay_preview({"overlay": {"browser_bridge_port": 8765}})
            urlopen.assert_not_called()
            with (
                patch.object(app_module.runtime, "status", return_value={"browser_bridge_port": 45678}),
                patch.object(app_module.runtime, "browser_bridge_host", "127.0.0.2"),
            ):
                app_module._push_overlay_preview({"overlay": {"browser_bridge_host": "127.0.0.1"}})
            self.assertEqual(urlopen.call_args.args[0].full_url, "http://127.0.0.2:45678/overlay_config")

    def test_recent_extension_heartbeat_is_healthy_without_bridge(self):
        with patch.object(app_module, "_extension_last_seen", app_module.time.monotonic()):
            with patch.object(app_module.urllib_request, "urlopen") as urlopen:
                self.assertTrue(app_module._extension_health("127.0.0.1", None)[0])
                urlopen.assert_not_called()

    def test_health_accepts_an_active_translator_bridge(self):
        with (
            patch.object(app_module, "config_service", self.service),
            patch.object(app_module, "_browser_bridge_health") as bridge_health,
            patch.object(app_module, "_extension_health") as extension_health,
            patch.object(app_module, "get_models_status") as model_status,
            patch.object(app_module.runtime, "status", return_value={"browser_bridge_port": 45678}),
            patch.object(app_module.runtime, "browser_bridge_host", "127.0.0.2"),
        ):
            bridge_health.return_value = (True, "127.0.0.2:45678 translator bridge active")
            extension_health.return_value = (True, "Browser extension connected")
            model_status.return_value = {
                "stt": {"exists": True, "path": "stt"},
                "translation": {"exists": True, "path": "llm"},
            }
            response = self.client.get("/api/health")
            bridge_health.assert_called_once_with("127.0.0.2", 45678)
            extension_health.assert_called_once_with("127.0.0.2", 45678)

        self.assertEqual(response.status_code, 200)
        bridge_check = next(
            item for item in response.json()["checks"]
            if item["name"] == "browser_bridge_port"
        )
        self.assertTrue(bridge_check["ok"])
        self.assertIn("translator bridge active", bridge_check["detail"])
        extension_check = next(
            item for item in response.json()["checks"]
            if item["name"] == "browser_extension"
        )
        self.assertTrue(extension_check["ok"])

    def test_health_reports_native_llama_server_installation(self):
        installed_path = Path("bin/llama.cpp/llama-server.exe")
        with (
            patch.object(app_module, "config_service", self.service),
            patch.object(
                app_module.NativeLlamaServer,
                "resolve_server_path",
                return_value=installed_path,
            ),
        ):
            response = self.client.get("/api/health")

        self.assertEqual(response.status_code, 200)
        checks = response.json()["checks"]
        server_check = next(item for item in checks if item["name"] == "llama_server")
        self.assertTrue(server_check["ok"])
        self.assertIn(str(installed_path), server_check["detail"])

    def test_vulkan_install_marker_hides_cuda_stt_capability(self):
        root = Path(self.temp_dir.name) / "install"
        bundled_dir = root / "bin" / "llama.cpp"
        bundled_dir.mkdir(parents=True)
        server_path = bundled_dir / "llama-server.exe"
        server_path.touch()
        (bundled_dir / "runtime-backend.txt").write_text("vulkan\n", encoding="utf-8")

        with (
            patch.object(app_module, "ROOT", root),
            patch.object(app_module, "config_service", self.service),
            patch.object(
                app_module.NativeLlamaServer,
                "resolve_server_path",
                return_value=server_path,
            ),
            patch.object(app_module, "capabilities", return_value={}),
            patch.dict("sys.modules", {"sherpa_onnx": mock.Mock(__version__="1.0+cuda")}),
        ):
            response = self.client.get("/api/capabilities")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["stt_providers"], [
            {"value": "cpu", "label": "CPU (Recommended)"},
        ])

    def test_custom_vulkan_server_dll_hides_cuda_stt_capability(self):
        server_dir = Path(self.temp_dir.name) / "custom-llama"
        server_dir.mkdir()
        server_path = server_dir / "llama-server.exe"
        server_path.touch()
        (server_dir / "ggml-vulkan.dll").touch()
        configured_path = str(server_path)
        self.service.patch({"translation": {"llama_server_path": configured_path}})

        with (
            patch.object(app_module, "config_service", self.service),
            patch.object(
                app_module.NativeLlamaServer,
                "resolve_server_path",
                return_value=server_path,
            ) as resolve_server_path,
            patch.object(app_module, "capabilities", return_value={}),
            patch.dict("sys.modules", {"sherpa_onnx": mock.Mock(__version__="1.0+cuda")}),
        ):
            response = self.client.get("/api/capabilities")

        self.assertEqual(response.status_code, 200)
        self.assertEqual([item["value"] for item in response.json()["stt_providers"]], ["cpu"])
        resolve_server_path.assert_called_once_with(configured_path)

    def test_non_vulkan_install_keeps_cuda_stt_capability(self):
        root = Path(self.temp_dir.name) / "install"
        bundled_dir = root / "bin" / "llama.cpp"
        bundled_dir.mkdir(parents=True)
        (bundled_dir / "runtime-backend.txt").write_text("vulkan", encoding="utf-8")
        server_dir = Path(self.temp_dir.name) / "cuda-llama"
        server_dir.mkdir()
        server_path = server_dir / "llama-server.exe"
        server_path.touch()
        configured_path = str(server_path)
        self.service.patch({"translation": {"llama_server_path": configured_path}})

        with (
            patch.object(app_module, "ROOT", root),
            patch.object(app_module, "config_service", self.service),
            patch.object(
                app_module.NativeLlamaServer,
                "resolve_server_path",
                return_value=server_path,
            ) as resolve_server_path,
            patch.object(app_module, "capabilities", return_value={}),
            patch.dict("sys.modules", {"sherpa_onnx": mock.Mock(__version__="1.0+cuda")}),
        ):
            response = self.client.get("/api/capabilities")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            [item["value"] for item in response.json()["stt_providers"]],
            ["cpu", "cuda"],
        )
        resolve_server_path.assert_called_once_with(configured_path)

    def test_vulkan_rejects_cuda_config_and_prevents_runtime_start(self):
        root = Path(self.temp_dir.name) / "install"
        bundled_dir = root / "bin" / "llama.cpp"
        bundled_dir.mkdir(parents=True)
        server_path = bundled_dir / "llama-server.exe"
        server_path.touch()
        (bundled_dir / "runtime-backend.txt").write_text("vulkan", encoding="utf-8")
        runtime = mock.Mock()
        runtime.start = mock.AsyncMock()
        runtime.restart = mock.AsyncMock()

        with (
            patch.object(app_module, "ROOT", root),
            patch.object(app_module, "config_service", self.service),
            patch.object(app_module, "runtime", runtime),
            patch.object(
                app_module.NativeLlamaServer,
                "resolve_server_path",
                return_value=server_path,
            ),
            patch.object(app_module, "validate_runtime_config"),
        ):
            patch_response = self.client.post(
                "/api/config/patch",
                json={"patch": {"stt": {"sherpa_onnx_provider": "cuda"}}},
            )
            self.assertEqual(patch_response.status_code, 409)
            self.assertIn("Vulkan", patch_response.json()["detail"])
            self.assertEqual(self.service.read()["stt"]["sherpa_onnx_provider"], "cpu")

            self.service.patch({"stt": {"sherpa_onnx_provider": "cuda"}})
            start_response = self.client.post("/api/control/start")
            restart_response = self.client.post("/api/control/restart")

        self.assertEqual(start_response.status_code, 409)
        self.assertEqual(restart_response.status_code, 409)
        runtime.start.assert_not_awaited()
        runtime.restart.assert_not_awaited()


class ServerLifespanTests(unittest.IsolatedAsyncioTestCase):
    async def test_shutdown_stops_runtime_process(self):
        runtime = mock.Mock()
        runtime.stop = mock.AsyncMock(return_value={})
        with (
            patch.object(app_module, "runtime", runtime),
            patch.object(app_module.config_service, "ensure_reset_baseline"),
            patch.object(app_module.config_service, "ensure_current_config"),
            patch.object(app_module.prompt_store, "ensure_exists"),
        ):
            async with app_module.lifespan(app_module.app):
                pass

        runtime.stop.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
