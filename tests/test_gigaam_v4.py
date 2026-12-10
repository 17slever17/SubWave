import hashlib
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from scripts import download_sherpa_models as installer
from services.runtime import model_downloads
from services.stt import models


class GigaamV4Tests(unittest.TestCase):
    def test_ctc_factory_uses_16khz_and_64_features(self):
        factory = Mock(return_value="recognizer")
        sherpa = types.SimpleNamespace(OfflineRecognizer=types.SimpleNamespace(from_nemo_ctc=factory))
        spec = models.get_sherpa_model("auto", "ru")
        with patch.dict(sys.modules, {"sherpa_onnx": sherpa}):
            self.assertEqual(models.create_recognizer(spec, {"model": "model", "tokens": "tokens"}), "recognizer")
        self.assertEqual(factory.call_args.kwargs["feature_dim"], 64)
        self.assertEqual(factory.call_args.kwargs["sample_rate"], 16000)
        with self.assertRaisesRegex(ValueError, "16 kHz"):
            models.create_recognizer(spec, {}, sample_rate=8000)

    def test_cuda_factory_and_cpu_wheel_guard(self):
        factory = Mock(return_value="recognizer")
        sherpa = types.SimpleNamespace(
            __version__="1.13.8+cuda12.cudnn9",
            OfflineRecognizer=types.SimpleNamespace(from_nemo_ctc=factory),
        )
        spec = models.get_sherpa_model(models.GIGAAM_V4_ID, "ru", "cuda")
        with patch.dict(sys.modules, {"sherpa_onnx": sherpa}):
            self.assertEqual(models.create_recognizer(spec, {"model": "model", "tokens": "tokens"}, provider="cuda"), "recognizer")
            self.assertEqual(factory.call_args.kwargs["provider"], "cuda")
            sherpa.__version__ = "1.13.8"
            with self.assertRaisesRegex(RuntimeError, "CUDA-enabled sherpa-onnx wheel"):
                models.create_recognizer(spec, {"model": "model", "tokens": "tokens"}, provider="cuda")
        self.assertEqual(factory.call_count, 1)

    def test_install_integrity_and_partial_recovery(self):
        contents = {"model.int8.onnx": b"model", "tokens.txt": b"tokens"}
        checksums = {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()}
        calls = []

        def download(url, target, **kwargs):
            name = url.rsplit("/", 1)[-1]
            calls.append(name)
            target.write_bytes(contents[name])

        with tempfile.TemporaryDirectory() as temp, \
             patch.object(installer, "MODELS_DIR", Path(temp)), \
             patch.object(installer, "GIGAAM_V4_FILES", checksums), \
             patch.object(models, "GIGAAM_V4_FILES", checksums), \
             patch.object(installer, "_download", side_effect=download):
            destination = installer.install(models.GIGAAM_V4_ID)
            spec = models.get_sherpa_model("auto", "ru")
            self.assertTrue(spec.is_installed(Path(temp)))
            (destination / "aaa-model.int8.onnx").write_bytes(b"unrelated")
            self.assertEqual(models.resolve_model_files(spec, Path(temp)), {
                "model": str(destination / "model.int8.onnx"),
                "tokens": str(destination / "tokens.txt"),
            })
            callback = Mock()
            with patch.object(model_downloads, "MODELS_DIR", Path(temp)), \
                 patch.object(installer, "install") as install:
                self.assertEqual(model_downloads.ensure_stt_model({}, "ru", callback), destination)
            install.assert_not_called()
            callback.assert_not_called()
            with patch.object(installer, "_sha256", side_effect=AssertionError("rehashed")):
                installer.install(models.GIGAAM_V4_ID)
            (destination / "tokens.txt").unlink()
            self.assertFalse(spec.is_installed(Path(temp)))
            with self.assertRaisesRegex(FileNotFoundError, "unverified"):
                models.resolve_model_files(spec, Path(temp))
            installer.install(models.GIGAAM_V4_ID)
            self.assertEqual(calls, ["model.int8.onnx", "tokens.txt", "tokens.txt"])
            self.assertTrue(spec.is_installed(Path(temp)))
            (destination / "tokens.txt").write_bytes(b"corrupt")
            self.assertFalse(spec.is_installed(Path(temp)))
            installer.install(models.GIGAAM_V4_ID)
            self.assertTrue(spec.is_installed(Path(temp)))

    def test_receipt_requires_mapping_and_regular_files(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            receipt = directory / ".verified-sha256.json"
            receipt.write_text("[]", encoding="utf-8")
            self.assertEqual(models.gigaam_v4_verified_files(directory), set())
            receipt.write_text("{}", encoding="utf-8")
            (directory / "model.int8.onnx").mkdir()
            self.assertEqual(models.gigaam_v4_verified_files(directory), set())

    def test_catalog_and_installer_choices(self):
        self.assertEqual(set(installer.ALL_MODEL_IDS), {
            spec.model_id for spec in models.SHERPA_MODELS if spec.backend == "sherpa"
        })
        options = {option["value"]: option for option in models.model_options()}
        self.assertIn(models.GIGAAM_V4_ID, options)
        self.assertEqual(options[models.GIGAAM_V4_ID]["devices"], ["cpu", "cuda"])
        self.assertNotIn(models.LEGACY_GIGAAM_V3_ID, options)
        self.assertIn(models.GIGAAM_V4_ID, installer.MODEL_IDS)
        self.assertEqual(installer.ALL_MODEL_IDS.count(models.GIGAAM_V4_ID), 1)
        self.assertNotIn(models.LEGACY_GIGAAM_V3_ID, installer.ALL_MODEL_IDS)

    def test_cli_defaults_and_legacy_rejection(self):
        with patch.object(sys, "argv", ["download_sherpa_models"]), \
             patch.object(installer, "install") as install:
            installer.main()
        self.assertEqual([call.args[0] for call in install.call_args_list], list(installer.MODEL_IDS))
        result = subprocess.run(
            [sys.executable, "-m", "scripts.download_sherpa_models", models.LEGACY_GIGAAM_V3_ID],
            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, encoding="utf-8",
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("invalid choice", result.stderr)
        with tempfile.TemporaryDirectory() as temp, patch.object(installer, "MODELS_DIR", Path(temp)):
            old = Path(temp) / models.LEGACY_GIGAAM_V3_ID / "model.onnx"
            old.parent.mkdir()
            old.write_bytes(b"keep")
            with self.assertRaises(ValueError):
                installer.install(models.LEGACY_GIGAAM_V3_ID)
            self.assertEqual(old.read_bytes(), b"keep")

    def test_bad_download_never_becomes_installed(self):
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(installer, "MODELS_DIR", Path(temp)), \
             patch.object(installer, "_download", side_effect=lambda url, target, **kwargs: target.write_bytes(b"bad")):
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                installer.install(models.GIGAAM_V4_ID)
            self.assertFalse(models.get_sherpa_model("auto", "ru").is_installed(Path(temp)))

    def test_runtime_routes_partial_v4_to_installer(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            directory = root / models.GIGAAM_V4_ID
            directory.mkdir()
            (directory / "model.int8.onnx").write_bytes(b"partial")
            with patch.object(model_downloads, "MODELS_DIR", root), \
                 patch.object(installer, "install", return_value=directory) as install:
                self.assertEqual(model_downloads.ensure_stt_model({}, "ru"), directory)
            install.assert_called_once_with(models.GIGAAM_V4_ID, callback=None)


if __name__ == "__main__":
    unittest.main()
