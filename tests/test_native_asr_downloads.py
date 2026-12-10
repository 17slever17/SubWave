import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.download_native_asr_models import install


class NativeAsrDownloadTests(unittest.TestCase):
    def test_hosted_granite_uses_pinned_multilingual_artifact_and_original_local_name(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            models_root = Path(temp_dir) / "models"
            destination = models_root / "native_asr/transcribe/granite-speech-5.0-470m-turboctc-Q8_0.gguf"
            with patch("scripts.download_native_asr_models._download_atomically", return_value=destination) as download:
                self.assertEqual(install("native-granite-turboctc-q8_0", models_root=models_root), destination)
            url, requested, entry, callback = download.call_args.args
            self.assertEqual(requested, destination)
            self.assertEqual(
                url,
                "https://huggingface.co/17slever17/granite-speech-5.0-470m-turboctc-multilingual-GGUF/resolve/"
                "62f64d9d5ad35989b06caf199cafe7155944a22b/granite-speech-5.0-470m-turboctc-multilingual-Q8_0.gguf",
            )
            self.assertEqual(entry["size_bytes"], 505663136)
            self.assertEqual(entry["sha256"], "f3efdc05b85b3a764bb5bb7022e69f61cafcecc11605c881c6396a6ed07ec91b")
            self.assertIsNone(callback)
            self.assertFalse(destination.exists())

    def test_removed_redux_has_no_download_entry(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            models_root = Path(temp_dir) / "models"
            with patch("scripts.download_native_asr_models.parallel_download") as download:
                with self.assertRaisesRegex(
                    ValueError,
                    "Native ASR model is not in the download manifest: native-parakeet-redux-packed",
                ):
                    install("native-parakeet-redux-packed", models_root=models_root)
            download.assert_not_called()
            self.assertFalse(models_root.exists())

    def _write_manifest(self, root: Path, model_id: str, entry: dict[str, object]) -> Path:
        manifest = root / "manifest.json"
        manifest.write_text(
            json.dumps({"schema_version": 1, "models": {model_id: entry}}),
            encoding="utf-8",
        )
        return manifest

    def test_download_verifies_pinned_size_and_hash_then_atomically_installs(self):
        payload = b"GGUF" + b"native-model-data"
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_file = "native_asr/test/model.gguf"
            manifest = self._write_manifest(
                root,
                "test-model",
                {
                    "model_file": model_file,
                    "url": "https://models.example/test.gguf",
                    "size_bytes": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                },
            )

            with patch(
                "scripts.download_native_asr_models.parallel_download",
                side_effect=lambda _url, destination, *_args, **_kwargs: Path(destination).write_bytes(payload),
            ) as download:
                installed = install(
                    "test-model",
                    models_root=root / "models",
                    manifest_path=manifest,
                )

            download.assert_called_once()
            self.assertEqual(installed.read_bytes(), payload)
            self.assertEqual(list(installed.parent.glob("*.part")), [])

    def test_checksum_failure_keeps_target_absent_and_cleans_partial_file(self):
        payload = b"GGUF" + b"unexpected"
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_file = "native_asr/test/model.gguf"
            manifest = self._write_manifest(
                root,
                "test-model",
                {
                    "model_file": model_file,
                    "url": "https://models.example/test.gguf",
                    "size_bytes": len(payload),
                    "sha256": "0" * 64,
                },
            )
            models_root = root / "models"

            with (
                patch(
                    "scripts.download_native_asr_models.parallel_download",
                    side_effect=lambda _url, destination, *_args, **_kwargs: Path(destination).write_bytes(payload),
                ),
                self.assertRaisesRegex(ValueError, "verification failed"),
            ):
                install(
                    "test-model",
                    models_root=models_root,
                    manifest_path=manifest,
                )

            self.assertFalse((models_root / model_file).exists())
            self.assertEqual(
                list((models_root / "native_asr/test").glob("*.part")), []
            )

    def test_existing_model_is_checked_against_manifest_before_reuse(self):
        expected = b"GGUF" + b"verified-model"
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_file = "native_asr/test/model.gguf"
            manifest = self._write_manifest(
                root,
                "test-model",
                {
                    "model_file": model_file,
                    "url": "https://models.example/test.gguf",
                    "size_bytes": len(expected),
                    "sha256": hashlib.sha256(expected).hexdigest(),
                },
            )
            models_root = root / "models"
            destination = models_root / model_file
            destination.parent.mkdir(parents=True)
            destination.write_bytes(b"corrupt")

            with self.assertRaisesRegex(ValueError, "verification failed"):
                install(
                    "test-model",
                    models_root=models_root,
                    manifest_path=manifest,
                )

            self.assertEqual(destination.read_bytes(), b"corrupt")

    def test_local_only_model_requires_source_and_valid_gguf_header(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_file = "native_asr/transcribe/local-model.gguf"
            manifest = self._write_manifest(
                root,
                "local-model",
                {
                    "model_file": model_file,
                    "downloadable": False,
                    "help_text": "Use the converted multilingual artifact.",
                },
            )
            models_root = root / "models"

            with self.assertRaisesRegex(FileNotFoundError, "No hosted download"):
                install(
                    "local-model",
                    models_root=models_root,
                    manifest_path=manifest,
                )

            source = root / "local.gguf"
            source.write_bytes(b"GGUF" + b"local-model")
            installed = install(
                "local-model",
                source_path=source,
                models_root=models_root,
                manifest_path=manifest,
            )
            self.assertEqual(installed.read_bytes(), source.read_bytes())
            self.assertEqual(
                install("local-model", models_root=models_root, manifest_path=manifest),
                installed,
            )

            installed.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "not a GGUF"):
                install(
                    "local-model",
                    models_root=models_root,
                    manifest_path=manifest,
                )
            with self.assertRaisesRegex(ValueError, "not a GGUF"):
                install(
                    "local-model",
                    source_path=installed,
                    models_root=models_root,
                    manifest_path=manifest,
                )

            bad_source = root / "not-gguf.bin"
            bad_source.write_bytes(b"not a model")
            other_manifest = self._write_manifest(
                root,
                "other-local-model",
                {
                    "model_file": "native_asr/transcribe/other.gguf",
                    "downloadable": False,
                },
            )
            with self.assertRaisesRegex(ValueError, "not a GGUF"):
                install(
                    "other-local-model",
                    source_path=bad_source,
                    models_root=models_root,
                    manifest_path=other_manifest,
                )

    def test_rejects_model_paths_outside_the_models_root(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            manifest = self._write_manifest(
                root,
                "test-model",
                {"model_file": "../outside.gguf", "downloadable": False},
            )

            with self.assertRaisesRegex(ValueError, "Unsafe native ASR model path"):
                install(
                    "test-model",
                    models_root=root / "models",
                    manifest_path=manifest,
                )


if __name__ == "__main__":
    unittest.main()
