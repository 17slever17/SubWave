from __future__ import annotations

import subprocess
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import build_transcribe_asr as builder


def git(*args: str, cwd: Path) -> str:
    result = subprocess.run(
        ["git", *args], cwd=cwd, check=True, text=True, encoding="utf-8",
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    return result.stdout.strip()


def write_patch(path: Path, contents: str) -> Path:
    path.write_text(contents, encoding="utf-8", newline="\n")
    return path


class TranscribeBuilderTests(unittest.TestCase):
    def test_compat_disables_upstream_isa_defaults(self):
        options = builder.cpu_cmake_options("compat")
        for name in builder.ISA_OPTIONS + builder.EXTRA_ISA_OPTIONS:
            self.assertIn(f"-DGGML_{name}=OFF", options)
        flags = builder.cpu_flags("compat")
        self.assertIn("-march=x86-64", flags)
        self.assertIn("-mno-sse4.2", flags)
        self.assertIn("-mno-avx512f", flags)
        self.assertNotIn("-mavx2", flags)
        self.assertIn("-mavx2", builder.cpu_flags("avx2"))

    def test_compile_audit_rejects_positive_isa_flag_in_compat(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "compile_commands.json"
            path.write_text(json.dumps([{
                "file": "ggml.c", "command": "gcc -march=x86-64 -mno-avx2 -mavx2 -c ggml.c",
            }]), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "non-baseline"):
                builder.audit_compile_commands(root, "compat")
            path.write_text(json.dumps([{
                "file": "ggml.c", "command": "gcc -march=x86-64 -mno-avx2 -c ggml.c",
            }]), encoding="utf-8")
            self.assertEqual(builder.audit_compile_commands(root, "compat")["translation_units"], 1)

    def test_existing_output_is_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            keep = root / "unknown.txt"
            keep.write_text("keep", encoding="ascii")
            with self.assertRaisesRegex(RuntimeError, "refusing to overwrite"):
                builder.require_new_output(root)
            self.assertEqual(keep.read_text(encoding="ascii"), "keep")

    def test_source_bytes_allow_only_complete_lf_or_crlf_serialization(self):
        approved = b"first\nsecond\n"
        self.assertTrue(builder.source_content_matches(approved, approved))
        self.assertTrue(builder.source_content_matches(b"first\r\nsecond\r\n", approved))
        self.assertFalse(builder.source_content_matches(b"first\r\nsecond\n", approved))
        self.assertFalse(builder.source_content_matches(approved + b"# extra\n", approved))

    def test_run_preserves_leading_status_whitespace(self):
        output = builder.run(
            [sys.executable, "-c", "print(' M first.py\\n 0123456789abcdef submodule')"],
            capture=True,
        )
        self.assertEqual(output, " M first.py\n 0123456789abcdef submodule")
        self.assertEqual(builder.parse_submodule_status(" 0123456789abcdef submodule"),
                         ["0123456789abcdef submodule"])

    def test_fresh_clone_checks_out_pin_and_applies_patches_idempotently(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            upstream = root / "upstream"
            upstream.mkdir()
            git("init", "-b", "main", cwd=upstream)
            git("config", "user.email", "builder-test@example.invalid", cwd=upstream)
            git("config", "user.name", "Builder Test", cwd=upstream)
            converter = upstream / "scripts/convert-granite5_ctc.py"
            converter.parent.mkdir()
            converter.write_text("english\n# unchanged tail\n", encoding="utf-8")
            tokenizer = upstream / "src/transcribe-tokenizer.cpp"
            tokenizer.parent.mkdir()
            tokenizer.write_text("raw bytes\n// unchanged tail\n", encoding="utf-8")
            cmake = upstream / "CMakeLists.txt"
            cmake.write_text(
                "# fixture\nadd_subdirectory(src)\n\n"
                "if(BUILD_EXAMPLES)\n    add_subdirectory(examples)\nendif()\n",
                encoding="utf-8",
            )
            git("add", ".", cwd=upstream)
            git("commit", "-m", "pinned source", cwd=upstream)
            pinned_revision = git("rev-parse", "HEAD", cwd=upstream)

            (upstream / "moving-head.txt").write_text("new default head\n", encoding="utf-8")
            git("add", ".", cwd=upstream)
            git("commit", "-m", "newer default", cwd=upstream)

            converter_patch = write_patch(
                root / "converter.patch",
                "diff --git a/scripts/convert-granite5_ctc.py b/scripts/convert-granite5_ctc.py\n"
                "--- a/scripts/convert-granite5_ctc.py\n"
                "+++ b/scripts/convert-granite5_ctc.py\n"
                "@@ -1,2 +1,2 @@\n-english\n+multilingual\n # unchanged tail\n",
            )
            cmake_patch = write_patch(
                root / "bridge.patch",
                "diff --git a/CMakeLists.txt b/CMakeLists.txt\n"
                "--- a/CMakeLists.txt\n"
                "+++ b/CMakeLists.txt\n"
                "@@ -2,5 +2,9 @@\n"
                " add_subdirectory(src)\n \n"
                "+if(DEFINED RT_ASR_BRIDGE_CMAKE AND NOT \"${RT_ASR_BRIDGE_CMAKE}\" STREQUAL \"\")\n"
                "+    include(\"${RT_ASR_BRIDGE_CMAKE}\")\n"
                "+endif()\n+\n"
                " if(BUILD_EXAMPLES)\n     add_subdirectory(examples)\n endif()\n",
            )
            tokenizer_patch = write_patch(
                root / "tokenizer.patch",
                "diff --git a/src/transcribe-tokenizer.cpp b/src/transcribe-tokenizer.cpp\n"
                "--- a/src/transcribe-tokenizer.cpp\n+++ b/src/transcribe-tokenizer.cpp\n"
                "@@ -1,2 +1,2 @@\n-raw bytes\n+canonical bytes\n // unchanged tail\n",
            )

            checkout = root / "checkout"
            with (
                patch.object(builder, "UPSTREAM_URL", str(upstream)),
                patch.object(builder, "UPSTREAM_REVISION", pinned_revision),
                patch.object(builder, "CONVERTER_PATCH", converter_patch),
                patch.object(builder, "BRIDGE_CMAKE_PATCH", cmake_patch),
                patch.object(builder, "TOKENIZER_PATCH", tokenizer_patch),
            ):
                first_submodules = builder.ensure_upstream(checkout, "git")
                self.assertEqual(first_submodules, [])
                self.assertEqual(git("rev-parse", "HEAD", cwd=checkout), pinned_revision)
                self.assertFalse((checkout / "moving-head.txt").exists())
                self.assertEqual(builder.source_status(checkout), builder.UPSTREAM_PATCHED_PATHS)

                second_submodules = builder.ensure_upstream(checkout, "git")
                self.assertEqual(second_submodules, [])
                self.assertEqual(git("rev-parse", "HEAD", cwd=checkout), pinned_revision)
                self.assertEqual((checkout / "scripts/convert-granite5_ctc.py").read_text(encoding="utf-8"),
                                 "multilingual\n# unchanged tail\n")
                self.assertIn("include(\"${RT_ASR_BRIDGE_CMAKE}\")",
                              (checkout / "CMakeLists.txt").read_text(encoding="utf-8"))
                self.assertEqual((checkout / "src/transcribe-tokenizer.cpp").read_text(encoding="utf-8"),
                                 "canonical bytes\n// unchanged tail\n")
                for relative, allowed_patch in (
                    ("CMakeLists.txt", cmake_patch),
                    ("scripts/convert-granite5_ctc.py", converter_patch),
                    ("src/transcribe-tokenizer.cpp", tokenizer_patch),
                ):
                    with self.subTest(extra_edit=relative):
                        target = checkout / relative
                        approved = target.read_bytes()
                        target.write_bytes(approved + b"\n# extra unrelated edit\n")
                        git("apply", "--reverse", "--check", str(allowed_patch), cwd=checkout)
                        try:
                            with self.assertRaisesRegex(RuntimeError, "unexpected upstream edit"):
                                builder.ensure_upstream(checkout, "git")
                        finally:
                            target.write_bytes(approved)


if __name__ == "__main__":
    unittest.main()
