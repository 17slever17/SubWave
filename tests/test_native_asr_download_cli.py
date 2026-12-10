import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "download_native_asr_models.py"


class NativeAsrDownloadCliTests(unittest.TestCase):
    def test_help_works_as_direct_script_and_module_with_utf8(self):
        env = os.environ.copy()
        current_pythonpath = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = os.pathsep.join(
            part for part in (str(PROJECT_ROOT), current_pythonpath) if part
        )
        env["PYTHONUTF8"] = "1"

        commands = (
            [sys.executable, str(SCRIPT), "--help"],
            [sys.executable, "-m", "scripts.download_native_asr_models", "--help"],
        )
        with tempfile.TemporaryDirectory() as working_directory:
            for command in commands:
                with self.subTest(command=command[1]):
                    result = subprocess.run(
                        command,
                        cwd=working_directory,
                        env=env,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        timeout=20,
                        check=False,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("usage:", result.stdout)
                    self.assertIn("--source", result.stdout)


if __name__ == "__main__":
    unittest.main()
