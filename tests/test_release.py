import importlib.util
from pathlib import Path
import unittest


spec = importlib.util.spec_from_file_location(
    "release", Path(__file__).resolve().parents[1] / "src" / "release.py")
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)


class ReleaseTests(unittest.TestCase):
    def test_excludes_machine_local_settings(self):
        self.assertFalse(release.include(Path("bin/launcher_state.json")))

    def test_excludes_generated_files(self):
        for name in ("bin/logs/bench.json", "terminal/tests/test_server.py",
                     "runtime/__pycache__/module.pyc", "bin/.gitignore",
                     "terminal/.venv/pyvenv.cfg", "bin/engine.log"):
            with self.subTest(name=name):
                self.assertFalse(release.include(Path(name)))

    def test_keeps_runtime_and_licenses(self):
        for name in ("bin/strata.exe", "runtime/python.exe",
                     "terminal/serve/server.py", "terminal/LICENSE"):
            self.assertTrue(release.include(Path(name)))

    def test_default_paths_are_portable(self):
        for name in ("Pack", "Native", "Ple", "Profile", "MtpDir",
                     "Tokenizer", "Projector", "Reader", "PythonExe"):
            self.assertEqual(release.DEFAULT_SETTINGS[name], "")


if __name__ == "__main__":
    unittest.main()
