import importlib.util
import hashlib
import json
from pathlib import Path
import tempfile
import unittest


spec = importlib.util.spec_from_file_location(
    "release", Path(__file__).resolve().parents[1] / "src" / "release.py")
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)


class ReleaseTests(unittest.TestCase):
    def test_engine_override_requires_matching_pair(self):
        self.assertEqual(release.engine_overrides(), {})
        with self.assertRaises(ValueError):
            release.engine_overrides(Path("engine.exe"))
        with self.assertRaises(ValueError):
            release.engine_overrides(build_info=Path("BUILD.json"))

    def test_release_engine_archs_and_hash_are_checked(self):
        with tempfile.TemporaryDirectory() as temp:
            engine = Path(temp) / "strata.exe"
            info = Path(temp) / "BUILD.json"
            engine.write_bytes(b"test-engine")
            data = {"archs": ["gfx1030", "gfx1031", "gfx1032"],
                    "engine_build": {"sha256": hashlib.sha256(engine.read_bytes()).hexdigest()}}
            info.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(release.engine_overrides(engine, info),
                             {"backend/bin/strata.exe": engine, "backend/bin/BUILD.json": info})
            engine.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                release.engine_overrides(engine, info)
            data["archs"] = ["gfx1030"]
            info.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ValueError):
                release.engine_overrides(engine, info)

    def test_excludes_machine_local_settings(self):
        self.assertFalse(release.include(Path("bin/launcher_state.json")))
        self.assertFalse(release.include(Path("bin/gfx1030-mp30-rocblas-5.8.0.efafc1c1.txt")))

    def test_excludes_generated_files(self):
        for name in ("bin/logs/bench.json", "terminal/tests/test_server.py",
                     "terminal/data/projection.gguf", "bin/tests/adapter.safetensors",
                     "runtime/__pycache__/module.pyc", "bin/.gitignore",
                     "terminal/.venv/pyvenv.cfg", "bin/engine.log"):
            with self.subTest(name=name):
                self.assertFalse(release.include(Path(name)))

    def test_keeps_runtime_and_licenses(self):
        for name in ("bin/strata.exe", "bin/tests/run_tests.bat", "runtime/python.exe",
                     "terminal/serve/server.py", "terminal/LICENSE"):
            self.assertTrue(release.include(Path(name)))

    def test_default_paths_are_portable(self):
        for name in ("Pack", "Native", "Ple", "Profile", "MtpDir",
                     "Tokenizer", "Projector", "Reader", "PythonExe"):
            self.assertEqual(release.DEFAULT_SETTINGS[name], "")


if __name__ == "__main__":
    unittest.main()
