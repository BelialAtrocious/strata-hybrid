import importlib.util
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile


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
                      "terminal/serve/server.py", "terminal/LICENSE", "glimmer/strata-glimmer.exe",
                      "glimmer/terminal/serve/server.py", "glimmer/notices/MIT.txt", "glimmer/licenses/hip-7.2/LICENSE"):
            self.assertTrue(release.include(Path(name)))

    def test_default_paths_are_portable(self):
        for name in ("Pack", "Native", "Ple", "Profile", "MtpDir",
                      "Tokenizer", "Projector", "Reader", "PythonExe", "LlamaModel", "LlamaDraftModel", "LlamaProjector",
                      "GlimmerModel", "GlimmerDraftModel", "GlimmerProjector"):
            self.assertEqual(release.DEFAULT_SETTINGS[name], "")

    def test_three_backend_manifests_reject_changed_runtime(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for folder,binary in [('bin','strata.exe'),('llama','llama-server.exe'),('glimmer','strata-glimmer.exe')]:
                local=root/folder;local.mkdir();(local/binary).write_bytes(b'engine')
                hashes={binary:hashlib.sha256(b'engine').hexdigest()}
                info=({'hybrid_mixed_experts':True,'sha256':hashes} if folder=='bin' else
                      {'backend':'hip','hip_sdk':'7.2','archs':['gfx1030','gfx1031','gfx1032'],'files':hashes})
                (local/'BUILD.json').write_text(json.dumps(info),'utf8')
            with patch.object(release,'backend',root):
                release.verify_backends()
                candidate=root/'candidate-glimmer';candidate.mkdir()
                (candidate/'strata-glimmer.exe').write_bytes(b'candidate')
                candidate_info={'backend':'hip','hip_sdk':'7.2','archs':['gfx1030','gfx1031','gfx1032'],
                                'files':{'strata-glimmer.exe':hashlib.sha256(b'candidate').hexdigest()}}
                (candidate/'BUILD.json').write_text(json.dumps(candidate_info),'utf8')
                release.verify_backends(candidate)
                (root/'glimmer/strata-glimmer.exe').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError,'Glimmer hash mismatch'):release.verify_backends()
                release.verify_backends(candidate)
                (candidate/'strata-glimmer.exe').write_bytes(b'changed candidate')
                with self.assertRaisesRegex(ValueError,'Glimmer hash mismatch'):release.verify_backends(candidate)
                (root/'glimmer/strata-glimmer.exe').write_bytes(b'engine')
                info['hip_sdk']='7.1';(root/'glimmer/BUILD.json').write_text(json.dumps(info),'utf8')
                with self.assertRaisesRegex(ValueError,'Glimmer HIP 7.2'):release.verify_backends()

    def test_archive_allowlist_excludes_all_engine_local_state(self):
        self.check_archive(False)

    def test_archive_uses_isolated_glimmer_and_manager_without_replacing_original(self):
        self.check_archive(True)

    def check_archive(self, isolated):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);backend=root/'backend';src=root/'src';dist=root/'dist'
            for folder in (backend,src,root/'engine-patches',root/'licenses',root/'tests'):folder.mkdir()
            for name in (*release.DOCUMENTS,'README.md','strata-hybrid.exe'):(root/name).write_text('fixture','utf8')
            required=('bin/strata.exe','runtime/python.exe','terminal/serve/server.py','launch.py','lora_support.py',
                      'llama_support.py','llama/llama-server.exe','glimmer_support.py','glimmer/strata-glimmer.exe',
                      'glimmer/terminal/serve/server.py','glimmer/BUILD.json','glimmer/LICENSE')
            local=('manager.json','run.json','run.shared-settings.json','run.glimmer.json','run.glimmer.shared-settings.json',
                   'glimmer-cache/tokenizer/tokenizer.json','lora-cache/adapter.bin','Glimmer.log','Kickskii.log',
                   'glimmer/terminal/__pycache__/server.pyc','glimmer/terminal/tests/test_server.py','glimmer/model.gguf')
            for name in (*required,*local):
                path=backend/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('local-data','utf8')
            for name in ('glimmer_hip_quant_probe.cu','glimmer_hip_reduce_probe.cu','glimmer_hip_attention_probe.cu'):
                (root/'tests'/name).write_text('// diagnostic source fixture\n','utf8')
            argv=['release.py']
            if isolated:
                candidate=root/'candidate-glimmer';candidate.mkdir()
                for name in required:
                    if not name.startswith('glimmer/'):continue
                    path=candidate/name.removeprefix('glimmer/');path.parent.mkdir(parents=True,exist_ok=True)
                    path.write_bytes(b'candidate glimmer')
                (backend/'glimmer/original-only.txt').write_text('must not leak','utf8')
                manager=root/'candidate-manager.exe';manager.write_bytes(b'candidate manager')
                argv+=['--glimmer-runtime',str(candidate),'--manager',str(manager)]
            with patch.multiple(release,proj=root,src=src,dist=dist,backend=backend,exe=root/'strata-hybrid.exe'),\
                    patch.object(release,'verify_backends'),patch.object(release.sys,'argv',argv):
                release.main()
            with zipfile.ZipFile(dist/('strata-hybrid-'+release.VERSION+'.zip')) as archive:
                names=set(archive.namelist())
                for name in required:self.assertIn('backend/'+name,names)
                for name in ('glimmer_hip_quant_probe.cu','glimmer_hip_reduce_probe.cu','glimmer_hip_attention_probe.cu'):
                    self.assertIn('tests/'+name,names)
                for name in local:
                    if name!='manager.json':self.assertNotIn('backend/'+name,names)
                self.assertEqual(json.loads(archive.read('backend/manager.json')),release.DEFAULT_SETTINGS)
                self.assertIn('MUSE-GLIMMER-RESEARCH.md',names)
                if isolated:
                    self.assertEqual(archive.read('backend/glimmer/strata-glimmer.exe'),b'candidate glimmer')
                    self.assertEqual(archive.read('strata-hybrid.exe'),b'candidate manager')
                    self.assertNotIn('backend/glimmer/original-only.txt',names)
                    self.assertEqual((backend/'glimmer/strata-glimmer.exe').read_text('utf8'),'local-data')
                    self.assertEqual((root/'strata-hybrid.exe').read_text('utf8'),'fixture')

    def test_manifest_cannot_reference_filtered_release_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            manifests={'bin':{'hybrid_mixed_experts':True,'sha256':{}},
                       'llama':{'backend':'hip','hip_sdk':'7.2','files':{}},
                       'glimmer':{'backend':'hip','hip_sdk':'7.2','archs':['gfx1030','gfx1031','gfx1032'],'files':{}}}
            for folder,info in manifests.items():
                (root/folder).mkdir();(root/folder/'BUILD.json').write_text(json.dumps(info),'utf8')
            for folder,info in manifests.items():
                with self.subTest(folder=folder):
                    key='sha256' if folder=='bin' else 'files'
                    info[key]['terminal/.gitignore']=hashlib.sha256(b'').hexdigest()
                    (root/folder/'BUILD.json').write_text(json.dumps(info),'utf8')
                    with patch.object(release,'backend',root),self.assertRaisesRegex(ValueError,'excluded release file'):
                        release.verify_backends()
                    info[key].clear();(root/folder/'BUILD.json').write_text(json.dumps(info),'utf8')


if __name__ == "__main__":
    unittest.main()
