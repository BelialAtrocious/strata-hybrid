import importlib.util
import hashlib
import json
import runpy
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
        for name in ('glimmer/../manager.json','glimmer/Request.json','glimmer/run.glimmer.json',
                      'terminal/run.shared-settings.json','terminal/run.glimmer.shared-settings.json',
                      'runtime/Auth.json','bin/manager.json','terminal/RUN.JSON','terminal/opencode.json',
                      'runtime/.env','runtime/credentials.json','runtime/Logs/state.txt'):
            self.assertFalse(release.include(Path(name)))

    def test_manifest_paths_are_distinct_on_windows(self):
        for paths in (['./a'], ['a//b'], ['A','a'], ['build.JSON'], ['a.'], ['a /b'], ['../a'], ['x:alt']):
            with self.subTest(paths=paths), self.assertRaises(ValueError):release.manifest_paths('llama',paths)
        self.assertEqual(release.manifest_paths('glimmer',['b','a/sub']),['a/sub','b'])

    def test_excludes_generated_files(self):
        for name in ("bin/logs/bench.json", "terminal/tests/test_server.py",
                     "terminal/data/projection.gguf", "bin/tests/adapter.safetensors", "terminal/data/draft.PACK",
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
        for name in ("Pack", "Native", "Ple", "Profile", "MtpDir", "QwenDraftPack",
                      "Tokenizer", "Projector", "Reader", "PythonExe", "LlamaModel", "LlamaDraftModel", "LlamaProjector",
                      "GlimmerModel", "GlimmerDraftModel", "GlimmerProjector"):
            self.assertEqual(release.DEFAULT_SETTINGS[name], "")

    def test_release_versions_and_native_suffix_defaults(self):
        self.assertIn('#define Version "'+release.VERSION+'"',(release.src/'installer.iss').read_text('utf8'))
        self.assertIn('strata-hybrid　'+release.VERSION+'<',(release.src/'Main.xaml').read_text('utf8'))
        self.assertEqual(release.DEFAULT_SETTINGS['MtpOn'],'开启')
        self.assertEqual(release.DEFAULT_SETTINGS['Spec'],'3')
        self.assertEqual(release.DEFAULT_SETTINGS['Threshold'],'0.5')
        self.assertEqual(release.DEFAULT_SETTINGS['QwenDraftWindow'],'6')
        self.assertEqual(release.DEFAULT_SETTINGS['QwenDraftConf'],'0.35')
        self.assertEqual(release.DEFAULT_SETTINGS['GlimmerPrefill'],'standard')
        self.assertEqual(release.DEFAULT_SETTINGS['GlimmerDrafting'],'off')
        self.assertEqual(release.DEFAULT_SETTINGS['GlimmerSuffix'],'auto')
        self.assertEqual(release.DEFAULT_SETTINGS['GlimmerSlotCache'],'0')
        self.assertEqual(release.DEFAULT_SETTINGS['GlimmerLongPrefillDuty'],'30')

    def glimmer_metadata(self,hashes):
        provenance=runpy.run_path(str(release.src/'glimmer_provenance.py'))
        return dict(repository='Niko1221/Strata',commit=provenance['COMMIT'],patches=provenance['release_patches'](prefix_pacing=True),
                    hip_bundles=dict(sha256=hashes['strata-glimmer.exe'],all_bundles_have_all_archs=True))

    def test_glimmer_preview_requires_exact_build_metadata(self):
        hashes={'strata-glimmer.exe':hashlib.sha256(b'engine').hexdigest()}
        info=dict(self.glimmer_metadata(hashes),files=hashes)
        release.verify_glimmer_release(info)
        extended=info['patches']
        self.assertEqual(len(extended),8)
        self.assertEqual(extended[-1]['name'],'0009-glimmer-hip-prefix-pacing.patch')
        for entries in (extended[1:],extended[::-1],extended+[extended[-1]],extended[:-1]+[dict(extended[-1],sha256='bad')]):
            with self.assertRaises(ValueError):release.verify_glimmer_release(dict(info,patches=entries))
        for edit in [dict(commit='old'),dict(patches=info['patches'][:-1]),dict(patches=list(reversed(info['patches']))),
                     dict(hip_bundles={}),dict(files={'strata-glimmer.exe':'wrong'})]:
            with self.subTest(edit=edit), self.assertRaises(ValueError):release.verify_glimmer_release(dict(info,**edit))

    def test_three_backend_manifests_reject_changed_runtime(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for folder,binary in [('bin','strata.exe'),('llama','llama-server.exe'),('glimmer','strata-glimmer.exe')]:
                local=root/folder;local.mkdir();(local/binary).write_bytes(b'engine')
                hashes={binary:hashlib.sha256(b'engine').hexdigest()}
                info=({'hybrid_mixed_experts':True,'sha256':hashes} if folder=='bin' else
                      {'backend':'hip','hip_sdk':'7.2','archs':['gfx1030','gfx1031','gfx1032'],'files':hashes})
                if folder=='glimmer':info.update(self.glimmer_metadata(hashes))
                (local/'BUILD.json').write_text(json.dumps(info),'utf8')
            with patch.object(release,'backend',root):
                release.verify_backends()
                candidate=root/'candidate-glimmer';candidate.mkdir()
                (candidate/'strata-glimmer.exe').write_bytes(b'candidate')
                candidate_info={'backend':'hip','hip_sdk':'7.2','archs':['gfx1030','gfx1031','gfx1032'],
                                'files':{'strata-glimmer.exe':hashlib.sha256(b'candidate').hexdigest()}}
                candidate_info.update(self.glimmer_metadata(candidate_info['files']))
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
            for name in ('request.json','local.log','opencode.example.json','opencode-strata-hybrid.ts'):
                (src/name).write_text('fixture','utf8')
            for name in (*release.DOCUMENTS,'README.md','strata-hybrid.exe'):(root/name).write_text('fixture','utf8')
            required=('bin/strata.exe','runtime/python.exe','terminal/serve/server.py','launch.py','lora_support.py',
                       'terminal/data/draft_vocab.bin','terminal/tools/dflash2_pack.py',
                       'llama_support.py','llama/llama-server.exe','llama/ggml-hip.dll','llama/BUILD.json',
                       'glimmer_support.py','glimmer/strata-glimmer.exe',
                      'glimmer/terminal/serve/server.py','glimmer/BUILD.json','glimmer/LICENSE','glimmer/amdhip64_7.dll')
            local=('manager.json','run.json','run.shared-settings.json','run.glimmer.json','run.glimmer.shared-settings.json',
                   'glimmer-cache/tokenizer/tokenizer.json','lora-cache/adapter.bin','Glimmer.log','Kickskii.log',
                   'glimmer/terminal/__pycache__/server.pyc','glimmer/terminal/tests/test_server.py','glimmer/model.gguf',
                   'llama/personal.txt','llama/old.dll','runtime/manager.json','terminal/run.json','terminal/data/old.pack')
            for name in (*required,*local):
                path=backend/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('local-data','utf8')
            (backend/'llama/BUILD.json').write_text(json.dumps({'files':{'llama-server.exe':'fixture','ggml-hip.dll':'fixture'}}),'utf8')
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
            runtime=candidate if isolated else backend/'glimmer'
            files={name.removeprefix('glimmer/'):'fixture' for name in required
                   if name.startswith('glimmer/') and name!='glimmer/BUILD.json'}
            (runtime/'BUILD.json').write_text(json.dumps({'files':files}),'utf8')
            (runtime/'personal.json').write_text('private','utf8')
            with patch.multiple(release,proj=root,src=src,dist=dist,backend=backend,exe=root/'strata-hybrid.exe'),\
                    patch.object(release,'verify_backends'),patch.object(release.sys,'argv',argv):
                release.main()
            with zipfile.ZipFile(dist/('strata-hybrid-'+release.VERSION+'.zip')) as archive:
                names=set(archive.namelist())
                for name in required:
                    if not name.startswith('glimmer'):self.assertIn('backend/'+name,names)
                self.assertFalse(any(name.startswith('backend/glimmer') for name in names))
                self.assertFalse({'src/request.json','src/local.log'} & names)
                self.assertTrue({'src/opencode.example.json','src/opencode-strata-hybrid.ts'} <= names)
                for name in ('glimmer_hip_quant_probe.cu','glimmer_hip_reduce_probe.cu','glimmer_hip_attention_probe.cu'):
                    self.assertIn('tests/'+name,names)
                for name in local:
                    if name!='manager.json':self.assertNotIn('backend/'+name,names)
                self.assertEqual(json.loads(archive.read('backend/manager.json')),release.DEFAULT_SETTINGS)
                self.assertIn('MUSE-GLIMMER-RESEARCH.md',names)
                if isolated:
                    self.assertEqual(archive.read('strata-hybrid.exe'),b'candidate manager')
                    self.assertNotIn('backend/glimmer/original-only.txt',names)
                    self.assertEqual((backend/'glimmer/strata-glimmer.exe').read_text('utf8'),'local-data')
                    self.assertEqual((root/'strata-hybrid.exe').read_text('utf8'),'fixture')
            with zipfile.ZipFile(dist/('strata-glimmer-'+release.VERSION+'.zip')) as addon:
                self.assertEqual(set(addon.namelist()),{'backend/'+name for name in required if name.startswith('glimmer')})
                self.assertEqual(addon.read('backend/glimmer/strata-glimmer.exe'),b'candidate glimmer' if isolated else b'local-data')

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
