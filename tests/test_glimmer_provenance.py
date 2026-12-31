import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import glimmer_provenance as provenance
import import_glimmer


class GlimmerProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = self.root/'source';self.source.mkdir()
        self.compat = self.source/provenance.COMPAT
        self.compat.parent.mkdir(parents=True)
        self.compat.write_bytes(b'original\n')
        self.engine = self.source/provenance.ENGINE
        self.engine.write_bytes(b'original reserve policy\n')
        self.wmma = self.engine.with_name('glimmer_hip_wmma.cuh')
        self.wmma.write_bytes(b'original gemm\n')
        (self.source/provenance.GLIMMER_MAIN).write_bytes(b'original main\n')
        self.attention = self.source/provenance.DOT2_HEADER
        self.attention.write_bytes(b'original attention\n')
        for path in (provenance.DECODE_KERNELS,provenance.DECODE_QUANT):
            (self.source/path).write_bytes(b'original decode\n')
        (self.source/'terminal').mkdir()
        (self.source/'terminal/server.py').write_text('# original\n', 'utf8')
        self.git('init', '-q')
        self.git('config', 'core.autocrlf', 'false')
        self.git('add', '.')
        self.git('-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid', 'commit', '-qm', 'fixture')
        self.enterContext(patch.object(provenance, 'COMMIT', self.git('rev-parse', 'HEAD').strip()))
        self.patchfile = self.root/'repair.patch'
        path = provenance.COMPAT
        self.patchfile.write_text(f'diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-original\n+repaired\n', 'utf8')
        self.enterContext(patch.object(provenance, 'PATCH', self.patchfile))
        self.reserve_patch = self.root/'reserve.patch'
        path = provenance.ENGINE
        self.reserve_patch.write_text(f'diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-original reserve policy\n+repaired reserve policy\n', 'utf8')
        self.enterContext(patch.object(provenance, 'RESERVE_PATCH', self.reserve_patch))
        self.prompt_patch = self.root/'gemm.patch'
        path = self.wmma.relative_to(self.source).as_posix()
        self.prompt_patch.write_text(f'--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-original gemm\n+prompt gemm\n','utf8')
        self.enterContext(patch.object(provenance, 'PROMPT_PATCH', self.prompt_patch))

    def git(self, *args):
        return subprocess.check_output(['git', '-C', str(self.source), *args], text=True, stderr=subprocess.STDOUT)

    def repair(self):
        self.compat.write_bytes(b'repaired\n')

    def test_isolated_importer_cli(self):
        result = subprocess.run([sys.executable, '-I', '-X', 'utf8', import_glimmer.__file__, '--help'],
                                cwd=self.root, capture_output=True, timeout=15, encoding='utf8')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--sampled-decode', result.stdout)
        self.assertIn('--prefix-pacing', result.stdout)

    def test_default_accepts_only_unmodified(self):
        self.assertEqual(provenance.validate_source(self.source), [])
        self.repair()
        with self.assertRaisesRegex(ValueError, 'unmodified'):provenance.validate_source(self.source)

    def test_opt_in_checks_exact_patch_and_preserves_checkout_and_index(self):
        self.repair()
        before = (self.source/'.git/index').read_bytes()
        result = provenance.validate_source(self.source, True)
        self.assertEqual(result, [dict(name=self.patchfile.name, sha256=hashlib.sha256(self.patchfile.read_bytes()).hexdigest())])
        self.assertEqual(self.compat.read_bytes(), b'repaired\n')
        self.assertEqual((self.source/'.git/index').read_bytes(), before)

    def test_clean_checkout_cannot_claim_repair(self):
        with self.assertRaisesRegex(ValueError, 'only the exact'):provenance.validate_source(self.source, True)

    def test_upstream_crlf_blobs_and_lf_patch(self):
        self.compat.write_bytes(b'original\r\n')
        self.git('add', '.')
        self.git('-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid', 'commit', '-qm', 'CRLF blob')
        self.patchfile.write_bytes(self.patchfile.read_bytes().replace(b'\r\n', b'\n'))
        self.compat.write_bytes(b'repaired\r\n')
        with patch.object(provenance, 'COMMIT', self.git('rev-parse', 'HEAD').strip()):
            self.assertEqual(len(provenance.validate_source(self.source, True)), 1)
            self.compat.write_bytes(b'repaired \r\n')
            with self.assertRaisesRegex(ValueError, 'does not match'):
                provenance.validate_source(self.source, True)

    def test_modified_repair_is_rejected(self):
        self.compat.write_bytes(b'repaired\nextra change\n')
        with self.assertRaisesRegex(ValueError, 'does not match'):provenance.validate_source(self.source, True)

    def test_unrelated_tracked_change_is_rejected(self):
        self.repair()
        (self.source/'terminal/server.py').write_text('# changed\n', 'utf8')
        with self.assertRaisesRegex(ValueError, 'unrelated'):provenance.validate_source(self.source, True)

    def test_untracked_source_is_rejected(self):
        self.repair()
        (self.source/'engine/extra.cu').write_text('// extra\n', 'utf8')
        with self.assertRaisesRegex(ValueError, 'unrelated'):provenance.validate_source(self.source, True)

    def test_unrelated_staged_change_is_rejected_even_if_worktree_is_original(self):
        self.repair()
        server = self.source/'terminal/server.py'
        original = server.read_bytes()
        server.write_bytes(b'# staged change\n');self.git('add', 'terminal/server.py')
        server.write_bytes(original)
        with self.assertRaisesRegex(ValueError, 'unrelated'):provenance.validate_source(self.source, True)

    def test_wrong_revision_is_rejected(self):
        with patch.object(provenance, 'COMMIT', '0'*40), self.assertRaisesRegex(ValueError, 'revision'):
            provenance.validate_source(self.source, True)

    def test_staged_repair_and_crlf_are_supported(self):
        self.repair();self.git('add', provenance.COMPAT)
        self.compat.write_bytes(b'repaired\r\n')
        self.assertEqual(len(provenance.validate_source(self.source, True)), 1)

    def test_reserve_repair_requires_wave32_opt_in(self):
        with self.assertRaisesRegex(ValueError, 'requires --wave32'):
            provenance.validate_source(self.source, False, True)

    def test_sampled_decode_requires_q8_decode(self):
        with self.assertRaisesRegex(ValueError, 'requires --q8-decode'):
            provenance.validate_source(self.source, sampled_decode=True)

    def test_prefix_pacing_requires_sampled_decode(self):
        with self.assertRaisesRegex(ValueError,'requires --sampled-decode'):
            provenance.validate_source(self.source,prefix_pacing=True)

    def check_prefix_pacing(self):
        patchfile=self.root/'prefix.patch'
        main=provenance.GLIMMER_MAIN
        headers=[provenance.PREFIX_HEADER,provenance.PACING_HEADER]
        diff=f'--- a/{main}\n+++ b/{main}\n@@ -1 +1 @@\n-original main\n+main with prefix support\n'
        for i,path in enumerate(headers):diff+=f'--- /dev/null\n+++ b/{path}\n@@ -0,0 +1 @@\n+header {i}\n'
        patchfile.write_text(diff,'utf8')
        with patch.object(provenance,'PREFIX_PATCH',patchfile):
            def verify(active=True):return provenance.validate_source(self.source,True,True,True,True,True,True,True,active)
            with self.assertRaisesRegex(ValueError,'only the exact'):verify()
            (self.source/main).write_bytes(b'main with prefix support\n')
            for i,path in enumerate(headers):(self.source/path).write_bytes(f'header {i}\n'.encode())
            with self.assertRaisesRegex(ValueError,'only the exact'):verify(False)
            self.assertEqual(verify(),provenance.release_patches(prefix_pacing=True))
            self.git('add',headers[0]);self.assertEqual(len(verify()),8)
            (self.source/headers[1]).write_bytes(b'wrong\n')
            with self.assertRaisesRegex(ValueError,'does not match'):verify()
            self.git('restore','--staged',headers[0])
            (self.source/main).write_bytes(b'original main\n')
            for path in headers:(self.source/path).unlink()

    def check_sampled_decode(self):
        patchfile = self.root/'sampled.patch'
        header = self.source/provenance.EMBED_HEADER
        patchfile.write_text(f'--- /dev/null\n+++ b/{provenance.EMBED_HEADER}\n@@ -0,0 +1 @@\n+packed embeddings\n'
                             f'--- a/{provenance.DECODE_QUANT}\n+++ b/{provenance.DECODE_QUANT}\n@@ -1 +1 @@\n-wave decode\n+dual decode\n','utf8')
        with patch.object(provenance, 'SAMPLED_PATCH', patchfile):
            def verify():return provenance.validate_source(self.source, True, True, True, True, True, True, True)
            with self.assertRaisesRegex(ValueError,'only the exact'):verify()
            header.write_bytes(b'packed embeddings\n')
            with self.assertRaisesRegex(ValueError,'does not match'):verify()
            (self.source/provenance.DECODE_QUANT).write_bytes(b'dual decode\n')
            expected = provenance.release_patches()
            self.assertEqual(len(expected), 7)
            self.check_prefix_pacing()
            self.assertEqual(verify(), expected)
            self.git('add', provenance.EMBED_HEADER)
            self.assertEqual(verify(), expected)
            header.write_bytes(b'bad decoder\n')
            with self.assertRaisesRegex(ValueError,'does not match'):verify()
            self.git('add', provenance.EMBED_HEADER)
            header.write_bytes(b'packed embeddings\n')
            with self.assertRaisesRegex(ValueError,'staged content'):verify()
            self.git('restore','--staged',provenance.EMBED_HEADER)
            header.unlink()
            (self.source/provenance.DECODE_QUANT).write_bytes(b'wave decode\n')

    def test_prompt_gemm_requires_exact_third_patch(self):
        with self.assertRaisesRegex(ValueError,'requires --repack'):
            provenance.validate_source(self.source,True,False,True)
        self.repair()
        self.engine.write_bytes(b'repaired reserve policy\n')
        self.wmma.write_bytes(b'prompt gemm\n')
        with self.assertRaisesRegex(ValueError,'unrelated'):
            provenance.validate_source(self.source,True,True)
        self.assertEqual(len(provenance.validate_source(self.source,True,True,True)),3)
        self.wmma.write_bytes(b'prompt gemm\nextra\n')
        with self.assertRaisesRegex(ValueError,'does not match'):
            provenance.validate_source(self.source,True,True,True)

    def test_prompt_int8_requires_exact_new_header_and_dispatch(self):
        with self.assertRaisesRegex(ValueError,'requires --prompt-int8'):
            provenance.validate_source(self.source,True,True,True,False,True)
        with self.assertRaisesRegex(ValueError,'requires --prompt-gemm'):
            provenance.validate_source(self.source,True,True,False,True)
        self.repair()
        self.engine.write_bytes(b'new dispatcher\n')
        self.wmma.write_bytes(b'prompt gemm\n')
        header=self.source/provenance.INT8_HEADER
        header.write_bytes(b'kernel\n')
        kernel=self.root/'int8.patch'
        kernel.write_text(f'--- a/{provenance.ENGINE}\n+++ b/{provenance.ENGINE}\n@@ -1 +1 @@\n-repaired reserve policy\n+new dispatcher\n'
                          f'--- /dev/null\n+++ b/{provenance.INT8_HEADER}\n@@ -0,0 +1 @@\n+kernel\n','utf8')
        self.enterContext(patch.object(provenance,'INT8_PATCH',kernel))
        def verify():return provenance.validate_source(self.source,True,True,True,True)
        with self.assertRaisesRegex(ValueError,'unrelated'):
            provenance.validate_source(self.source,True,True,True)
        self.assertEqual(len(verify()),4)
        dot_patch=self.root/'dot2.patch'
        dot_patch.write_text(f'--- a/{provenance.DOT2_HEADER}\n+++ b/{provenance.DOT2_HEADER}\n@@ -1 +1 @@\n-original attention\n+prompt attention\n'
                             f'--- a/{provenance.INT8_HEADER}\n+++ b/{provenance.INT8_HEADER}\n@@ -1 +1 @@\n-kernel\n+extended kernel\n','utf8')
        with patch.object(provenance,'DOT2_PATCH',dot_patch):
            self.attention.write_bytes(b'prompt attention\n')
            with self.assertRaisesRegex(ValueError,'unrelated'):verify()
            with self.assertRaisesRegex(ValueError,'does not match'):
                provenance.validate_source(self.source,True,True,True,True,True)
            header.write_bytes(b'extended kernel\n')
            self.assertEqual(len(provenance.validate_source(self.source,True,True,True,True,True)),5)
            with self.assertRaisesRegex(ValueError,'requires --prompt-dot2'):
                provenance.validate_source(self.source,q8_decode=True)
            decode=self.root/'decode.patch'
            files=(provenance.DECODE_KERNELS,provenance.DECODE_QUANT)
            decode.write_text(''.join(f'--- a/{name}\n+++ b/{name}\n@@ -1 +1 @@\n-original decode\n+wave decode\n' for name in files),'utf8')
            with patch.object(provenance,'DECODE_PATCH',decode):
                for name in files:(self.source/name).write_bytes(b'wave decode\n')
                self.assertEqual(len(provenance.validate_source(self.source,True,True,True,True,True,True)),6)
                self.check_sampled_decode()
                (self.source/files[0]).write_bytes(b'other code\n')
                with self.assertRaisesRegex(ValueError,'does not match'):
                    provenance.validate_source(self.source,True,True,True,True,True,True)
                for name in files:(self.source/name).write_bytes(b'original decode\n')
        self.attention.write_bytes(b'original attention\n')
        header.write_bytes(b'kernel\n')
        self.git('add',provenance.INT8_HEADER)
        self.assertEqual(len(verify()),4)
        header.write_bytes(b'other kernel\n')
        with self.assertRaisesRegex(ValueError,'does not match'):verify()
        self.git('add',provenance.INT8_HEADER)
        header.write_bytes(b'kernel\n')
        with self.assertRaisesRegex(ValueError,'staged content'):verify()

    def test_combined_repairs_require_both_explicit_flags(self):
        self.repair();self.engine.write_bytes(b'repaired reserve policy\n')
        with self.assertRaisesRegex(ValueError, 'unmodified'):provenance.validate_source(self.source)
        with self.assertRaisesRegex(ValueError, 'unrelated'):provenance.validate_source(self.source, True)
        before = (self.source/'.git/index').read_bytes()
        result = provenance.validate_source(self.source, True, True)
        self.assertEqual(result, [dict(name=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                                  for p in (self.patchfile, self.reserve_patch)])
        self.assertEqual((self.source/'.git/index').read_bytes(), before)
        self.assertEqual(self.engine.read_bytes(), b'repaired reserve policy\n')

    def test_combined_claim_rejects_missing_reserve_patch(self):
        self.repair()
        with self.assertRaisesRegex(ValueError, 'only the exact'):provenance.validate_source(self.source, True, True)

    def test_combined_claim_rejects_modified_reserve_or_diagnostic_code(self):
        self.repair();self.engine.write_bytes(b'repaired reserve policy\n// diagnostic switch\n')
        with self.assertRaisesRegex(ValueError, 'does not match'):provenance.validate_source(self.source, True, True)

    def test_staged_combined_repairs_support_crlf_without_index_changes(self):
        self.repair();self.engine.write_bytes(b'repaired reserve policy\n')
        self.git('add', provenance.COMPAT, provenance.ENGINE)
        before = (self.source/'.git/index').read_bytes()
        self.compat.write_bytes(b'repaired\r\n');self.engine.write_bytes(b'repaired reserve policy\r\n')
        self.assertEqual(len(provenance.validate_source(self.source, True, True)), 2)
        self.assertEqual((self.source/'.git/index').read_bytes(), before)

    def test_repair_worktree_does_not_hide_unrelated_staged_content(self):
        self.compat.write_bytes(b'unrelated staged code\n');self.git('add', provenance.COMPAT)
        self.repair()
        with self.assertRaisesRegex(ValueError, 'staged content'):provenance.validate_source(self.source, True)

    def test_combined_worktree_does_not_hide_unrelated_staged_engine_content(self):
        self.repair();self.engine.write_bytes(b'unrelated staged engine\n');self.git('add', provenance.ENGINE)
        self.engine.write_bytes(b'repaired reserve policy\n')
        with self.assertRaisesRegex(ValueError, 'staged content'):provenance.validate_source(self.source, True, True)

    def test_importer_default_rejects_patch_before_creating_target(self):
        self.repair();target = self.root/'output'
        with self.assertRaisesRegex(ValueError, 'unmodified'):
            import_glimmer.stage(self.source, self.root/'binary', self.root/'hip', target)
        self.assertFalse(target.exists())

    def test_opt_in_import_records_patch_and_file_hashes_in_new_target(self):
        self.check_import(False)

    def test_combined_opt_in_import_records_both_patches(self):
        self.check_import(True)

    def check_import(self, reserve_repair):
        self.repair()
        if reserve_repair:self.engine.write_bytes(b'repaired reserve policy\n')
        project = self.root/'project';hip = self.root/'hip';binary = self.root/'engine.exe'
        target = self.root/'staged/glimmer'
        for folder, names in [
            (project/'backend/bin', ('msvcp140.dll', 'msvcp140_atomic_wait.dll', 'vcruntime140.dll', 'vcruntime140_1.dll')),
            (hip/'bin', ('amdhip64_7.dll', 'amd_comgr0702.dll', 'amd_comgr_3.dll')),
            (project/'licenses/hip-7.2', ('LICENSE',)),
            (self.source/'notices', ('MIT.txt',))]:
            folder.mkdir(parents=True, exist_ok=True)
            for name in names:(folder/name).write_bytes(b'fixture')
        (self.source/'LICENSE').write_bytes(b'fixture license')
        binary.write_bytes(b'fixture engine')
        with patch.object(import_glimmer, '__file__', str(project/'src/import_glimmer.py')),\
                patch.object(import_glimmer, 'COMMIT', provenance.COMMIT),\
                patch.object(import_glimmer.runpy, 'run_path', return_value={'inspect':lambda binary, archs: {'fixture':True}}):
            import_glimmer.stage(self.source, binary, hip, target, True, reserve_repair)
        info = json.loads((target/'BUILD.json').read_text('utf8'))
        selected = (self.patchfile, self.reserve_patch) if reserve_repair else (self.patchfile,)
        self.assertEqual(info['patches'], [dict(name=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in selected])
        self.assertFalse(info['qwen_patches'])
        self.assertEqual(info['archs'], ['gfx1030', 'gfx1031', 'gfx1032'])
        for name, digest in info['files'].items():self.assertEqual(hashlib.sha256((target/name).read_bytes()).hexdigest(), digest)
        self.assertEqual(self.compat.read_bytes(), b'repaired\n')
