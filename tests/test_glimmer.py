import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'src'))
import glimmer_support as glimmer


def fixture(arch='muse-glimmer'):
    def text(s):
        b=s.encode();return struct.pack('<Q',len(b))+b
    return b'GGUF'+struct.pack('<IQQ',3,0,1)+text('general.architecture')+struct.pack('<I',8)+text(arch)


class GlimmerTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name in ('strata-glimmer.exe','amdhip64_7.dll','terminal/serve/server.py'):
            path=self.root/'glimmer'/name;path.parent.mkdir(parents=True,exist_ok=True);path.touch()
        self.model=self.root/'Muse-Glimmer.gguf';self.model.write_bytes(fixture())
        self.settings=dict(GlimmerModel=str(self.model),Port='8179')

    def test_distinct_engine_and_no_qwen_or_llama_flags(self):
        before={p.relative_to(self.root) for p in self.root.rglob('*')}
        settings=dict(self.settings,Native='missing',Pack='missing',MtpOn='开启',MtpDir='missing',Vision='HIP',RdnaPreset='fast')
        cfg=glimmer.config(self.root,settings)
        self.assertEqual(cfg['backend_kind'],'strata-glimmer')
        self.assertEqual(cfg['arch'],'muse-glimmer')
        self.assertEqual(cfg['model_name'],'muse-glimmer')
        self.assertEqual(cfg['env'],{'STRATA_GLIMMER_PA_RDNA2':'0'})
        self.assertNotIn('vision',cfg)
        for flag in ('--pack','--mtp','--ple-gguf','--spec-type','--moe-cache-fit','--draft','--mmproj'):
            self.assertNotIn(flag,cfg['args'])
        self.assertEqual(before,{p.relative_to(self.root) for p in self.root.rglob('*')})
        self.assertEqual(self.model.read_bytes(),fixture())

    def test_rejects_other_model_architectures(self):
        self.model.write_bytes(fixture('qwen4moe'))
        with self.assertRaisesRegex(ValueError,'Muse-Glimmer'):glimmer.config(self.root,self.settings)

    def test_renamed_model_uses_metadata_not_filename(self):
        renamed=self.root/'anything.gguf';renamed.write_bytes(fixture())
        self.assertEqual(glimmer.config(self.root,dict(self.settings,GlimmerModel=str(renamed)))['model'],str(renamed))

    def test_dflash_and_cpu_vision_are_explicit(self):
        draft=self.root/'draft.gguf';draft.write_bytes(b'GGUF')
        proj=self.root/'mmproj.gguf';proj.write_bytes(b'GGUF')
        settings=dict(self.settings,GlimmerDrafting='dflash2',GlimmerDraftModel=str(draft),GlimmerVision='cpu',GlimmerProjector=str(proj),GlimmerRdna2Attention='1')
        cfg=glimmer.config(self.root,settings);args=cfg['args']
        self.assertEqual(args[args.index('--draft')+1],str(draft))
        self.assertEqual(args[args.index('--vision-mode')+1],'cpu')
        self.assertEqual(cfg['env']['STRATA_GLIMMER_PA_RDNA2'],'1')

    def test_enabled_sidecars_must_exist(self):
        for extra in [dict(GlimmerDrafting='dflash2'),dict(GlimmerVision='cpu')]:
            with self.subTest(extra=extra),self.assertRaises(ValueError):glimmer.config(self.root,dict(self.settings,**extra))

    def test_disabled_sidecars_are_not_inspected(self):
        cfg=glimmer.config(self.root,dict(self.settings,GlimmerDraftModel='missing',GlimmerProjector='missing'))
        self.assertNotIn('--draft',cfg['args']);self.assertNotIn('--mmproj',cfg['args'])

    def test_invalid_settings_fail_closed(self):
        for key,value in [('Host','0.0.0.0'),('GlimmerDraftK','3'),('GlimmerVision','HIP'),('GlimmerKV','int8'),
                          ('GlimmerContext','0'),('GlimmerCpuFfn','79'),('LoraOn','开启'),('GlimmerRdna2Attention','auto'),('temperature','nan')]:
            with self.subTest(key=key),self.assertRaises(ValueError):glimmer.config(self.root,dict(self.settings,**{key:value}))

    def test_missing_runtime_does_not_fall_back(self):
        (self.root/'glimmer/amdhip64_7.dll').unlink()
        with self.assertRaises(FileNotFoundError):glimmer.config(self.root,self.settings)

    def test_bounded_gguf_metadata_reads(self):
        for data in (b'GGUF',b'GGUF'+struct.pack('<IQQ',3,0,2**63),fixture()[:-1]):
            self.model.write_bytes(data)
            with self.assertRaises(ValueError):glimmer.architecture(self.model)

    def test_metadata_skips_scalars_strings_and_arrays(self):
        def text(value):
            data=value.encode();return struct.pack('<Q',len(data))+data
        fields=[text('scalar')+struct.pack('<II',4,123),text('text')+struct.pack('<I',8)+text('ignore'),
                text('numbers')+struct.pack('<IIQ',9,4,3)+struct.pack('<III',1,2,3),
                text('strings')+struct.pack('<IIQ',9,8,2)+text('one')+text('two')]
        data=b'GGUF'+struct.pack('<IQQ',3,0,5)+b''.join(fields)+fixture()[24:]
        self.model.write_bytes(data)
        self.assertEqual(glimmer.architecture(self.model),'muse-glimmer')
        self.model.write_bytes(b'GGUF'+struct.pack('<IQQ',3,0,1)+text('bad')+struct.pack('<IIQ',9,4,2**63))
        with self.assertRaisesRegex(ValueError,'length'):glimmer.architecture(self.model)

    def test_matching_upstream_adapter_preserves_native_arguments(self):
        cfg=glimmer.config(self.root,self.settings)
        code="""
import json,sys
from pathlib import Path
local=Path(sys.argv[1]);sys.path[:0]=[str(local/'terminal'),str(local/'terminal/serve')]
from serve import muse_kind
from serve.server_parts.http_api import with_component_engine
cfg=json.loads(sys.stdin.read())
assert muse_kind.is_muse(cfg)
assert not muse_kind.uses_muse_reader(cfg['exe'])
assert with_component_engine(cfg)==cfg
assert muse_kind.engine_args(cfg,exe=cfg['exe'],announce=False)==cfg['args']
print('Matched Glimmer API argument routing passed')
"""
        result=subprocess.run([sys.executable,'-I','-X','utf8','-c',code,str(PROJECT/'backend/glimmer')],
                              input=json.dumps(cfg),capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)

    def test_export_import_contains_original_settings(self):
        cfg=json.loads(json.dumps(glimmer.config(self.root,self.settings)))
        self.assertEqual(cfg['strata_hybrid_settings'],self.settings)
        self.assertTrue(str(cfg['tokenizer']).startswith(str(self.root/'glimmer-cache')))

    def test_environment_and_matching_server_are_isolated(self):
        cfg=glimmer.config(self.root,self.settings)
        inherited=dict(STRATA_EXP_MODE='8',GLIMMER_TEST='1',LLAMA_ARG_MODEL='wrong.gguf',
                       LLAMA_API_KEY='unwanted-key',MTMD_BACKEND_DEVICE='wrong',ROCBLAS_TENSILE_LIBPATH='wrong',
                       HIP_PATH='wrong',ROCM_PATH='wrong',ROCM_HOME='wrong',PATH='system-path')
        with patch.dict(os.environ,inherited),patch.object(glimmer.sys,'path',list(sys.path)),patch.object(glimmer.sys,'argv',[]),\
                patch.object(glimmer.socket,'socket') as sock,patch.object(glimmer.runpy,'run_path') as server:
            sock.return_value.__enter__.return_value.connect_ex.return_value=1
            glimmer.run(cfg)
            for key in inherited:
                if key not in ('PATH','HIP_PATH','ROCM_PATH','ROCM_HOME'):self.assertNotIn(key,os.environ)
            self.assertEqual(os.environ['STRATA_GLIMMER_PA_RDNA2'],'0')
            for key in ('HIP_PATH','ROCM_PATH','ROCM_HOME'):self.assertEqual(os.environ[key],str(self.root/'glimmer'))
            self.assertEqual(os.environ['PATH'].split(os.pathsep)[0],str(self.root/'glimmer'))
            server.assert_called_once_with(str(self.root/'glimmer/terminal/serve/server.py'),run_name='__main__')
            self.assertIn('--offline',sys.argv)
            self.assertEqual(sys.argv[sys.argv.index('--config')+1],str(self.root/'run.glimmer.json'))
            self.assertEqual(json.loads((self.root/'run.glimmer.json').read_text('utf8')),cfg)

    def test_occupied_port_does_not_change_environment_or_start_server(self):
        cfg=glimmer.config(self.root,self.settings)
        with patch.dict(os.environ,{'STRATA_EXP_MODE':'8'}),patch.object(glimmer.socket,'socket') as sock,patch.object(glimmer.runpy,'run_path') as server:
            sock.return_value.__enter__.return_value.connect_ex.return_value=0
            with self.assertRaisesRegex(OSError,'active listener'):glimmer.run(cfg)
            server.assert_not_called()
            self.assertEqual(os.environ['STRATA_EXP_MODE'],'8')
            self.assertFalse((self.root/'run.glimmer.json').exists())

    def test_deployed_launcher_matches_source(self):
        self.assertEqual((PROJECT/'src/glimmer_support.py').read_bytes(),(PROJECT/'backend/glimmer_support.py').read_bytes())
