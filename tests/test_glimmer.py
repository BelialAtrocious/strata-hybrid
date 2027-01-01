import importlib.util
import hashlib
import io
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

spec = importlib.util.spec_from_file_location('run_pelican', PROJECT/'tests/run_pelican.py')
pelican = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pelican)
spec = importlib.util.spec_from_file_location('prefix_probe', PROJECT/'tests/run_glimmer_prefix.py')
prefix_probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prefix_probe)


class PelicanTests(unittest.TestCase):
    def test_synthetic_long_request_and_switch_accounting(self):
        self.assertEqual(prefix_probe.digest(prefix_probe.fixture(169)),
                         '49e3456ce228e4195f708150fe59cabd9afaa0c3a523adbddd2327449679a75a')
        def reply(n, hit, text='星舟，红色'):
            usage=dict(prompt_tokens=n, completion_tokens=2, prompt_tokens_details={'cached_tokens':hit})
            return text, dict(first_s=.1, answer_s=.2, total_s=.3, usage=usage, finish='stop')
        ok=[reply(126403,0),reply(126403,126402),reply(151,30,'4'),reply(126403,126402)]
        with patch('sys.stdout',new_callable=io.StringIO),patch.object(prefix_probe,'stream',side_effect=ok):
            self.assertEqual(prefix_probe.probe(None,169,True)[-1]['new'],1)
        for i,bad in enumerate([reply(126403,1),reply(126403,0),reply(151,30,'5'),reply(126403,30)]):
            with self.subTest(i=i),patch('sys.stdout',new_callable=io.StringIO),\
                    patch.object(prefix_probe,'stream',side_effect=ok[:i]+[bad]),self.assertRaises(ValueError):
                prefix_probe.probe(None,169,True)

    def test_stream_times_thinking_and_text_separately(self):
        rows = [dict(choices=[dict(delta=dict(role='assistant'))]),
                dict(choices=[dict(delta=dict(reasoning_content='reasoning'))]),
                dict(choices=[dict(delta=dict(content='text'))]),
                dict(choices=[dict(delta=None,finish_reason='stop')]),
                dict(choices=[],usage=dict(prompt_tokens=8,completion_tokens=5))]
        data = b''.join(b'data: '+json.dumps(row).encode()+b'\n\n' for row in rows) + b'data: [DONE]\n'
        with patch.object(pelican.time,'perf_counter',side_effect=[10.,12.,12.5,14.]):
            text, stats = pelican.stream(lambda *_:io.BytesIO(data), {})
        self.assertEqual(text, 'text')
        self.assertEqual([stats[k] for k in ('first_s','answer_s','total_s','decode_tokens_s')], [2.,2.5,4.,2.])

    def test_stream_rejects_unexpected_tools_and_incomplete_results(self):
        for event, error in [(dict(choices=[dict(delta=dict(tool_calls=[{}]))]), 'Unexpected tool'),
                             (dict(choices=[dict(delta=dict(function_call=dict(name='test')))]), 'Unexpected tool'),
                             (dict(error='test'), 'streaming error'),
                             (dict(choices=[dict(delta=dict(content='sample'))]), 'Missing text')]:
            with self.subTest(event=event), self.assertRaisesRegex(ValueError,error):
                pelican.stream(lambda *_:io.BytesIO(b'data: '+json.dumps(event).encode()+b'\n'), {})

    def test_arithmetic_and_json_require_complete_correct_answers(self):
        check = pelican.check_short_task
        ok = dict(finish='stop')
        check('follow19',300,'23 米',ok)
        check('checkjson',512,'{"sum":16,"ids":[7,1,9]}',ok)
        for text in ('{"sum":15,"ids":[7,1,9]}','{"sum":16,"ids":[7,true,9]}','{"sum":16,"ids":[7,9,1]}'):
            with self.assertRaises(ValueError):check('checkjson',512,text,ok)
        for bad in ('19+4=23','-23','不是 23','23.7'):
            with self.assertRaises(ValueError):check('follow19',300,bad,ok)
        with self.assertRaises(ValueError):check('follow19',300,'23',dict(finish='length'))

    def test_pelican_distinguishes_uncached_and_shared_prefix(self):
        def usage(n):return dict(prompt_tokens=55, prompt_tokens_details=dict(cached_tokens=n))
        for name in ('metrics','story'):
            pelican.check_cache(name,usage(0))
            for bad in (usage(1),usage(False),{}):
                with self.assertRaises(ValueError):pelican.check_cache(name,bad)
        pelican.check_cache('warm',usage(0))
        pelican.check_cache('warm',usage(31),True)
        for bad in (usage(0),usage(56),{}):
            with self.assertRaises(ValueError):pelican.check_cache('follow19',bad,True)

    def test_complete_svg_is_preserved_as_text_with_original_line_endings(self):
        svg='<svg xmlns="http://www.w3.org/2000/svg">\n'+'<circle/>\n'*10+'</svg>'
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)
            for raw,reason in [(svg,'length'),(svg[:-6],'stop'),('<svg/>','stop')]:
                with self.assertRaises(ValueError):pelican.save_svg(raw,dict(finish=reason),out)
            self.assertFalse(list(out.iterdir()))
            pelican.save_svg('```svg\n'+svg+'\n```',dict(finish='stop'),out)
            self.assertEqual((out/'pelican.svg.txt').read_bytes(),svg.encode('utf8'))

    def test_varied_only_checks_fixed_length_and_recognizable_text(self):
        fixed = dict(finish='length',usage=dict(completion_tokens=1024))
        check = pelican.check_short_task
        check('story',1024,'中文样本'*32,fixed)
        check('code',1024,'import csv\n'+'# example\n'*12,fixed)
        with self.assertRaises(ValueError):check('plan',768,'中文样本'*32,fixed)
        with self.assertRaises(ValueError):check('story',1024,'x'*1024,fixed)
        with self.assertRaises(ValueError):check('code',1024,'x'*1024,fixed)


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
        self.assertEqual(cfg['env']['STRATA_GLIMMER_PA_RDNA2'],'0')

    def test_fp32_prefill_stays_separate_from_pa_and_within_tested_limits(self):
        settings=dict(self.settings,GlimmerPrefill='fp32-512',GlimmerContext='131072',GlimmerKV='q8_0',GlimmerSwaKV='q8_0')
        cfg=glimmer.config(self.root,settings)
        self.assertEqual(cfg['args'][cfg['args'].index('--prefill-chunk')+1],'512')
        self.assertEqual(cfg['env'],{
            'STRATA_GLIMMER_PA_RDNA2':'0','GLIMMER_KV_FLASH_FP32':'1','GLIMMER_IQ_REPACK':'0'})
        fast=glimmer.config(self.root,dict(settings,GlimmerPrefill='int8-512'))
        self.assertEqual(fast['env'],dict(cfg['env'],GLIMMER_RDNA2_PREFILL='1'))
        self.assertEqual(fast['args'],cfg['args'])
        dot=dict(settings,GlimmerPrefill='dot2-1536')
        opt=glimmer.config(self.root,dict(dot,GlimmerLongPrefillDuty='100'))
        self.assertEqual(glimmer.config(self.root,dot)['env']['GLIMMER_LONG_PREFILL_DUTY'],'30')
        self.assertEqual(opt['env'],dict(fast['env'],GLIMMER_PROMPT_DOT2='1'))
        self.assertEqual(opt['args'][-2:],['--prefill-chunk','1536'])
        for duty in ('75','60','50','40','30','auto'):
            paced=glimmer.config(self.root,dict(dot,GlimmerLongPrefillDuty=duty))
            self.assertEqual(paced['env'],dict(opt['env'],GLIMMER_LONG_PREFILL_DUTY=duty))
            self.assertEqual(paced['args'],opt['args'])
        with self.assertRaises(ValueError):glimmer.config(self.root,dict(dot,GlimmerLongPrefillDuty='0'))
        self.assertEqual(glimmer.config(self.root,dict(settings,GlimmerLongPrefillDuty='40'))['env'],cfg['env'])
        self.assertEqual(glimmer.config(self.root,dict(dot,GlimmerCpuFfn='3'))['env'],fast['env'])
        draft=self.root/'draft.gguf';draft.write_bytes(b'GGUF')
        with self.assertRaisesRegex(ValueError,'dot2-1536.*GlimmerDrafting'):
            glimmer.config(self.root,dict(dot,GlimmerDrafting='dflash2',GlimmerDraftModel=str(draft)))
        for other in (dict(GlimmerContext='262144'),dict(GlimmerKV='fp16'),dict(GlimmerSwaKV='auto'),dict(GlimmerPrefill='standard')):
            for mode in ('fp32-512','int8-512','dot2-1536'):
                profile=dict(settings,GlimmerPrefill=mode)
                self.assertEqual(glimmer.config(self.root,dict(profile,**other))['env'],{'STRATA_GLIMMER_PA_RDNA2':'0'})

    def test_native_suffix_profile_never_passes_a_draft(self):
        cfg=dict(self.settings,GlimmerPrefill='dot2-1536',GlimmerKV='q8_0',GlimmerSwaKV='q8_0',
                 GlimmerContext='131072',GlimmerSlotCache='2048',GlimmerLongPrefillDuty='auto',
                 GlimmerDraftModel='old-missing-draft.gguf',Effort='xhigh',top_k='64')
        c=glimmer.config(self.root,cfg)
        args=c['args']
        self.assertNotIn('--draft',args)
        self.assertEqual(args[args.index('--suffix')+1],'auto')
        self.assertEqual(args[args.index('--prefill-chunk')+1],'1536')
        self.assertEqual(c['env']['GLIMMER_LONG_PREFILL_DUTY'],'auto')
        self.assertEqual(c['reasoning_effort'],'xhigh')
        self.assertEqual(c['sampling']['top_k'],64)

    def test_dot2_512_uses_suffix_and_pacing_but_no_external_draft_or_slot_cache(self):
        settings=dict(self.settings,GlimmerPrefill='dot2-512',GlimmerKV='q8_0',GlimmerSwaKV='q8_0',
                      GlimmerContext='131072',GlimmerSlotCache='0',MtpOn='DFlash2',QwenDraftPack='missing.pack')
        for duty,suffix in [('auto','auto'),('30','0'),('100','1')]:
            cfg=glimmer.config(self.root,dict(settings,GlimmerLongPrefillDuty=duty,GlimmerSuffix=suffix))
            self.assertEqual(cfg['env']['GLIMMER_PROMPT_DOT2'],'1')
            self.assertEqual(cfg['env']['GLIMMER_RDNA2_PREFILL'],'1')
            self.assertEqual(cfg['env'].get('GLIMMER_LONG_PREFILL_DUTY','100'),duty)
            self.assertNotIn('STRATA_POOL_SPIN_US',cfg['env'])
            self.assertEqual(cfg['args'][-2:],['--prefill-chunk','512'])
            self.assertEqual(cfg['args'][cfg['args'].index('--suffix')+1],suffix)
            self.assertTrue({'--draft','--draft-model','--mtp','--spec'}.isdisjoint(cfg['args']))
        for key,value in [('GlimmerKV','auto'),('GlimmerSwaKV','fp16'),('GlimmerContext','131073'),
                          ('GlimmerCpuFfn','1'),('GlimmerSlotCache','2048'),('GlimmerDrafting','dflash2')]:
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,'dot2-512'):
                glimmer.config(self.root,dict(settings,**{key:value}))

    def test_host_cache_requires_effective_dot2(self):
        cfg=dict(self.settings,GlimmerPrefill='dot2-1536',GlimmerKV='q8_0',GlimmerSwaKV='q8_0',
                 GlimmerContext='131072',GlimmerSlotCache='2048')
        draft=self.root/'draft.gguf';draft.write_bytes(b'GGUF')
        for change in [dict(GlimmerPrefill='standard'),dict(GlimmerPrefill='int8-512'),
                       dict(GlimmerContext='262144'),dict(GlimmerKV='fp16'),dict(GlimmerSwaKV='auto'),
                       dict(GlimmerDrafting='dflash2',GlimmerDraftModel=str(draft)),dict(GlimmerCpuFfn='1')]:
            with self.subTest(change=change),self.assertRaisesRegex(ValueError,'GlimmerSlotCache'):
                glimmer.config(self.root,dict(cfg,**change))
        args=glimmer.config(self.root,cfg)['args']
        self.assertEqual(args[args.index('--slot-cache-mib')+1],'2048')

    def test_actual_muse_levels(self):
        for effort in ('none','low','medium','high','xhigh'):
            cfg=glimmer.config(self.root,dict(self.settings,Effort=effort))
            self.assertEqual(cfg['reasoning_effort'],'low' if effort=='none' else effort)
            self.assertEqual(cfg['thinking'],'on')

    def test_fallback_warnings_leave_json_output_clean(self):
        settings=dict(self.settings,GlimmerPrefill='dot2-1536',GlimmerRdna2Attention='1',GlimmerCpuFfn='2')
        with patch('sys.stdout',new_callable=io.StringIO) as out,patch('sys.stderr',new_callable=io.StringIO) as err:
            cfg=glimmer.config(self.root,settings)
        self.assertEqual(out.getvalue(),'')
        self.assertIn('legacy RDNA2',err.getvalue())
        self.assertIn('falling back',err.getvalue())
        self.assertIn('using standard prefill',err.getvalue())
        self.assertEqual(cfg['env'],{'STRATA_GLIMMER_PA_RDNA2':'0'})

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

    def test_dot2_check_rejects_stale_or_incomplete_native_overlay(self):
        script=PROJECT/'src/launch.py'
        backend=self.root/'backend';native=backend/'glimmer';native.mkdir(parents=True)
        for name in ('launch.py','glimmer_support.py','llama_support.py'):
            (backend/name).write_bytes((script.parent/name).read_bytes())
        (native/'terminal/serve').mkdir(parents=True)
        for name in ('terminal/serve/server.py','amdhip64_7.dll'):(native/name).touch()
        exe=native/'strata-glimmer.exe';exe.write_bytes(b'new engine')
        name='0008-glimmer-rdna2-sampled-decode.patch'
        patchfile=self.root/'engine-patches'/name;patchfile.parent.mkdir();patchfile.write_bytes(b'approved')
        entry=dict(name=name,sha256=hashlib.sha256(patchfile.read_bytes()).hexdigest())
        info=dict(files={exe.name:hashlib.sha256(exe.read_bytes()).hexdigest()},patches=[entry])
        settings=dict(self.settings,BackendKind='strata-glimmer',GlimmerPrefill='dot2-1536',GlimmerKV='q8_0',GlimmerSwaKV='q8_0')
        (backend/'manager.json').write_text(json.dumps(settings),'utf8')
        def check(ok,duty='30',slots='0'):
            (backend/'manager.json').write_text(json.dumps(dict(settings,GlimmerLongPrefillDuty=duty,GlimmerSlotCache=slots)),'utf8')
            r=subprocess.run([sys.executable,'-I','-B','-X','utf8',backend/'launch.py','--check'],
                             cwd=self.root,capture_output=True,timeout=20)
            if ok:
                self.assertEqual(r.returncode,0,r.stderr)
                cfg=json.loads(r.stdout)
                self.assertEqual(cfg['env']['GLIMMER_LONG_PREFILL_DUTY'],duty)
                self.assertEqual(cfg['args'][cfg['args'].index('--slot-cache-mib')+1],slots)
            else:
                self.assertNotEqual(r.returncode,0)
                self.assertIn(settings['GlimmerPrefill'].encode(),r.stderr)
        manifest=native/'BUILD.json'
        check(False)
        for content in ('{',json.dumps(dict(info,patches=[])),json.dumps(dict(info,patches=[dict(entry,sha256='old')]))):
            manifest.write_text(content,'utf8');check(False)
        manifest.write_text(json.dumps(info),'utf8');check(True)
        check(False,'auto');check(False,slots='2048')
        extension=patchfile.with_name('0009-glimmer-hip-prefix-pacing.patch')
        extension.write_bytes(b'text cache and pacing')
        ext=dict(name=extension.name,sha256=hashlib.sha256(extension.read_bytes()).hexdigest())
        for entries in ([ext],[ext,entry],[entry,dict(ext,sha256='bad')],[entry,ext,ext]):
            manifest.write_text(json.dumps(dict(info,patches=entries)),'utf8');check(False,'auto','2048')
        manifest.write_text(json.dumps(dict(info,patches=[entry,ext])),'utf8')
        check(True);check(True,'auto');check(True,'auto','2048');check(True,'50','2048')
        exe.write_bytes(b'old engine');check(False);check(False,'auto','2048')
        settings['GlimmerPrefill']='dot2-512';check(False,'auto')
        exe.write_bytes(b'new engine');check(True,'auto')
        patchfile.unlink();check(False)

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
        if not (PROJECT/'backend/glimmer').exists():self.skipTest('Native add-on not installed')
        configs=[glimmer.config(self.root,self.settings)]
        for profile in glimmer.DOT2_PROFILES:
            configs.append(glimmer.config(self.root,dict(self.settings,GlimmerPrefill=profile,GlimmerKV='q8_0',
                                                       GlimmerSwaKV='q8_0',GlimmerLongPrefillDuty='auto')))
        code="""
import json,sys
from pathlib import Path
local=Path(sys.argv[1]);sys.path[:0]=[str(local/'terminal'),str(local/'terminal/serve')]
from serve import muse_kind
from serve.server_parts.http_api import with_component_engine
for cfg in json.loads(sys.stdin.read()):
    assert muse_kind.is_muse(cfg)
    assert not muse_kind.uses_muse_reader(cfg['exe'])
    assert with_component_engine(cfg)==cfg
    assert muse_kind.engine_args(cfg,exe=cfg['exe'],announce=False)==cfg['args']
print('Matched Glimmer API argument routing passed')
"""
        result=subprocess.run([sys.executable,'-I','-X','utf8','-c',code,str(PROJECT/'backend/glimmer')],
                              input=json.dumps(configs),capture_output=True,text=True,timeout=30)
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
        # A private mapping also preserves empty native environment values on Windows.
        with patch.object(os,'environ',dict(os.environ,**inherited)),patch.object(glimmer.sys,'path',list(sys.path)),patch.object(glimmer.sys,'argv',[]),\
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
        with patch.object(os,'environ',dict(os.environ,STRATA_EXP_MODE='8')),patch.object(glimmer.socket,'socket') as sock,patch.object(glimmer.runpy,'run_path') as server:
            sock.return_value.__enter__.return_value.connect_ex.return_value=0
            with self.assertRaisesRegex(OSError,'active listener'):glimmer.run(cfg)
            server.assert_not_called()
            self.assertEqual(os.environ['STRATA_EXP_MODE'],'8')
            self.assertFalse((self.root/'run.glimmer.json').exists())

    def test_deployed_launcher_matches_source(self):
        if not (PROJECT/'backend/glimmer_support.py').exists() and not (PROJECT/'backend/glimmer').exists():
            self.skipTest('Native add-on not installed')
        self.assertEqual((PROJECT/'src/glimmer_support.py').read_bytes(),(PROJECT/'backend/glimmer_support.py').read_bytes())
