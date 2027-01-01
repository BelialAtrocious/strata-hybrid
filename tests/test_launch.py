import hashlib
import importlib.util
import json
import os
from pathlib import Path
import unittest
import tempfile
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
cwd = Path.cwd()
spec = importlib.util.spec_from_file_location('hybrid_launch', PROJECT / 'src/launch.py')
launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launch)
os.chdir(cwd)


class QwenDraftTests(unittest.TestCase):
    def setUp(self):
        self.base=Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.backend=PROJECT/'backend'
        self.enterContext(patch.object(launch,'root',self.backend))
        self.draft=self.base/'external draft.pack'
        self.draft.write_bytes(b'test draft')
        self.settings=dict(QwenDraftPack=str(self.draft))

    def test_draft_file_and_settings_fail_closed(self):
        for key,values in [('QwenDraftWindow',['1','9','6.0']),('QwenDraftConf',['nan','inf','-0.1','1.1',True]),
                           ('QwenDraftPack',['',str(self.base/'missing.pack')])]:
            for value in values:
                with self.subTest(key=key,value=value),self.assertRaises(ValueError):
                    launch.qwen_draft_args(dict(self.settings,**{key:value}))
        with self.assertRaises(ValueError):launch.qwen_draft_args(self.settings)
        with patch.dict(launch.QWEN_PACKS,{self.draft.stat().st_size:'0'*64}):
            with self.assertRaises(ValueError):launch.qwen_draft_args(self.settings)

    def test_conversion_never_overwrites_or_accepts_unverified_sources(self):
        source=self.base/'model.safetensors';source.write_bytes(b'wrong weights')
        config=self.base/'config.json';config.write_bytes(b'{}')
        output=self.base/'new.pack'
        with patch.object(launch.subprocess,'run',side_effect=AssertionError):
            with self.assertRaises(ValueError):launch.convert_qwen_draft(source,self.draft)
            with self.assertRaises(ValueError):launch.convert_qwen_draft(source,output)
            with self.assertRaises(ValueError):launch.convert_qwen_draft(source,output.with_suffix('.gguf'))
            config.unlink()
            with self.assertRaises(FileNotFoundError):launch.convert_qwen_draft(source,output)
        self.assertFalse(output.exists())
        self.assertEqual(self.draft.read_bytes(),b'test draft')

    def test_export_preserves_manual_flags_through_bundled_server(self):
        import sys
        self.enterContext(patch.object(sys,'path',[str(PROJECT/'src'),str(self.backend/'terminal'),*sys.path]))
        from release import DEFAULT_SETTINGS
        from serve import server
        for name in ('trunk.gguf','pack/index.txt','pack/dense.bin','pack/tokenizer/tokenizer.json'):
            file=self.base/name;file.parent.mkdir(parents=True,exist_ok=True);file.touch()
        settings=dict(DEFAULT_SETTINGS,**self.settings,Model=str(self.base),Native=str(self.base/'trunk.gguf'),
                      Vision='关闭',PleOn='关闭',MtpOn='DFlash2',MtpDir='missing',Spec='0',Threshold='unused',
                      RdnaPreset='fast',Proxy='开启')
        out=self.base/'export.json'
        # Only the pack fingerprint and hardware discovery are fixtures. Use the
        # real shipped vocabulary, launcher, server and Qwen4 argument adapter.
        self.enterContext(patch.dict(launch.QWEN_PACKS,{self.draft.stat().st_size:hashlib.sha256(self.draft.read_bytes()).hexdigest()}))
        self.enterContext(patch.object(server.drafting,'hardware_of_config',return_value=('hip',['gfx1030'])))
        self.enterContext(patch.object(server,'drafting_vram_mib',return_value=None))
        self.enterContext(patch.object(server.qwen4_kind,'probe',side_effect=AssertionError))
        self.enterContext(patch.object(server,'draft_costs_dir',return_value=self.base))
        self.addCleanup(os.chdir,Path.cwd())
        os.chdir(self.backend)
        for window,conf in [('6','0.35'),('8','0.25')]:
            launch.prepare(dict(settings,QwenDraftWindow=window,QwenDraftConf=conf),out)
            cfg=json.loads(out.read_text('utf8'))
            self.assertEqual(cfg['drafting'],'manual')
            self.assertFalse(any(k.startswith('qwen4_mtp') for k in cfg))
            self.assertEqual(cfg['env']['STRATA_POOL_SPIN_US'],'1000')
            self.assertNotIn('STRATA_MTP_HEAD_PROXY',cfg['env'])
            args=server.engine_args(cfg,cfg['exe'],announce=False)
            self.assertNotIn('--mtp',args)
            for key,value in {'--draft':'dflash2','--draft-model':str(self.draft.resolve()),'--spec':window,
                              '--draft-conf':conf,'--spec-min-p':'0.4','--suffix-draft':'0','--draft-tap':'block-input',
                              '--draft-fallback':'none','--mtp-draft-vocab':str(self.backend/'terminal/data/draft_vocab.bin')}.items():
                self.assertEqual(args.count(key),1,key)
                self.assertEqual(args[args.index(key)+1],value,key)
            self.assertIsNone(server.mtp_retry_args(cfg,cfg['exe']))
            self.assertIsNone(server.nodraft_retry_args(cfg,cfg['exe']))


class CacheSettingsTests(unittest.TestCase):
    def test_hotfix_strict_preserves_exact_prefill(self):
        env={}
        launch.rdna2_preset({'RdnaPreset':'strict'},env)
        for key in ('GFX103_DEFAULTS','PREFILL_MMQ','LM_HIP','HIP_PROMPT_F16'):
            self.assertEqual(env['STRATA_'+key],'1')
        for key in ('GFX103_FAST_DEFAULTS','EXP_MODE','EXP_IQ2S','EXP_DOWN_EXPDEC','EXPDEC','EXPDEC_DOWN','DENSE_I8','MTP_HEAD_PROXY'):
            self.assertEqual(env['STRATA_'+key],'0')
        launch.rdna2_preset({'RdnaPreset':'fast'},env)
        self.assertEqual(env['STRATA_EXP_MODE'],'8')
        self.assertEqual(env['STRATA_EXP_DOWN_EXPDEC'],'2')
    def test_rdna2_options(self):
        cfg={'args':[]}
        launch.rdna2_options(dict(Context='262144', KV='nvfp4', Effort='none'), cfg)
        self.assertEqual(cfg['args'], [])
        self.assertEqual(cfg['thinking'], 'off')
        self.assertEqual(cfg['env']['STRATA_VERIFY_ASYNC_LAUNCH'], '0')
        self.assertEqual(cfg['env']['STRATA_ATTN_V3'], '0')
        launch.rdna2_options(dict(Context='524288', KV='nvfp4', Effort='high'), cfg)
        self.assertEqual(cfg['args'], ['--rope-scaling','yarn','--rope-scale','2.00','--yarn-orig-ctx','262144'])
        with self.assertRaises(ValueError):
            launch.rdna2_options(dict(KV='int8'), cfg)

    def test_export_and_upstream_mtp_arguments_without_engine(self):
        import sys
        backend=PROJECT/'backend'
        self.enterContext(patch.object(sys, 'path', [str(PROJECT/'src'),str(backend/'terminal'),*sys.path]))
        from release import DEFAULT_SETTINGS
        from serve import qwen4_kind
        with tempfile.TemporaryDirectory() as tmp, patch.object(launch,'root',backend):
            base=Path(tmp)
            for rel in ['trunk.gguf','pack/dense.bin','pack/index.txt','pack/tokenizer/tokenizer.json',
                        'mtp-rt-blk40/dense.bin','mtp-rt-blk40/experts.bin']:
                file=base/rel;file.parent.mkdir(parents=True,exist_ok=True);file.touch()
            settings=dict(DEFAULT_SETTINGS, Model=tmp,Native=str(base/'trunk.gguf'),Vision='关闭',PleOn='关闭',
                          Spec='4',Threshold='0.35',Experimental='开启',QwenDraftPack='missing',QwenDraftConf='unused')
            before=Path.cwd()
            try:
                os.chdir(backend)
                with patch.object(qwen4_kind,'probe',side_effect=AssertionError):
                    for mode in ['开启','关闭']:
                        out=base/'config.json'
                        launch.prepare(dict(settings,MtpOn=mode),out)
                        cfg=json.loads(out.read_text('utf8'))
                        self.assertNotIn('STRATA_POOL_SPIN_US',cfg['env'])
                        self.assertNotIn('--draft-model',cfg['args'])
                        self.assertIn('qwen4-35b-a3b',cfg['aliases'])
                        self.assertEqual(cfg['env']['STRATA_GFX103_FAST_DEFAULTS'],'1')
                        args=qwen4_kind.extra_args(cfg,cfg['args'],exe=None,announce=False)
                        self.assertEqual(args.count('--mtp'),int(mode=='开启'))
                        self.assertEqual(args.count('--spec'),1)
                        self.assertEqual(args[args.index('--spec')+1],'4' if mode=='开启' else '2')
                        if mode=='开启':self.assertEqual(args[args.index('--spec-min-p')+1],'0.35')
            finally:os.chdir(before)

    def test_mixed_v7_and_upstream_q4s_are_distinct(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(launch,'root',Path(tmp)):
            root=Path(tmp); (root/'pack').mkdir(); (root/'bin').mkdir()
            (root/'bin/BUILD.json').write_text(json.dumps({'sha256':{'strata.exe':'d4676ced79daf2fbca9089fa3f8d4a36dd9347946698c56ae237baca36db7d03'}}))
            index=root/'pack/native_experts.txt'
            for version in (6,7):
                index.write_text(f'# strata native experts v{version}: layer g_type u_type d_type offset blob_bytes\n')
                with self.assertRaises(ValueError):launch.check_expert_engine(root/'pack')
            index.write_text('# strata native experts v6: Q4S\nsk 0 0\n')
            launch.check_expert_engine(root/'pack')

    def test_mixed_v6_index_is_not_rewritten_as_legacy_v3(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'pack').mkdir()
            data='# strata native experts v6: layer g_type u_type d_type offset blob_bytes gate_off up_off down_off\n'+''.join(
                f'{i} 17 22 18 0 1048576 100 200 300\n' for i in range(40))
            index=root/'pack/native_experts.txt';index.write_text(data,encoding='utf-8')
            before=Path.cwd()
            try:
                os.chdir(root)
                with patch.object(launch,'root',root):launch.update_index({'ora-00001-of-00002.gguf':123},root/'models')
            finally:os.chdir(before)
            self.assertEqual(index.read_text('utf-8'),data)

    def test_lora_is_opt_in_and_disabled_paths_are_untouched(self):
        native=Path('base.gguf');pack=Path('pack')
        for settings in ({},{'LoraOn':'关闭','LoraPath':'missing','LoraScale':'invalid'}):
            self.assertEqual(launch.lora_paths(settings,native,pack,True),(pack,native,None))

    def test_lora_missing_path_and_incompatible_dense_mode_fail(self):
        with self.assertRaises(ValueError):launch.lora_paths({'LoraOn':'开启'},Path('base'),Path('pack'),False)
        with self.assertRaises(ValueError):launch.lora_paths({'LoraOn':'开启','DenseSame':'关闭','LoraPath':'test'},Path('base'),Path('pack'),False)

    def test_legacy_config_enables_checkpoints_not_parking(self):
        args = launch.cache_arguments({'Cache': '0', 'Slots': '4'})
        self.assertEqual(args[:4], ['--prompt-cache', '6', '--prompt-cache-every', '4096'])
        self.assertIn('--prompt-cache-tail', args)
        self.assertIn('--prompt-cache-spread', args)
        self.assertEqual(args[4:8], ['--conversation-cache-mib', '0', '--conversation-cache-slots', '0'])

    def test_disable(self):
        args = launch.cache_arguments({'PromptCache': '0'})
        self.assertEqual(args[1], '0')
        self.assertNotIn('--prompt-cache-tail', args)
        self.assertNotIn('--prompt-cache-spread', args)

    def test_zero_interval_disables_tail(self):
        args = launch.cache_arguments({'CacheEvery': '0'})
        self.assertNotIn('--prompt-cache-tail', args)

    def test_optional_parking(self):
        args = launch.cache_arguments({'Cache': '2048', 'Slots': '2'})
        self.assertEqual(args[4:8], ['--conversation-cache-mib', '2048', '--conversation-cache-slots', '2'])

    def test_toggle_values_remain_canonical(self):
        args = launch.cache_arguments({'CacheTail': '关闭', 'CacheSpread': '关闭'})
        self.assertNotIn('--prompt-cache-tail', args)
        self.assertNotIn('--prompt-cache-spread', args)

    def test_invalid_values(self):
        for key, values in {'PromptCache': ['-1', '65', True, '1.5'],
                            'CacheEvery': ['-1', '524289'],
                            'Cache': ['-1', '16385'], 'Slots': ['0', '129']}.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    launch.cache_arguments({key: value})

    def test_translation_does_not_change_arguments(self):
        with patch.dict(os.environ, STRATA_HYBRID_LANGUAGE='en'):
            english = launch.cache_arguments({})
        with patch.dict(os.environ, STRATA_HYBRID_LANGUAGE='zh-CN'):
            self.assertEqual(english, launch.cache_arguments({}))

    def test_error_language(self):
        with patch.dict(os.environ, STRATA_HYBRID_LANGUAGE='en'):
            with self.assertRaisesRegex(ValueError, 'Invalid cache setting: PromptCache'):
                launch.cache_arguments({'PromptCache': 'invalid'})

    def test_deployed_launcher_matches_source(self):
        self.assertEqual((PROJECT / 'src/launch.py').read_bytes(), (PROJECT / 'backend/launch.py').read_bytes())

    def test_user_configuration_is_not_migrated_in_place(self):
        # The shipped launcher supplies missing defaults without rewriting manager.json.
        config = json.loads((PROJECT / 'backend/manager.json').read_text('utf-8-sig'))
        before = dict(config)
        launch.cache_arguments(config)
        self.assertEqual(config, before)


if __name__ == '__main__':
    unittest.main()
