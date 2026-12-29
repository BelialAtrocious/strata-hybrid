import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

PROJECT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('llama_support',PROJECT/'src/llama_support.py')
llama=importlib.util.module_from_spec(spec);spec.loader.exec_module(llama)


class LlamaTests(unittest.TestCase):
    def setUp(self):
        tmp=self.enterContext(tempfile.TemporaryDirectory())
        self.root=Path(tmp);(self.root/'llama').mkdir();(self.root/'llama/llama-server.exe').touch()
        (self.root/'llama/ggml-hip.dll').touch()
        self.model=self.root/'dense.gguf';self.model.write_bytes(b'GGUFtest')
        self.settings=dict(LlamaModel=str(self.model),Port='8179',Host='127.0.0.1')

    def test_dense_direct_no_strata_flags_or_model_writes(self):
        before=self.model.read_bytes()
        cfg=llama.config(self.root,self.settings)
        self.assertEqual(self.model.read_bytes(),before)
        self.assertEqual(cfg['backend_kind'],'llama.cpp')
        self.assertEqual(cfg['args'][cfg['args'].index('--model')+1],str(self.model))
        for flag in ('--pack','--native','--mtp','--ple-gguf','--moe-cache-fit'):self.assertNotIn(flag,cfg['args'])

    def test_split_model_requires_all_shards_and_first(self):
        first=self.root/'moe-00001-of-00002.gguf';first.write_bytes(b'GGUF')
        settings=dict(self.settings,LlamaModel=str(first))
        with self.assertRaises(FileNotFoundError):llama.config(self.root,settings)
        second=self.root/'moe-00002-of-00002.gguf';second.write_bytes(b'GGUF')
        self.assertEqual(llama.model_file(settings),first)
        with self.assertRaises(ValueError):llama.model_file(dict(settings,LlamaModel=str(second)))

    def test_auto_detection_refuses_ambiguity(self):
        settings=dict(Model=str(self.root))
        self.assertEqual(llama.model_file(settings),self.model)
        (self.root/'other.gguf').write_bytes(b'GGUF')
        with self.assertRaises(ValueError):llama.model_file(settings)

    def test_invalid_settings_fail_closed(self):
        for key,value in [('LlamaContext','0'),('LlamaThreads','-1'),('LlamaGpuLayers','--bad'),('Host','0.0.0.0'),
                          ('LlamaKV','nvfp4'),('Port','65536'),('LoraOn','开启'),('temperature','nan'),('top_k','1.5')]:
            with self.subTest(key=key),self.assertRaises(ValueError):llama.config(self.root,dict(self.settings,**{key:value}))

    def test_opt_in_moe_and_thinking_off(self):
        args=llama.config(self.root,dict(self.settings,LlamaMoeCache='开启',Effort='none'))['args']
        self.assertIn('--moe-cache-fit',args)
        self.assertIn('{"enable_thinking":false}',args)
        self.assertEqual(args[args.index('--reasoning-budget')+1],'0')

    def test_missing_hip_does_not_silently_fall_back_to_cpu(self):
        (self.root/'llama/ggml-hip.dll').unlink()
        with self.assertRaisesRegex(FileNotFoundError,'HIP plugin'):
            llama.config(self.root,self.settings)
        args=llama.config(self.root,dict(self.settings,LlamaGpuLayers='0'))['args']
        self.assertEqual(args[args.index('--device')+1],'none')
        with self.assertRaisesRegex(ValueError,'CPU-only'):
            llama.config(self.root,dict(self.settings,LlamaGpuLayers='0',LlamaMoeCache='开启'))

    def test_readiness_cleans_up_failed_child(self):
        cfg=dict(exe='child',args=[],host='127.0.0.1',port=18191,cwd=str(self.root))
        with patch.object(llama.subprocess,'Popen') as factory:
            proc=factory.return_value;proc.poll.return_value=1;proc.wait.return_value=1
            with self.assertRaisesRegex(RuntimeError,'code 1'):llama.run(cfg)

    def test_deployed_launcher_matches_source(self):
        self.assertEqual((PROJECT/'src/llama_support.py').read_bytes(),(PROJECT/'backend/llama_support.py').read_bytes())


if __name__=='__main__':unittest.main()
