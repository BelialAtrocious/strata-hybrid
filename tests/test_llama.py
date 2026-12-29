import importlib.util
import os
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

    def test_builtin_mtp_does_not_require_external_draft(self):
        args=llama.config(self.root,dict(self.settings,LlamaSpecType='draft-mtp',LlamaDraftMax='4'))['args']
        self.assertEqual(args[args.index('--spec-type')+1],'draft-mtp')
        self.assertNotIn('--spec-draft-model',args)
        self.assertEqual(args[args.index('--spec-draft-n-max')+1],'4')

    def test_dflash_requires_and_forwards_matching_draft_selection(self):
        for kind in ('draft-simple','draft-eagle3','draft-dflash','draft-dflash2','draft-dspark','draft-lilicorr'):
            with self.subTest(kind=kind):
                settings=dict(self.settings,LlamaSpecType=kind)
                with self.assertRaisesRegex(ValueError,'matching draft'):llama.config(self.root,settings)
                draft=self.root/'dflash.gguf';draft.write_bytes(b'GGUFtest')
                args=llama.config(self.root,dict(settings,LlamaDraftModel=str(draft),LlamaDraftGpuLayers='0'))['args']
                self.assertEqual(args[args.index('--spec-draft-model')+1],str(draft))
                self.assertEqual(args[args.index('--spec-draft-device')+1],'none')

    def test_cpu_vision_does_not_disable_main_gpu(self):
        proj=self.root/'mmproj.gguf';proj.write_bytes(b'GGUFtest')
        args=llama.config(self.root,dict(self.settings,LlamaVision='cpu',LlamaProjector=str(proj)))['args']
        self.assertIn('--no-mmproj-offload',args)
        self.assertEqual(args[args.index('--mmproj-device')+1],'none')
        self.assertNotIn('--device',args)
        self.assertEqual(args[args.index('--gpu-layers')+1],'auto')
        args=llama.config(self.root,dict(self.settings,LlamaVision='gpu',LlamaProjector=str(proj)))['args']
        self.assertIn('--mmproj-offload',args)
        with self.assertRaises(ValueError):llama.config(self.root,dict(self.settings,LlamaVision='cpu'))

    def test_disabled_sidecars_are_never_opened(self):
        args=llama.config(self.root,dict(self.settings,LlamaDraftModel='missing.gguf',LlamaProjector='missing.gguf'))['args']
        self.assertIn('--no-mmproj',args)
        self.assertNotIn('--mmproj',args)
        self.assertNotIn('--spec-draft-model',args)

    def test_general_runtime_controls(self):
        args=llama.config(self.root,dict(self.settings,LlamaBatch='1024',LlamaUbatch='256',LlamaParallel='2',LlamaFlash='off',LlamaKV='q5_0'))['args']
        for flag,value in [('--batch-size','1024'),('--ubatch-size','256'),('--parallel','2'),('--flash-attn','off'),('--cache-type-k','q5_0')]:
            self.assertEqual(args[args.index(flag)+1],value)
        self.assertIn('--offline',args)

    def test_invalid_advanced_controls(self):
        for extra in [dict(LlamaUbatch='4096'),dict(LlamaParallel='0'),dict(LlamaFlash='yes'),
                      dict(LlamaSpecType='mtp'),dict(LlamaSpecType='draft-mtp',LlamaDraftPMin='nan'),
                      dict(LlamaSpecType='draft-mtp',LlamaDraftMin='4',LlamaDraftMax='3')]:
            with self.subTest(extra=extra),self.assertRaises(ValueError):llama.config(self.root,dict(self.settings,**extra))

    def test_auto_detection_excludes_sidecar_models(self):
        for name in ('dflash-model.gguf','draft-model.gguf','mtp-head.gguf','mmproj-model.gguf','eagle3.gguf'):
            (self.root/name).write_bytes(b'GGUF')
        self.assertEqual(llama.model_file({'Model':str(self.root)}),self.model)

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

    def test_child_environment_isolated_without_mutating_parent(self):
        cfg=llama.config(self.root,self.settings)
        inherited=dict(STRATA_EXP_MODE='8',GLIMMER_TEST='1',LLAMA_ARG_MODEL='wrong.gguf',
                       LLAMA_API_KEY='unwanted-key',MTMD_BACKEND_DEVICE='wrong',PATH='system-path',ROCM_HOME='wrong')
        with patch.dict(os.environ,inherited),patch.object(llama.socket,'socket') as sock,patch.object(llama.subprocess,'Popen') as factory:
            sock.return_value.__enter__.return_value.connect_ex.return_value=1
            proc=factory.return_value;proc.poll.return_value=0;proc.wait.return_value=0
            llama.run(cfg)
            env=factory.call_args.kwargs['env']
            for key in inherited:
                if key not in ('PATH','ROCM_HOME'):self.assertNotIn(key,env)
            for key in ('HIP_PATH','ROCM_PATH','ROCM_HOME'):self.assertEqual(env[key],str(self.root/'llama'))
            self.assertEqual(env['ROCBLAS_TENSILE_LIBPATH'],str(self.root/'llama/rocblas/library'))
            self.assertEqual(env['PATH'].split(os.pathsep)[0],str(self.root/'llama'))
            self.assertEqual(env['GGML_CUDA_DISABLE_GRAPHS'],'1')
            self.assertEqual(os.environ['LLAMA_API_KEY'],'unwanted-key')

    def test_occupied_port_never_starts_a_child(self):
        with patch.object(llama.socket,'socket') as sock,patch.object(llama.subprocess,'Popen') as factory:
            sock.return_value.__enter__.return_value.connect_ex.return_value=0
            with self.assertRaisesRegex(OSError,'active listener'):llama.run(llama.config(self.root,self.settings))
            factory.assert_not_called()

    def test_deployed_launcher_matches_source(self):
        self.assertEqual((PROJECT/'src/llama_support.py').read_bytes(),(PROJECT/'backend/llama_support.py').read_bytes())


if __name__=='__main__':unittest.main()
