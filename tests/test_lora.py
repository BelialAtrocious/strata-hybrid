"""Small synthetic fixtures only: no downloads, GPU, torch or real model required."""
import contextlib
import gc
import io
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
import lora_support as L
G = L.tools(PROJECT / 'backend')
Q = G.GGMLQuantizationType


def save_safe(path, tensors):
    header, chunks, offset = {}, [], 0
    for name, value in tensors.items():
        value = np.asarray(value, dtype='<f4')
        raw = value.tobytes()
        header[name] = {'dtype': 'F32', 'shape': list(value.shape), 'data_offsets': [offset, offset+len(raw)]}
        chunks.append(raw)
        offset += len(raw)
    raw = json.dumps(header).encode('utf-8')
    Path(path).write_bytes(struct.pack('<Q', len(raw)) + raw + b''.join(chunks))


def save_gguf(path, tensors, meta=None):
    w = G.GGUFWriter(path, arch='qwen4exp')
    for key, value in (meta or {}).items():
        if isinstance(value, str): w.add_string(key, value)
        elif isinstance(value, float): w.add_float32(key, value)
        else: w.add_uint32(key, value)
    for name, (value, dtype) in tensors.items():
        w.add_tensor(name, G.quants.quantize(value, dtype), raw_dtype=dtype)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


class LoraTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='strata-lora-test-',dir=Path(os.environ['LOCALAPPDATA'])/'Temp/opencode')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.native = self.root / 'base.gguf'
        self.pack = self.root / 'pack'; self.pack.mkdir()
        self.cache = self.root / 'cache'
        self.adapter = self.root / 'adapter'; self.adapter.mkdir()
        self.meta = {'qwen4exp.ssm.group_count': 2, 'qwen4exp.ssm.time_step_rank': 4,
                     'qwen4exp.ssm.inner_size': 32, 'qwen4exp.ssm.state_size': 8,
                     'qwen4exp.embedding_length': 32, 'qwen4exp.block_count': 4}
        rng = np.random.default_rng(42)
        self.values = {
            'blk.3.attn_q.weight': (rng.normal(size=(32,32)).astype('f4'), Q.Q8_0),
            'blk.3.attn_k.weight': (rng.normal(size=(32,32)).astype('f4'), Q.BF16),
            'blk.0.ssm_alpha.weight': (rng.normal(size=(4,32)).astype('f4'), Q.BF16),
            'blk.0.attn_qkv.weight': (rng.normal(size=(64,32)).astype('f4'), Q.Q8_0),
            'blk.0.attn_gate.weight': (rng.normal(size=(32,32)).astype('f4'), Q.Q8_0),
            'blk.0.ssm_out.weight': (rng.normal(size=(32,32)).astype('f4'), Q.Q8_0),
            'blk.0.ffn_up_shexp.weight': (rng.normal(size=(32,32)).astype('f4'), Q.Q8_0),
        }
        save_gguf(self.native, self.values, self.meta)
        self.base = G.GGUFReader(self.native)
        self.byname = {t.name:t for t in self.base.tensors}
        rows, data = [], bytearray()
        for t in self.base.tensors:
            n_in,n_out = map(int,t.shape)
            offset = len(data); packed = t.tensor_type == Q.BF16
            if packed: data += t.data.tobytes()
            size = len(data)-offset
            rows.append(' '.join(map(str,[t.name,0,4 if packed else 0,offset,size,offset,size,
                                         n_in,n_out,0 if packed else 8,0,1 if packed else 32,0,0,0,0,0,0,0])))
        (self.pack/'dense.bin').write_bytes(data)
        (self.pack/'index.txt').write_text('\n'.join(rows)+'\n',encoding='utf-8')
        (self.pack/'native_experts.txt').write_text('# synthetic experts index\n',encoding='utf-8')
        self.cfg = {'peft_type':'LORA','base_model_name_or_path':'Qwen/Qwen4-35B-A3B',
                    'bias':'none','r':2,'lora_alpha':4,'rank_pattern':{},'alpha_pattern':{}}
        self.a = rng.normal(size=(2,32)).astype('f4')*.1
        self.b = rng.normal(size=(32,2)).astype('f4')*.1
        self.save_peft()

    def tearDown(self):
        # numpy memmaps keep Windows files open while fixture tensor views live.
        self.byname.clear()
        self.base=None
        gc.collect()

    def save_peft(self, module='model.layers.3.self_attn.q_proj', a=None, b=None):
        (self.adapter/'adapter_config.json').write_text(json.dumps(self.cfg),encoding='utf-8')
        save_safe(self.adapter/'adapter_model.safetensors',{
            'base_model.model.'+module+'.lora_A.weight': self.a if a is None else a,
            'base_model.model.'+module+'.lora_B.weight': self.b if b is None else b})

    def prepare(self, scale='1', create=True, adapter=None):
        with contextlib.redirect_stdout(io.StringIO()):
            return L.prepare_adapter(PROJECT/'backend',self.native,self.pack,adapter or self.adapter,
                                     scale,create=create,cache_root=self.cache)

    def matrix(self, name):
        t=self.byname[name]
        return G.quants.dequantize(t.data,t.tensor_type).reshape(tuple(reversed(t.shape)))

    def test_q8_merge_matches_numpy_and_preserves_sources(self):
        originals={p:L.digest(p) for p in [self.native,*self.pack.iterdir()]}
        pack,dense,report=self.prepare()
        t=next(t for t in G.GGUFReader(dense).tensors if t.name=='blk.3.attn_q.weight')
        expected=G.quants.quantize(self.matrix(t.name)+2*(self.b@self.a),Q.Q8_0)
        np.testing.assert_array_equal(t.data,expected)
        self.assertEqual(report['projections'],1)
        self.assertEqual((pack/'dense.bin').read_bytes(),(self.pack/'dense.bin').read_bytes())
        for p,h in originals.items():self.assertEqual(L.digest(p),h)
        for t in G.GGUFReader(dense).tensors:
            if t.name!='blk.3.attn_q.weight':np.testing.assert_array_equal(t.data,self.byname[t.name].data)

    def test_bf16_projection_updates_copied_pack(self):
        self.save_peft('model.layers.3.self_attn.k_proj')
        before=(self.pack/'dense.bin').read_bytes()
        pack,dense,_=self.prepare()
        row=L.read_index(self.pack)['blk.3.attn_k.weight']; offset,length=int(row[3]),int(row[4])
        expected=G.quants.quantize(self.matrix(row[0])+2*(self.b@self.a),Q.BF16).tobytes()
        data=(pack/'dense.bin').read_bytes()
        self.assertEqual(data[offset:offset+length],expected)
        self.assertEqual(data[:offset],before[:offset]);self.assertEqual(data[offset+length:],before[offset+length:])

    def test_gdn_all_permutations_match_explicit_group_to_tile(self):
        rng=np.random.default_rng(8)
        for suffix,shape in [('attn_qkv',(64,32)),('attn_gate',(32,32)),
                             ('ssm_alpha',(4,32)),('ssm_beta',(4,32)),('ssm_out',(32,32))]:
            a=rng.normal(size=(2,shape[1])).astype('f4');b=rng.normal(size=(shape[0],2)).astype('f4')
            ar,br=L.reorder('blk.0.'+suffix+'.weight',a,b,self.meta)
            delta=b@a
            if suffix=='attn_qkv':expected=np.concatenate((delta[:32],delta[32:].reshape(2,2,8,32).transpose(1,0,2,3).reshape(32,32)))
            elif suffix=='attn_gate':expected=delta.reshape(2,2,8,32).transpose(1,0,2,3).reshape(32,32)
            elif suffix in ('ssm_alpha','ssm_beta'):expected=delta.reshape(2,2,32).transpose(1,0,2).reshape(4,32)
            else:expected=delta.reshape(32,2,2,8).transpose(0,2,1,3).reshape(32,32)
            np.testing.assert_allclose(br@ar,expected,rtol=1e-5,atol=1e-5)

    def test_scale_zero_returns_unmodified_paths_without_cache(self):
        pack,native,report=self.prepare('0')
        self.assertEqual(pack,self.pack);self.assertEqual(native,self.native)
        self.assertFalse(self.cache.exists());self.assertEqual(report['mode'],'scale-zero-base-unchanged')

    def test_readonly_inspection_creates_nothing(self):
        self.prepare(create=False)
        self.assertFalse(self.cache.exists())

    def test_cache_reuse_and_tamper_rejection(self):
        pack,dense,_=self.prepare(); stamp=dense.stat().st_mtime_ns
        self.prepare();self.assertEqual(dense.stat().st_mtime_ns,stamp)
        with (pack/'dense.bin').open('r+b') as f:f.write(b'X')
        with self.assertRaisesRegex(L.LoraError,'incomplete or changed'):self.prepare()

    def test_already_merged_pack_is_rejected(self):
        pack,dense,_=self.prepare()
        with self.assertRaisesRegex(L.LoraError,'already merged'):
            L.prepare_adapter(PROJECT/'backend',self.native,pack,self.adapter,create=False)

    def test_scale_is_part_of_cache_identity(self):
        _,first,_=self.prepare('1');_,second,_=self.prepare('-1')
        self.assertNotEqual(first,second)

    def test_invalid_scale(self):
        for value in ('nan','inf','-inf','9','bad',True):
            with self.subTest(value=value),self.assertRaises(L.LoraError):self.prepare(value)

    def test_unsupported_target_fails_before_any_cache_write(self):
        self.save_peft('model.layers.0.mlp.experts.0.gate_proj')
        with self.assertRaisesRegex(L.LoraError,'Unsupported adapter tensor'):self.prepare()
        self.assertFalse(self.cache.exists())

    def test_unsupported_peft_options_are_not_silently_ignored(self):
        for key,value in [('use_dora',True),('modules_to_save',['lm_head']),('bias','all'),('fan_in_fan_out',True)]:
            original=dict(self.cfg);self.cfg[key]=value;self.save_peft()
            with self.subTest(key=key),self.assertRaises(L.LoraError):self.prepare()
            self.cfg=original

    def test_wrong_base_and_shape_rejected(self):
        self.cfg['base_model_name_or_path']='Qwen/Qwen3-8B';self.save_peft()
        with self.assertRaises(L.LoraError):self.prepare()
        self.cfg['base_model_name_or_path']='Qwen/Qwen4-35B-A3B';self.save_peft(b=np.ones((31,2)))
        with self.assertRaisesRegex(L.LoraError,'does not match'):self.prepare()

    def test_rs_lora_scaling_and_patterns(self):
        self.cfg.update(use_rslora=True,alpha_pattern={'self_attn.q_proj':3})
        self.save_peft()
        _,_,meta,ad,_=L.plan(PROJECT/'backend',self.native,self.pack,self.adapter,1)
        a,b,factor=ad.matrices('blk.3.attn_q.weight',meta,1,G)
        self.assertAlmostEqual(factor,3/np.sqrt(2))

    def test_gguf_adapter_matches_peft(self):
        path=self.root/'adapter.gguf'
        save_gguf(path,{'blk.3.attn_q.weight.lora_a':(self.a,Q.F32),
                        'blk.3.attn_q.weight.lora_b':(self.b,Q.F32)},
                  {'general.type':'adapter','adapter.type':'lora','adapter.lora.alpha':4.0})
        _,peft,_=self.prepare();_,gguf,_=self.prepare(adapter=path)
        p={t.name:t for t in G.GGUFReader(peft).tensors}
        for t in G.GGUFReader(gguf).tensors:np.testing.assert_array_equal(t.data,p[t.name].data)

    def test_safetensors_overlap_and_nonfinite_rejected(self):
        path=self.root/'bad.safetensors'
        header={'a':{'dtype':'F32','shape':[1,1],'data_offsets':[0,4]},
                'b':{'dtype':'F32','shape':[1,1],'data_offsets':[0,4]}}
        raw=json.dumps(header).encode();path.write_bytes(struct.pack('<Q',len(raw))+raw+bytes(4))
        with self.assertRaisesRegex(L.LoraError,'Overlapping'):L.SafeFile(path)
        save_safe(path,{'a':np.array([[np.nan]])})
        with self.assertRaisesRegex(L.LoraError,'non-finite'):L.SafeFile(path).read('a')

    def test_shard_path_escape_rejected(self):
        (self.adapter/'adapter_model.safetensors.index.json').write_text(json.dumps({'weight_map':{'x':'../escape.safetensors'}}))
        with self.assertRaisesRegex(L.LoraError,'unsafe shard path'):self.prepare()

    def test_cache_lock_contention_fails_closed(self):
        with L.cache_lock(self.root/'lock'):
            with self.assertRaisesRegex(L.LoraError,'another process'):
                with L.cache_lock(self.root/'lock'):pass

    def test_disk_failure_never_leaves_a_finished_cache(self):
        with patch.object(L.shutil,'disk_usage',return_value=type('Disk',(),{'free':0})()):
            with self.assertRaisesRegex(L.LoraError,'disk space'):self.prepare()
        self.assertFalse(list(self.cache.glob('*/manifest.json')))

    def test_failure_cleans_only_its_new_partial_folder(self):
        keep=self.root/'keep';keep.write_text('user data')
        with patch.object(G.quants,'quantize',side_effect=RuntimeError('simulated conversion failure')):
            with self.assertRaises(RuntimeError):self.prepare()
        self.assertEqual(keep.read_text(),'user data')
        self.assertFalse(list(self.cache.glob('*.partial-*')))

    def test_deployed_helper_matches_source(self):
        self.assertEqual((PROJECT/'src/lora_support.py').read_bytes(),(PROJECT/'backend/lora_support.py').read_bytes())


if __name__=='__main__':unittest.main()
