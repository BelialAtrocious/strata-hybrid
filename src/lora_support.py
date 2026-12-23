"""Opt-in, load-time LoRA merging for the existing Strata q4_lite engine.

No torch, pickle, remote code, model downloads or changes to source weights.
PEFT matrices are mapped using llama.cpp's Qwen4Exp converter convention.
Quantized projections become Q8_0; packed small projections retain their pack
format. This is an approximate merge onto a quantized base, NOT runtime LoRA.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import tempfile
from contextlib import contextmanager

SCHEMA = 1
TARGETS = {
    'self_attn.q_proj': 'attn_q', 'self_attn.k_proj': 'attn_k',
    'self_attn.v_proj': 'attn_v', 'self_attn.o_proj': 'attn_output',
    'linear_attn.in_proj_qkv': 'attn_qkv', 'linear_attn.in_proj_z': 'attn_gate',
    'linear_attn.in_proj_a': 'ssm_alpha', 'linear_attn.in_proj_b': 'ssm_beta',
    'linear_attn.out_proj': 'ssm_out',
    'mlp.shared_expert.gate_proj': 'ffn_gate_shexp',
    'mlp.shared_expert.up_proj': 'ffn_up_shexp',
    'mlp.shared_expert.down_proj': 'ffn_down_shexp',
}
PACKED = {'ssm_alpha', 'ssm_beta'}
KEY = re.compile(r'^(?:(?:base_model|model|language_model)\.)*layers\.(\d+)\.(.+)\.lora_([AB])(?:\.default)?\.weight$')
GGKEY = re.compile(r'^(blk\.\d+\.([a-z_]+)\.weight)\.lora_([ab])$')


class LoraError(ValueError):
    pass


def number(value, name='LoRA scale', minimum=None, maximum=None):
    if isinstance(value, bool):
        raise LoraError(f'{name}: expected a number, not a boolean')
    try:
        n = float(value)
    except (ValueError, TypeError, OverflowError):
        raise LoraError(f'{name}: expected a finite number') from None
    if not math.isfinite(n) or (minimum is not None and n < minimum) or (maximum is not None and n > maximum):
        raise LoraError(f'{name}: number outside the supported range')
    return n


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def json_file(path):
    if Path(path).stat().st_size > 8 * 1024 * 1024:
        raise LoraError(f'JSON is too large: {path}')
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _unique(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise LoraError(f'Duplicate JSON key: {key}')
        out[key] = value
    return out


class SafeFile:
    """A bounded safetensors reader. Reads only float matrices, never code."""
    def __init__(self, path):
        self.path = Path(path)
        size = self.path.stat().st_size
        with self.path.open('rb') as f:
            raw = f.read(8)
            if len(raw) != 8:
                raise LoraError('Truncated safetensors header')
            length, = struct.unpack('<Q', raw)
            if length < 2 or length > 8 * 1024 * 1024 or length > size - 8:
                raise LoraError('Invalid safetensors header length')
            self.entries = json.loads(f.read(length), object_pairs_hook=_unique)
        self.start = length + 8
        spans = []
        for name, info in self.entries.items():
            if name == '__metadata__':
                continue
            if not isinstance(info, dict) or info.get('dtype') not in ('F32', 'F16', 'BF16'):
                raise LoraError(f'{name}: only F32, F16 and BF16 adapter tensors are supported')
            shape, offsets = info.get('shape'), info.get('data_offsets')
            if (not isinstance(shape, list) or len(shape) != 2 or
                    any(type(d) is not int or d < 1 or d > 1048576 for d in shape)):
                raise LoraError(f'{name}: expected a nonempty 2-D matrix')
            if not isinstance(offsets, list) or len(offsets) != 2 or any(type(o) is not int for o in offsets):
                raise LoraError(f'{name}: invalid tensor offsets')
            lo, hi = offsets
            expected = math.prod(shape) * (4 if info['dtype'] == 'F32' else 2)
            if lo < 0 or hi - lo != expected or hi > size - self.start:
                raise LoraError(f'{name}: tensor extends outside the file or has the wrong byte count')
            spans.append((lo, hi))
        at = 0
        for lo, hi in sorted(spans):
            if lo != at:
                raise LoraError('Overlapping or non-contiguous safetensors payloads')
            at = hi
        if at != size - self.start:
            raise LoraError('Unaccounted safetensors payload bytes')

    def read(self, name):
        import numpy as np
        info = self.entries[name]
        lo, hi = info['data_offsets']
        with self.path.open('rb') as f:
            f.seek(self.start + lo)
            raw = f.read(hi - lo)
        if len(raw) != hi - lo:
            raise LoraError(f'{name}: adapter changed while reading')
        if info['dtype'] == 'BF16':
            values = (np.frombuffer(raw, dtype='<u2').astype(np.uint32) << 16).view(np.float32)
        else:
            values = np.frombuffer(raw, dtype='<f4' if info['dtype'] == 'F32' else '<f2').astype(np.float32)
        if not np.isfinite(values).all():
            raise LoraError(f'{name}: non-finite adapter weights')
        return values.reshape(info['shape'])


def tools(backend):
    path = str(Path(backend) / 'terminal' / 'tools')
    if path not in sys.path:
        sys.path.insert(0, path)
    import strata_gguf as gg
    return gg


def pattern_value(patterns, module, default):
    for pattern, value in patterns.items():
        try:
            if re.fullmatch(r'(?:.*\.)?' + pattern, module):
                return value
        except re.error as error:
            raise LoraError(f'Invalid PEFT module pattern: {error}') from None
    return default


class Adapter:
    def __init__(self, path, gg):
        self.path = Path(path).resolve()
        self.pairs, self.files = {}, []
        self.gguf = self.path.suffix.lower() == '.gguf' and self.path.is_file()
        if self.gguf:
            self._gguf(gg)
        else:
            self._peft()
        if not self.pairs:
            raise LoraError('The adapter contains no supported LoRA tensors')
        for name, pair in self.pairs.items():
            if 'A' not in pair or 'B' not in pair:
                raise LoraError(f'{name}: missing lora_A or lora_B')

    def _add(self, base, ab, value):
        pair = self.pairs.setdefault(base, {})
        if ab in pair:
            raise LoraError(f'{base}: duplicate lora_{ab}')
        pair[ab] = value

    def _gguf(self, gg):
        self.reader = gg.GGUFReader(self.path)
        fields = self.reader.fields
        if (fields.get('general.type') is None or fields['general.type'].contents() != 'adapter' or
                fields.get('adapter.type') is None or fields['adapter.type'].contents() != 'lora' or
                fields['general.architecture'].contents() != 'qwen4exp'):
            raise LoraError('Expected a qwen4exp GGUF LoRA adapter')
        if 'adapter.lora.alpha' not in fields:
            raise LoraError('GGUF adapter is missing adapter.lora.alpha')
        self.alpha = number(fields['adapter.lora.alpha'].contents(), 'adapter alpha', 0)
        self.files.append(self.path)
        for tensor in self.reader.tensors:
            match = GGKEY.fullmatch(tensor.name)
            if not match or match[2] not in TARGETS.values():
                raise LoraError(f'Unsupported adapter tensor: {tensor.name}')
            if tensor.tensor_type not in (gg.GGMLQuantizationType.F32, gg.GGMLQuantizationType.F16, gg.GGMLQuantizationType.BF16):
                raise LoraError(f'{tensor.name}: adapter weights must be F32, F16 or BF16')
            if len(tensor.shape) != 2:
                raise LoraError(f'{tensor.name}: expected a matrix')
            self._add(match[1], match[3].upper(), tensor)

    def _peft(self):
        folder = self.path if self.path.is_dir() else self.path.parent
        cfg_path = folder / 'adapter_config.json'
        self.cfg = cfg = json_file(cfg_path)
        if cfg.get('peft_type') != 'LORA' or cfg.get('bias', 'none') != 'none':
            raise LoraError('Only plain PEFT LoRA with bias=none is supported')
        for key in ('use_dora', 'use_qalora', 'fan_in_fan_out', 'modules_to_save', 'lora_bias',
                    'layer_replication', 'trainable_token_indices', 'target_parameters',
                    'alora_invocation_tokens', 'use_bdlora', 'arrow_config', 'velora_config'):
            if cfg.get(key):
                raise LoraError(f'Unsupported PEFT option: {key}')
        base = str(cfg.get('base_model_name_or_path', '')).replace('\\', '/').lower()
        if not re.search(r'(?:^|/)qwen4-35b-a3b(?:$|/)', base):
            raise LoraError('This local backend supports adapters for Qwen/Qwen4-35B-A3B only')
        for key in ('rank_pattern', 'alpha_pattern'):
            if not isinstance(cfg.get(key) or {}, dict):
                raise LoraError(f'{key}: expected an object')
        self.files.append(cfg_path)
        index_path = folder / 'adapter_model.safetensors.index.json'
        if not self.path.is_dir():
            if self.path.suffix != '.safetensors':
                raise LoraError('Select a PEFT folder, adapter_model.safetensors, or LoRA GGUF')
            paths = [self.path]
            weight_map = None
        elif index_path.exists():
            weight_map = json_file(index_path)['weight_map']
            self.files.append(index_path)
            paths = sorted({(folder / p).resolve() for p in weight_map.values()})
            if any(not p.is_relative_to(folder.resolve()) or p.suffix != '.safetensors' for p in paths):
                raise LoraError('Adapter index contains an unsafe shard path')
        else:
            paths = [folder / 'adapter_model.safetensors']
            weight_map = None
        found = {}
        for path in paths:
            sf = SafeFile(path)
            self.files.append(path)
            for name in sf.entries:
                if name == '__metadata__':
                    continue
                if name in found:
                    raise LoraError(f'Duplicate adapter tensor: {name}')
                found[name] = path.name
                match = KEY.fullmatch(name)
                if not match or match[2] not in TARGETS:
                    raise LoraError(f'Unsupported adapter tensor: {name}')
                base = f'blk.{int(match[1])}.{TARGETS[match[2]]}.weight'
                self._add(base, match[3], (sf, name))
                self.pairs[base]['module'] = name.split('.lora_')[0]
        if weight_map is not None and found != weight_map:
            raise LoraError('Adapter shard index does not match the tensor payloads')

    def matrices(self, name, meta, scale, gg):
        import numpy as np
        pair = self.pairs[name]
        if self.gguf:
            a, b = (gg.quants.dequantize(pair[k].data, pair[k].tensor_type).astype(np.float32) for k in ('A', 'B'))
            # BF16 dequantizers return the logical matrix, like F32/F16.
            a = a.reshape(tuple(reversed(pair['A'].shape)))
            b = b.reshape(tuple(reversed(pair['B'].shape)))
            factor = self.alpha / a.shape[0] if self.alpha else 1.0
        else:
            a, b = (pair[k][0].read(pair[k][1]) for k in ('A', 'B'))
            rank = number(pattern_value(self.cfg.get('rank_pattern') or {}, pair['module'], self.cfg['r']), 'rank', 1, 4096)
            if rank != a.shape[0]:
                raise LoraError(f'{name}: declared PEFT rank does not match lora_A')
            alpha = number(pattern_value(self.cfg.get('alpha_pattern') or {}, pair['module'], self.cfg['lora_alpha']), 'alpha', 0)
            factor = alpha / (math.sqrt(rank) if self.cfg.get('use_rslora') else rank)
            a, b = reorder(name, a, b, meta)
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1] or not 1 <= a.shape[0] <= 4096:
            raise LoraError(f'{name}: incompatible A/B ranks')
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise LoraError(f'{name}: non-finite adapter weights')
        return a, b, number(factor * scale, 'effective LoRA scale')


def reorder(name, a, b, meta):
    """HF grouped GDN V heads -> tiled GGUF order; QSA/shared stay unchanged.

    Port of llama.cpp conversion/qwen.py::_LinearAttentionVReorderBase.
    Apply row permutations to B, column permutations to A, never to rank.
    """
    import numpy as np
    hk = int(meta['qwen4exp.ssm.group_count'])
    hv = int(meta['qwen4exp.ssm.time_step_rank'])
    width = int(meta['qwen4exp.ssm.inner_size'])
    dk = int(meta['qwen4exp.ssm.state_size'])
    if hk < 1 or hv < hk or hv % hk or width % hv:
        raise LoraError('Unsupported GDN head geometry')
    if hk == hv:
        return a, b
    dv = width // hv
    perm = np.arange(width).reshape(hk, hv // hk, dv).transpose(1, 0, 2).reshape(-1)
    suffix = name.split('.', 2)[2]
    if suffix == 'attn_qkv.weight':
        perm = np.concatenate((np.arange(2 * hk * dk), 2 * hk * dk + perm))
        if b.shape[0] != len(perm):
            raise LoraError(f'{name}: incompatible GDN QKV rows')
        b = b[perm]
    elif suffix == 'attn_gate.weight':
        if b.shape[0] != width:
            raise LoraError(f'{name}: incompatible GDN gate rows')
        b = b[perm]
    elif suffix in ('ssm_alpha.weight', 'ssm_beta.weight'):
        if b.shape[0] != hv:
            raise LoraError(f'{name}: incompatible GDN scalar-gate rows')
        b = b[np.arange(hv).reshape(hk, hv // hk).T.reshape(-1)]
    elif suffix == 'ssm_out.weight':
        if a.shape[1] != width:
            raise LoraError(f'{name}: incompatible GDN output columns')
        a = a[:, perm]
    return a, b


def source_stamp(path):
    path = Path(path).resolve()
    s = path.stat()
    return {'path': str(path), 'size': s.st_size, 'mtime_ns': s.st_mtime_ns}


def read_index(pack):
    rows = {}
    for line in (pack / 'index.txt').read_text(encoding='utf-8-sig').splitlines():
        if line and not line.startswith('#'):
            row = line.split()
            if row[0] in rows or len(row) < 13:
                raise LoraError('Invalid or duplicate pack index row')
            rows[row[0]] = row
    return rows


def check_base(meta, native, pack):
    if meta.get('general.architecture') != 'qwen4exp':
        raise LoraError('This adapter implementation requires qwen4exp')
    if 'strata_hybrid.lora.merge' in meta or (pack.parent / 'manifest.json').is_file():
        raise LoraError('Select the original base GGUF and Pack, not an already merged LoRA cache')
    if any('hadamard' in key.lower() for key in meta) or (pack / 'hadamard.txt').exists():
        raise LoraError('Hadamard-folded bases require a different adapter transform and are not supported')
    if meta.get('qwen4exp.nextn_predict_layers'):
        raise LoraError('Select a prepared trunk GGUF without an embedded MTP layer')
    if (pack / 'extra.bin').exists():
        raise LoraError('Packs with extra.bin are not supported; prepare a standalone pack')
    for name in ('index.txt', 'dense.bin', 'native_experts.txt'):
        if not (pack / name).is_file():
            raise LoraError(f'Incomplete source pack: missing {name}')
    if native.parent == pack or native.is_relative_to(pack):
        raise LoraError('Native GGUF must be outside the pack folder')


def plan(backend, native, pack, adapter_path, scale):
    gg = tools(backend)
    native, pack = Path(native).resolve(), Path(pack).resolve()
    scale = number(scale, minimum=-8, maximum=8)
    base = gg.GGUFReader(native)
    meta = {k: v.contents() for k, v in base.fields.items() if not k.startswith('GGUF.')}
    check_base(meta, native, pack)
    adapter = Adapter(adapter_path, gg)
    byname = {t.name: t for t in base.tensors}
    index = read_index(pack)
    matrices = {}
    for name in sorted(adapter.pairs):
        if name not in byname or name not in index:
            raise LoraError(f'{name}: target is absent from this base/pack')
        t = byname[name]
        a, b, factor = adapter.matrices(name, meta, scale, gg)
        if len(t.shape) != 2 or (int(t.shape[0]), int(t.shape[1])) != (a.shape[1], b.shape[0]):
            raise LoraError(f'{name}: adapter shape {b.shape[0]}x{a.shape[1]} does not match the base {tuple(t.shape)}')
        row = index[name]
        if (int(row[7]), int(row[8])) != (a.shape[1], b.shape[0]):
            raise LoraError(f'{name}: pack shape does not match base')
        suffix = name.split('.', 2)[2].removesuffix('.weight')
        if suffix in PACKED:
            if int(row[1]) != 0 or int(row[2]) != 4:
                raise LoraError(f'{name}: expected BF16 pack storage')
        elif int(row[2]) not in (0, 4) or a.shape[1] % 32:
            raise LoraError(f'{name}: this backend requires a native quantized or BF16 projection with width divisible by 32')
        matrices[name] = (a, b, factor)
    return gg, base, meta, adapter, matrices


@contextmanager
def cache_lock(path):
    import msvcrt
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as f:
        f.seek(0, 2)
        if not f.tell():
            f.write(b'0')
            f.flush()
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise LoraError('This LoRA cache is being prepared by another process; wait for it to finish') from None
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def _cache_valid(out, key):
    try:
        record = json_file(out / 'manifest.json')
        expected = {'dense.gguf', 'pack/index.txt', 'pack/dense.bin', 'pack/native_experts.txt'}
        return (record['key'] == key and record['schema'] == SCHEMA and
                isinstance(record['sha256'], dict) and set(record['sha256']) == expected and
                all((out / name).is_file() and digest(out / name) == sha for name, sha in record['sha256'].items()) and
                all(isinstance(sha, str) and re.fullmatch('[0-9a-f]{64}', sha) for sha in record['sha256'].values()))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def prepare_adapter(backend, native, pack, adapter_path, scale='1', *, create=True, cache_root=None):
    """Validate everything first, then publish a self-contained cache atomically.

    Returns (pack, dense_gguf, report). Scale 0 returns the original paths and
    never re-quantizes anything. create=False is a read-only preflight.
    """
    import numpy as np
    gg, base, meta, adapter, matrices = plan(backend, native, pack, adapter_path, scale)
    native, pack = Path(native).resolve(), Path(pack).resolve()
    report = {'mode': 'load-time-quantized-merge', 'projections': len(matrices), 'scale': float(scale),
              'targets': sorted(matrices), 'adapter': str(adapter.path)}
    if not create or float(scale) == 0:
        report['mode'] = 'validated-only' if not create else 'scale-zero-base-unchanged'
        return pack, native, report
    fingerprint = {'schema': SCHEMA, 'implementation': digest(__file__),
                   'tools': {n: digest(Path(backend) / 'terminal/tools' / n) for n in ('strata_gguf.py', 'strata_quants.py')},
                   'base': source_stamp(native), 'pack_dense': source_stamp(pack / 'dense.bin'),
                   'pack_index': digest(pack / 'index.txt'), 'experts_index': digest(pack / 'native_experts.txt'),
                   'adapter': {str(p): digest(p) for p in adapter.files}, 'scale': float(scale)}
    key = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode('utf-8')).hexdigest()
    cache_root = Path(cache_root) if cache_root else Path(backend) / 'lora-cache'
    cache_root = cache_root.resolve()
    if cache_root == pack or cache_root.is_relative_to(pack):
        raise LoraError('LoRA cache must be outside the source pack')
    out = cache_root / key
    report['cache'] = str(out)
    with cache_lock(cache_root / (key + '.lock')):
        if _cache_valid(out, key):
            print(f'LoRA: using validated cache ({len(matrices)} projections): {out}', flush=True)
            return out / 'pack', out / 'dense.gguf', report
        if out.exists():
            raise LoraError(f'LoRA cache is incomplete or changed. Remove this generated cache folder and retry: {out}')
        # Bound scratch use before creating partial outputs. Original files are never linked for writing.
        needed = (pack / 'dense.bin').stat().st_size + sum(t.n_bytes for t in base.tensors if t.name.startswith('blk.') and '_exps.' not in t.name)
        needed += sum(a.shape[1] * b.shape[0] * 2 for a, b, _ in matrices.values()) + 256 * 1024 * 1024
        if shutil.disk_usage(cache_root).free < needed:
            raise LoraError(f'Insufficient free disk space for LoRA cache (need about {needed // 1048576} MiB)')
        work = Path(tempfile.mkdtemp(prefix=key[:12] + '.partial-', dir=cache_root))
        try:
            dest = work / 'pack'
            dest.mkdir()
            # Only the files used by this prepared pack; never copy logs, settings, expert weights or a model source junction.
            for name in ('index.txt', 'dense.bin', 'native_experts.txt'):
                shutil.copyfile(pack / name, dest / name)
            index = read_index(pack)
            writer = gg.GGUFWriter(work / 'dense.gguf', arch='qwen4exp')
            try:
                for k, field in base.fields.items():
                    if k.startswith(('GGUF.', 'split.', 'tokenizer.')):
                        continue
                    writer.add_key_value(k, field.contents(), field.types[0], field.types[1] if len(field.types) > 1 else None)
                writer.add_string('strata_hybrid.lora.merge', key)
                # Keep ALL unchanged dense projections byte-for-byte. The engine's --native still reads the original
                # experts, embeddings and head; --native-dense-gguf reads this complete set of layer projections.
                for t in base.tensors:
                    if not t.name.startswith('blk.') or '_exps.' in t.name:
                        continue
                    raw, dtype = t.data, t.tensor_type
                    if t.name in matrices:
                        a, b, factor = matrices[t.name]
                        print(f'LoRA: merging {t.name} (rank {a.shape[0]}, effective scale {factor:g})', flush=True)
                        values = gg.quants.dequantize(t.data, t.tensor_type).astype(np.float32).reshape(b.shape[0], a.shape[1])
                        # A bounded row tile, even for large matrices.
                        for start in range(0, b.shape[0], 256):
                            values[start:start+256] += np.float32(factor) * (b[start:start+256] @ a)
                        if not np.isfinite(values).all():
                            raise LoraError(f'{t.name}: merged weights are non-finite')
                        packed_bf16 = int(index[t.name][2]) == 4
                        dtype = gg.GGMLQuantizationType.BF16 if packed_bf16 else gg.GGMLQuantizationType.Q8_0
                        raw = gg.quants.quantize(values, dtype)
                        if packed_bf16:
                            row = index[t.name]
                            offset, length = int(row[3]), int(row[4])
                            if length != raw.nbytes or offset < 0 or offset + length > (dest / 'dense.bin').stat().st_size:
                                raise LoraError(f'{t.name}: pack data range does not match')
                            with (dest / 'dense.bin').open('r+b') as f:
                                f.seek(offset)
                                f.write(raw.tobytes())
                    writer.add_tensor(t.name, raw, raw_dtype=dtype)
                writer.write_header_to_file()
                writer.write_kv_data_to_file()
                writer.write_tensors_to_file()
            finally:
                writer.close()
            # A manifest appears only after every weight is closed and hashed. Interrupted builds stay .partial.
            names = ('dense.gguf', 'pack/index.txt', 'pack/dense.bin', 'pack/native_experts.txt')
            record = {**report, 'schema': SCHEMA, 'key': key, 'inputs': fingerprint,
                      'sha256': {name: digest(work / name) for name in names}}
            # Catch concurrent modification of the input checkpoints/configuration during a long build.
            if (source_stamp(native) != fingerprint['base'] or source_stamp(pack / 'dense.bin') != fingerprint['pack_dense'] or
                    any(digest(p) != sha for p, sha in fingerprint['adapter'].items()) or
                    digest(pack / 'index.txt') != fingerprint['pack_index'] or digest(pack / 'native_experts.txt') != fingerprint['experts_index']):
                raise LoraError('Input files changed during LoRA preparation; retry without editing the files')
            (work / 'manifest.json').write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding='utf-8')
            os.rename(work, out)
            print(f'LoRA: prepared {len(matrices)} projections: {out}', flush=True)
        except BaseException:
            # Delete only the new, uniquely named generated directory, never an input or previous cache.
            shutil.rmtree(work, ignore_errors=True)
            raise
    return out / 'pack', out / 'dense.gguf', report
