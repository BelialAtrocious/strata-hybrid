"""Independent Muse-Glimmer engine and matched upstream API server, never Qwen flags."""
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import socket
import struct
import sys

from llama_support import choice, gguf_file, integer

COMMIT = '233fe3b3d56092434d36943ce7128b102cda3534'


def architecture(path):
    """Read only GGUF metadata, with bounds checks; never map tensor weights."""
    widths = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    with Path(path).open('rb') as stream:
        size = os.fstat(stream.fileno()).st_size
        def read(n):
            data = stream.read(n)
            if len(data) != n:raise ValueError('Truncated GGUF metadata')
            return data
        def number(fmt):return struct.unpack(fmt, read(struct.calcsize(fmt)))[0]
        def skip(n):
            if n > size - stream.tell():raise ValueError('Invalid GGUF metadata length')
            stream.seek(n, 1)
        def text(keep=False):
            n = number('<Q')
            if keep:
                if n > 4096:raise ValueError('GGUF metadata string too long')
                return read(n).decode('utf8')
            skip(n)
        def value(kind):
            if kind in widths:skip(widths[kind])
            elif kind == 8:text()
            elif kind == 9:
                element = number('<I');count = number('<Q')
                if element in widths:skip(widths[element] * count)
                elif element == 8:
                    if count > size // 8:raise ValueError('Invalid GGUF array length')
                    for _ in range(count):text()
                else:raise ValueError('Unsupported GGUF array type')
            else:raise ValueError('Invalid GGUF metadata type')
        if read(4) != b'GGUF' or number('<I') not in (2, 3):raise ValueError('Unsupported GGUF version')
        number('<Q')  # tensor count
        count = number('<Q')
        if count > size // 12:raise ValueError('Invalid GGUF metadata count')
        for _ in range(count):
            key = text(True);kind = number('<I')
            if key == 'general.architecture':
                if kind != 8:raise ValueError('Invalid GGUF architecture field')
                return text(True)
            value(kind)
    raise ValueError('GGUF is missing general.architecture')


def config(root, settings):
    root = Path(root).resolve();local = root/'glimmer'
    if settings.get('LoraOn') == '开启':raise ValueError('Hybrid LoRA is Qwen Strata-only; disable it for Glimmer')
    if settings.get('Host', '127.0.0.1') not in ('localhost', '127.0.0.1'):
        raise ValueError('Glimmer currently supports localhost only')
    for path in (local/'strata-glimmer.exe', local/'amdhip64_7.dll', local/'terminal/serve/server.py'):
        if not path.is_file():raise FileNotFoundError(path)
    model = gguf_file(settings.get('GlimmerModel', ''), 'Muse-Glimmer model')
    if architecture(model) != 'muse-glimmer':raise ValueError('strata-glimmer requires a Muse-Glimmer GGUF, not a Qwen/other model')
    context = integer(settings, 'GlimmerContext', 8192, 4096, 524288)
    kv = choice(settings, 'GlimmerKV', 'auto', ('auto', 'fp16', 'q8_0', 'q5_0', 'q4_0', 'q4_1', 'nvfp4'))
    args = ['--model', str(model), '--ctx', str(context), '--gpus', '1', '--parallel', '1', '--kv', kv,
            '--kv-swa', choice(settings, 'GlimmerSwaKV', 'auto', ('auto', 'fp16', 'q8_0')),
            '--draft-k', choice(settings, 'GlimmerDraftK', '7', ('4', '7', '8', '15')),
            '--host-selector', choice(settings, 'GlimmerHostSelector', 'auto', ('auto', '0', '1')),
            '--suffix', choice(settings, 'GlimmerSuffix', 'auto', ('auto', '0', '1')),
            '--slot-cache-mib', str(integer(settings, 'GlimmerSlotCache', 0, 0, 16384))]
    cpu_ffn = settings.get('GlimmerCpuFfn', 'auto')
    if cpu_ffn != 'auto':cpu_ffn = str(integer(settings, 'GlimmerCpuFfn', 'auto', 0, 78))
    args += ['--cpu-ffn', cpu_ffn]
    drafting = choice(settings, 'GlimmerDrafting', 'off', ('off', 'dflash2'))
    if drafting == 'dflash2':args += ['--draft', str(gguf_file(settings.get('GlimmerDraftModel', ''), 'matching DFlash2 draft'))]
    vision = choice(settings, 'GlimmerVision', 'off', ('off', 'auto', 'cpu', 'gpu'))
    if vision != 'off':
        args += ['--mmproj', str(gguf_file(settings.get('GlimmerProjector', ''), 'Muse-Glimmer projector')), '--vision-mode', vision]
    info = model.stat()
    identity = hashlib.sha256(f'{model}|{info.st_size}|{info.st_mtime_ns}'.encode()).hexdigest()[:20]
    env = {'STRATA_GLIMMER_PA_RDNA2': choice(settings, 'GlimmerRdna2Attention', '0', ('0', '1'))}
    sampling = {}
    for key, default, low, high in [('temperature', 1, 0, 2), ('top_p', .95, .001, 1), ('top_k', 20, 1, 64)]:
        value = float(settings.get(key, default))
        if not math.isfinite(value) or not low <= value <= high or (key == 'top_k' and value != int(value)):
            raise ValueError('Invalid sampling setting: ' + key)
        sampling[key] = int(value) if key == 'top_k' else value
    if settings.get('seed'):sampling['seed'] = integer(settings, 'seed', 1, 0, 2147483647)
    effort = choice(settings, 'Effort', 'high', ('none', 'low', 'medium', 'high', 'xhigh'))
    return dict(backend_kind='strata-glimmer', exe=str(local/'strata-glimmer.exe'), cwd=str(root),
                args=args, env=env, lib_dirs=[str(local)], log=str(root/'Glimmer.log'),
                tokenizer=str(root/'glimmer-cache'/identity/'tokenizer'), arch='muse-glimmer', backend='hip',
                model_name='muse-glimmer', model=str(model), context=context, kv=kv,
                host='127.0.0.1', port=integer(settings, 'Port', 8179, 1, 65535),
                sampling=sampling, effort='off' if effort == 'none' else effort,
                thinking='off' if effort == 'none' else 'on', reasoning_effort=effort,
                reasoning_budget_tokens=integer(settings, 'Budget', 0, 0, context),
                strata_hybrid_settings=dict(settings))


def run(cfg):
    root = Path(cfg['cwd']);local = Path(cfg['exe']).parent
    with socket.socket() as sock:
        if sock.connect_ex(('127.0.0.1', cfg['port'])) == 0:raise OSError('Port already has an active listener')
    # No Kickskii presets, rocBLAS tables or inherited model flags may reach this engine.
    for key in list(os.environ):
        if key.startswith(('STRATA_', 'GLIMMER_', 'LLAMA_ARG_')) or key in ('LLAMA_API_KEY', 'MTMD_BACKEND_DEVICE', 'ROCBLAS_TENSILE_LIBPATH'):
            del os.environ[key]
    os.environ.update(cfg['env'], HIP_PATH=str(local), ROCM_PATH=str(local), ROCM_HOME=str(local),
                      PATH=str(local)+os.pathsep+os.environ.get('PATH', ''))
    config_path = root/'run.glimmer.json'
    config_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), 'utf8')
    terminal = local/'terminal'
    sys.path.insert(0, str(terminal))
    sys.path.insert(0, str(terminal/'serve'))
    server = terminal/'serve/server.py'
    sys.argv = [str(server), '--engine', 'strata', '--config', str(config_path), '--host', '127.0.0.1',
                '--port', str(cfg['port']), '--offline', '--no-api-key']
    runpy.run_path(str(server), run_name='__main__')
