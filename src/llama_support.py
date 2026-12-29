"""Direct llama-server launcher. No GGUF conversion, Strata flags or API proxy."""
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import time
import urllib.request


def integer(settings, key, default, low, high):
    value = str(settings.get(key, default))
    if not value.isascii() or not value.isdecimal() or not low <= int(value) <= high:
        raise ValueError('Invalid llama.cpp setting: ' + key)
    return int(value)


def model_file(settings):
    raw = settings.get('LlamaModel', '').strip()
    if raw:
        path = Path(raw).resolve()
    else:
        folder = Path(settings.get('Model', '')).resolve()
        files = [p for p in folder.glob('*.gguf') if not p.name.lower().startswith(('mmproj', 'trunk40', 'dense40', 'dflash', 'draft', 'eagle', 'mtp'))
                 and not re.search(r'-\d{5}-of-\d{5}\.gguf$', p.name, re.I)]
        files += [p for p in folder.glob('*-00001-of-*.gguf') if not p.name.lower().startswith(('mmproj', 'dflash', 'draft', 'eagle', 'mtp'))]
        files = sorted(set(files))
        if len(files) != 1:
            raise ValueError('Select one original GGUF file (first shard) in llama.cpp settings')
        path = files[0]
    if path.suffix.lower() != '.gguf':
        raise ValueError('llama.cpp requires a GGUF model')
    match = re.fullmatch(r'(.*)-(\d{5})-of-(\d{5})\.gguf', path.name, re.I)
    shards = [path]
    if match:
        stem, first, count = match.groups()
        if first != '00001' or not 1 <= int(count) <= 1024:
            raise ValueError('Select the first GGUF shard')
        shards = [path.with_name(f'{stem}-{i:05}-of-{count}.gguf') for i in range(1, int(count) + 1)]
    for shard in shards:
        with shard.open('rb') as stream:
            if stream.read(4) != b'GGUF':
                raise ValueError('Invalid GGUF: ' + str(shard))
    return path


def config(root, settings):
    root = Path(root).resolve()
    if settings.get('LoraOn') == '开启':
        raise ValueError('Hybrid LoRA is Strata-only; disable it before using llama.cpp')
    host = settings.get('Host', '127.0.0.1')
    if host not in ('localhost', '127.0.0.1'):
        raise ValueError('llama.cpp currently supports localhost only (no public unauthenticated API)')
    exe = root / 'llama/llama-server.exe'
    if not exe.is_file():
        raise FileNotFoundError(exe)
    model = model_file(settings)
    context = integer(settings, 'LlamaContext', 8192, 512, 524288)
    port = integer(settings, 'Port', 8179, 1, 65535)
    threads = integer(settings, 'LlamaThreads', 6, 1, 256)
    layers = settings.get('LlamaGpuLayers', 'auto')
    if layers not in ('auto', 'all'):
        layers = str(integer(settings, 'LlamaGpuLayers', 'auto', 0, 1000))
    if layers != '0' and not (exe.parent / 'ggml-hip.dll').is_file():
        raise FileNotFoundError('llama.cpp HIP plugin is missing; select GPU layers 0 for CPU-only mode')
    kv = settings.get('LlamaKV', 'f16')
    if kv not in ('f32', 'f16', 'bf16', 'f8_e4m3', 'q8_0', 'q4_0', 'q4_1', 'iq4_nl', 'q5_0', 'q5_1'):
        raise ValueError('Invalid llama.cpp KV type')
    flash = choice(settings, 'LlamaFlash', 'auto', ('auto', 'on', 'off'))
    parallel = integer(settings, 'LlamaParallel', 1, 1, 64)
    batch = integer(settings, 'LlamaBatch', 2048, 1, 32768)
    ubatch = integer(settings, 'LlamaUbatch', 512, 1, batch)
    args = ['--model', str(model), '--alias', 'strata-hybrid', '--host', '127.0.0.1', '--port', str(port),
            '--ctx-size', str(context), '--threads', str(threads), '--gpu-layers', layers,
            '--fit-target', str(integer(settings, 'Reserve', 1536, 0, 32768)),
            '--cache-type-k', kv, '--cache-type-v', kv, '--parallel', str(parallel), '--metrics', '--slots',
            '--batch-size', str(batch), '--ubatch-size', str(ubatch), '--flash-attn', flash, '--offline',
            '--jinja', '--reasoning-format', 'deepseek']
    if layers=='0':args += ['--device','none']
    if settings.get('LlamaMoeCache') == '开启':
        if layers=='0':raise ValueError('Disable automatic MoE cache for CPU-only mode')
        args += ['--moe-cache-fit']
    args += speculative_arguments(settings)
    vision = choice(settings, 'LlamaVision', 'off', ('off', 'cpu', 'gpu'))
    if vision == 'off':
        args += ['--no-mmproj']
    else:
        projector = gguf_file(settings.get('LlamaProjector', ''), 'multimodal projector')
        args += ['--mmproj', str(projector), '--mmproj-offload' if vision == 'gpu' else '--no-mmproj-offload',
                 '--image-max-tokens', str(integer(settings, 'LlamaImageTokens', 1024, 1, 65536)),
                 '--verbosity', '4']  # Native projector device assignment is hidden at the default log level.
        if vision == 'cpu':args += ['--mmproj-device', 'none']
        elif layers == '0':raise ValueError('GPU vision requires a GPU-enabled main backend')
    for key, flag, default, low, high in [('temperature', '--temp', 1, 0, 2), ('top_p', '--top-p', .95, .001, 1),
                                          ('top_k', '--top-k', 20, 0, 1000)]:
        n = float(settings.get(key, default))
        if not math.isfinite(n) or not low <= n <= high or (key == 'top_k' and n != int(n)):
            raise ValueError('Invalid sampling setting: ' + key)
        args += [flag, str(int(n)) if key == 'top_k' else str(n)]
    if settings.get('seed'):
        args += ['--seed', str(integer(settings, 'seed', 1, 0, 4294967294))]
    if settings.get('Effort') == 'none':
        args += ['--reasoning-budget', '0', '--chat-template-kwargs', '{"enable_thinking":false}']
    elif int(settings.get('Budget', 0)) > 0:
        args += ['--reasoning-budget', str(integer(settings, 'Budget', 0, 0, context))]
    return dict(backend_kind='llama.cpp', exe=str(exe), cwd=str(root), args=args, host='127.0.0.1', port=port,
                model_name='strata-hybrid', model=str(model), context=context, kv=kv,strata_hybrid_settings=dict(settings))


def choice(settings, key, default, allowed):
    value = settings.get(key, default)
    if value not in allowed:raise ValueError('Invalid setting: ' + key)
    return value


def gguf_file(raw, label):
    if not str(raw).strip():raise ValueError('Select a ' + label + ' GGUF file')
    path = Path(raw).resolve()
    if path.suffix.lower() != '.gguf':raise ValueError('Expected GGUF: ' + label)
    with path.open('rb') as stream:
        if stream.read(4) != b'GGUF':raise ValueError('Invalid GGUF: ' + str(path))
    return path


SPEC_TYPES = ('none', 'draft-simple', 'draft-mtp', 'draft-eagle3', 'draft-dflash', 'draft-dflash2',
              'draft-dspark', 'draft-lilicorr', 'ngram-simple', 'ngram-map-k', 'ngram-map-k4v', 'ngram-mod', 'ngram-cache')


def speculative_arguments(settings):
    kind = choice(settings, 'LlamaSpecType', 'none', SPEC_TYPES)
    args = ['--spec-type', kind]
    if kind == 'none':return args  # Disabled paths must not inspect stale draft files.
    maximum = integer(settings, 'LlamaDraftMax', 3, 1, 64)
    minimum = integer(settings, 'LlamaDraftMin', 0, 0, maximum)
    if kind.startswith('draft-'):
        raw = settings.get('LlamaDraftModel', '').strip()
        if raw:
            draft = model_file({'LlamaModel': raw})
            args += ['--spec-draft-model', str(draft)]
        elif kind != 'draft-mtp':
            raise ValueError('This speculative mode requires a matching draft GGUF')
        layers = settings.get('LlamaDraftGpuLayers', 'auto')
        if layers not in ('auto', 'all'):layers = str(integer(settings, 'LlamaDraftGpuLayers', 'auto', 0, 1000))
        args += ['--spec-draft-ngl', layers, '--spec-draft-threads', str(integer(settings, 'LlamaDraftThreads', 6, 1, 256))]
        if layers == '0':args += ['--spec-draft-device', 'none']
        sampling = choice(settings, 'LlamaDraftSampling', 'greedy', ('greedy', 'probabilistic'))
        args += ['--spec-draft-sampling', sampling]
        probability = float(settings.get('LlamaDraftPMin', '0'))
        if not math.isfinite(probability) or not 0 <= probability <= 1:raise ValueError('Invalid draft probability')
        args += ['--spec-draft-p-min', str(probability)]
    args += ['--spec-draft-n-max', str(maximum), '--spec-draft-n-min', str(minimum)]
    return args


def run(cfg):
    # Child stdout/stderr goes straight to the manager log. The manager's Windows
    # Job Object owns this wrapper and the native server, including all children.
    # Let llama-server own bind semantics: an exclusive pre-bind rejects healthy
    # Windows restarts while old HTTP connections are still in TIME_WAIT.
    with socket.socket() as sock:
        if sock.connect_ex((cfg['host'],cfg['port'])) == 0:
            raise OSError('Port already has an active listener')
    env = {k: v for k, v in os.environ.items() if not k.startswith(('LLAMA_ARG_', 'STRATA_', 'GLIMMER_'))
           and k not in ('LLAMA_API_KEY', 'MTMD_BACKEND_DEVICE')}
    local=Path(cfg['exe']).parent
    env['PATH'] = str(local) + os.pathsep + env.get('PATH', '')
    env.update(HIP_PATH=str(local),ROCM_PATH=str(local),ROCM_HOME=str(local),ROCBLAS_TENSILE_LIBPATH=str(local/'rocblas/library'))
    env['GGML_CUDA_DISABLE_GRAPHS']='1'  # Conservative Windows WDDM / HIP 7.2 default.
    proc = subprocess.Popen([cfg['exe'], *cfg['args']], cwd=cfg['cwd'], env=env)
    try:
        url = f"http://127.0.0.1:{cfg['port']}"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        deadline = time.monotonic() + 900
        while proc.poll() is None:
            try:
                with opener.open(url + '/health', timeout=1) as response:
                    if response.status == 200:
                        print('ready: ' + url, flush=True)
                        break
            except (OSError, TimeoutError):
                pass
            if time.monotonic() > deadline:
                raise TimeoutError('llama.cpp model load timed out')
            time.sleep(.5)
        code = proc.wait()
        if code:
            raise RuntimeError(f'llama-server exited with code {code}')
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
