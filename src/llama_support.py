"""Direct llama-server launcher. No GGUF conversion, Strata flags or API proxy."""
import json
import math
import os
from pathlib import Path
import re
import socket
import struct
import subprocess
import time
import urllib.request


# Process-local HIP 7.2 precautions for the Muse Q8 server on Windows.
# PAL_DISABLE_SDMA on its own still allowed a stall after prompt reuse on
# RX 6800. Limit hardware queues and wait on both sides of HIP copies too.
MUSE_HIP_Q8_ENV = {'PAL_DISABLE_SDMA': '1', 'GPU_MAX_HW_QUEUES': '2', 'AMD_SERIALIZE_COPY': '3'}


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


def model_identity(path):
    """Read GGUF architecture and, for Qwen4, the non-MTP layer count."""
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
        arch = blocks = None
        nextn = 0
        for _ in range(count):
            key = text(True);kind = number('<I')
            if key == 'general.architecture':
                if kind != 8:raise ValueError('Invalid GGUF architecture field')
                arch = text(True)
                if arch != 'qwen4exp':return arch, None
            elif kind == 4 and key == 'qwen4exp.block_count':blocks = number('<I')
            elif kind == 4 and key == 'qwen4exp.nextn_predict_layers':nextn = number('<I')
            else:value(kind)
        if arch:return arch, blocks - nextn if blocks is not None else None
    raise ValueError('GGUF is missing general.architecture')


def api_model(model):
    try:
        arch, layers = model_identity(model)
    except ValueError:
        return 'strata-hybrid'  # Older/unknown GGUF metadata: defer validation to llama.cpp.
    if arch == 'muse-glimmer':return 'muse-glimmer'
    if arch == 'qwen4exp' and layers == 40:return 'Qwen4-35B-A3B'
    return 'strata-hybrid'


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
    alias = api_model(model)
    muse_hip_q8 = alias == 'muse-glimmer' and layers != '0' and kv == 'q8_0'
    if muse_hip_q8 and settings.get('LlamaSpecType') == 'draft-dflash2':
        raise ValueError('Muse-Glimmer HIP: q8_0 KV + DFlash2 blocked after driver timeouts. Set LlamaSpecType=none to retain q8_0.')
    args = ['--model', str(model), '--alias', alias, '--host', '127.0.0.1', '--port', str(port),
            '--ctx-size', str(context), '--threads', str(threads), '--gpu-layers', layers,
            '--fit-target', str(integer(settings, 'Reserve', 1536, 0, 32768)),
            '--cache-type-k', kv, '--cache-type-v', kv, '--parallel', str(parallel), '--metrics', '--slots',
            '--batch-size', str(batch), '--ubatch-size', str(ubatch), '--flash-attn', flash, '--offline',
            '--jinja', '--reasoning-format', 'deepseek']
    if layers=='0':args += ['--device','none']
    # llama.cpp normally maps token_embd.weight on the host even with all
    # layers offloaded. A tensor override can prevent auto-fit from reducing
    # the layer count, so leave it opt-in and specific to Muse on HIP.
    if alias == 'muse-glimmer' and layers != '0' and choice(
            settings, 'LlamaGlimmerEmbedding', 'auto', ('auto', 'ROCm0')) == 'ROCm0':
        args += ['--override-tensor', r'^token_embd\.weight$=ROCm0']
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
    if alias == 'muse-glimmer':
        effort = choice(settings, 'Effort', 'high', ('none', 'low', 'medium', 'high', 'xhigh'))
        args += ['--chat-template-kwargs', json.dumps({'reasoning_effort': 'low' if effort == 'none' else effort})]
        if int(settings.get('Budget', 0)) > 0:
            args += ['--reasoning-budget', str(integer(settings, 'Budget', 0, 0, context))]
    elif settings.get('Effort') == 'none':
        args += ['--reasoning-budget', '0', '--chat-template-kwargs', '{"enable_thinking":false}']
    elif int(settings.get('Budget', 0)) > 0:
        args += ['--reasoning-budget', str(integer(settings, 'Budget', 0, 0, context))]
    return dict(backend_kind='llama.cpp', exe=str(exe), cwd=str(root), args=args, host='127.0.0.1', port=port,
                 model_name=alias, model=str(model), context=context, kv=kv,
                 muse_hip_q8=muse_hip_q8, strata_hybrid_settings=dict(settings))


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
    if cfg.get('muse_hip_q8'):
        env.update(MUSE_HIP_Q8_ENV)
        flags = ' '.join(f'{key}={value}' for key,value in MUSE_HIP_Q8_ENV.items())
        print(f'[llama.cpp] Muse-Glimmer HIP Q8: {flags} (RX 6800 precautions).',flush=True)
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
