"""Independent Muse-Glimmer engine and matched upstream API server, never Qwen flags."""
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import socket
import sys

from llama_support import choice, gguf_file, integer, model_identity

COMMIT = '233fe3b3d56092434d36943ce7128b102cda3534'
DOT2_PROFILES = ('dot2-512', 'dot2-1536')


def architecture(path):
    return model_identity(path)[0]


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
    slot_mib = integer(settings, 'GlimmerSlotCache', 0, 0, 16384)
    args = ['--model', str(model), '--ctx', str(context), '--gpus', '1', '--parallel', '1', '--kv', kv,
            '--kv-swa', choice(settings, 'GlimmerSwaKV', 'auto', ('auto', 'fp16', 'q8_0')),
            '--draft-k', choice(settings, 'GlimmerDraftK', '7', ('4', '7', '8', '15')),
            '--host-selector', choice(settings, 'GlimmerHostSelector', 'auto', ('auto', '0', '1')),
            '--suffix', choice(settings, 'GlimmerSuffix', 'auto', ('auto', '0', '1')),
            '--slot-cache-mib', str(slot_mib)]
    cpu_ffn = settings.get('GlimmerCpuFfn', 'auto')
    if cpu_ffn != 'auto':cpu_ffn = str(integer(settings, 'GlimmerCpuFfn', 'auto', 0, 78))
    args += ['--cpu-ffn', cpu_ffn]
    prefill = choice(settings, 'GlimmerPrefill', 'standard', ('standard', 'fp32-512', 'int8-512', *DOT2_PROFILES))
    drafting = choice(settings, 'GlimmerDrafting', 'off', ('off', 'dflash2'))
    if drafting == 'dflash2':
        if prefill in DOT2_PROFILES:
            raise ValueError(f'{prefill} uses native suffix prediction. Set GlimmerDrafting to off. '
                             'DFlash2 cannot be used with dot2 or GlimmerSlotCache.')
        args += ['--draft', str(gguf_file(settings.get('GlimmerDraftModel', ''), 'matching DFlash2 draft'))]
    vision = choice(settings, 'GlimmerVision', 'off', ('off', 'auto', 'cpu', 'gpu'))
    if vision != 'off':
        args += ['--mmproj', str(gguf_file(settings.get('GlimmerProjector', ''), 'Muse-Glimmer projector')), '--vision-mode', vision]
    info = model.stat()
    identity = hashlib.sha256(f'{model}|{info.st_size}|{info.st_mtime_ns}'.encode()).hexdigest()[:20]
    # Legacy portable profiles may opt into an attention path which corrupts
    # q8 prompts on gfx1030. Keep the validated standard attention path.
    attention = choice(settings, 'GlimmerRdna2Attention', '0', ('0', '1'))
    if attention == '1':
        print('[glimmer] Ignoring legacy RDNA2 attention after incorrect output on RX 6800.', file=sys.stderr, flush=True)
    env = {'STRATA_GLIMMER_PA_RDNA2': '0'}
    # The FP32 tiled prefill kernel is independent of the broken dot2 PA path.
    # Keep a bounded scratch allocation and the smaller DFlash2 history ring.
    if prefill == 'dot2-512' and (context > 131072 or kv != 'q8_0' or settings.get('GlimmerSwaKV') != 'q8_0'
                                  or cpu_ffn not in ('0','auto') or slot_mib):
        raise ValueError('dot2-512 requires dual q8_0 KV, context <= 131072, CPU FFN auto or 0 and GlimmerSlotCache 0.')
    if prefill == 'dot2-1536' and cpu_ffn not in ('0','auto'):
        print('[glimmer] dot2-1536 requires GPU FFN; falling back to int8-512.', file=sys.stderr, flush=True)
        prefill = 'int8-512'
    if prefill != 'standard':
        if context <= 131072 and kv == 'q8_0' and settings.get('GlimmerSwaKV') == 'q8_0':
            # The explicit flag, unlike the environment variable, keeps the compact ring.
            args += ['--prefill-chunk', '1536' if prefill == 'dot2-1536' else '512']
            env.update(GLIMMER_KV_FLASH_FP32='1', GLIMMER_IQ_REPACK='0')
            if prefill == 'int8-512' or prefill in DOT2_PROFILES:env['GLIMMER_RDNA2_PREFILL'] = '1'
            if prefill in DOT2_PROFILES:
                env['GLIMMER_PROMPT_DOT2'] = '1'
                duty = choice(settings, 'GlimmerLongPrefillDuty', '30', ('100', '75', '60', '50', '40', '30', 'auto'))
                if duty != '100':env['GLIMMER_LONG_PREFILL_DUTY'] = duty
        else:
            print(f'[glimmer] {prefill} requires q8_0 global + SWA KV and context <= 131072; using standard prefill.', file=sys.stderr, flush=True)
    if slot_mib and 'GLIMMER_PROMPT_DOT2' not in env:
        raise ValueError('GlimmerSlotCache requires dot2-1536, both KV types q8_0, context <= 131072, '
                         'drafting off and CPU FFN auto or 0. Set GlimmerSlotCache to 0 to disable it.')
    sampling = {}
    for key, default, low, high in [('temperature', 1, 0, 2), ('top_p', .95, .001, 1), ('top_k', 20, 1, 64)]:
        value = float(settings.get(key, default))
        if not math.isfinite(value) or not low <= value <= high or (key == 'top_k' and value != int(value)):
            raise ValueError('Invalid sampling setting: ' + key)
        sampling[key] = int(value) if key == 'top_k' else value
    if settings.get('seed'):sampling['seed'] = integer(settings, 'seed', 1, 0, 2147483647)
    effort = choice(settings, 'Effort', 'high', ('none', 'low', 'medium', 'high', 'xhigh'))
    if effort == 'none':effort = 'low'  # Muse has no no-thinking template.
    return dict(backend_kind='strata-glimmer', exe=str(local/'strata-glimmer.exe'), cwd=str(root),
                args=args, env=env, lib_dirs=[str(local)], log=str(root/'Glimmer.log'),
                tokenizer=str(root/'glimmer-cache'/identity/'tokenizer'), arch='muse-glimmer', backend='hip',
                model_name='muse-glimmer', model=str(model), context=context, kv=kv,
                host='127.0.0.1', port=integer(settings, 'Port', 8179, 1, 65535),
                sampling=sampling, effort=effort, thinking='on', reasoning_effort=effort,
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
