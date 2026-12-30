"""Opt-in, bounded Muse-Glimmer performance/multiturn diagnostic; no manager settings writes."""
import argparse
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
from release import DEFAULT_SETTINGS


def marker_prompts(lines, chunks=1):
    """Default preserves the original reproduction; growth uses bounded new prefixes."""
    if not 1 <= lines <= 10000:
        raise ValueError('Marker line count must be between 1 and 10000')
    if not 1 <= chunks <= 8 or (chunks > 1 and lines > 160):
        raise ValueError('Context growth requires 1..8 chunks and at most 160 lines per chunk')
    return [('swa-prompt' if chunk == 0 else 'context-grow-'+str(chunk+1),
             '\n'.join(f'Record {n:04d}: The validation marker is emerald.'
                       for n in range(chunk*lines, (chunk+1)*lines))
             +'\nWhat is the marker? Reply with one word.') for chunk in range(chunks)]


def capture_modules(exe, target):
    """One read-only Windows loader snapshot after ready, without any HIP calls."""
    script = r'''
$ErrorActionPreference='Stop'
[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false)
$matches=@(Get-Process -Name ([IO.Path]::GetFileNameWithoutExtension($env:MUSE_MODULE_EXE)) | Where-Object {$_.Path -eq $env:MUSE_MODULE_EXE})
if($matches.Count -ne 1){throw 'Expected exactly one matching native engine process'}
$engine=$matches[0]
$modules=@(foreach($module in $engine.Modules){
    [ordered]@{name=$module.ModuleName;path=$module.FileName;base_address=('0x{0:x}' -f $module.BaseAddress.ToInt64());size=$module.ModuleMemorySize}
})
[ordered]@{pid=$engine.Id;exe=$engine.Path;observed_utc=[DateTime]::UtcNow.ToString('o');modules=$modules} | ConvertTo-Json -Depth 5 -Compress
'''
    result = subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-Command',script],
                            env=dict(os.environ,MUSE_MODULE_EXE=str(exe)),capture_output=True,
                            text=True,encoding='utf8',check=True,timeout=30)
    snapshot=json.loads(result.stdout)
    if not snapshot.get('modules'):raise RuntimeError('Empty native module snapshot')
    target.write_text(json.dumps(snapshot,ensure_ascii=False,indent=2),'utf8')
    return snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['llama.cpp', 'strata-glimmer'], required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--runtime', type=Path, default=PROJECT / 'backend')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--port', type=int, default=19380)
    parser.add_argument('--context', type=int, default=8192)
    parser.add_argument('--kv', default='f16')
    parser.add_argument('--draft', type=Path)
    parser.add_argument('--set', action='append', default=[], metavar='KEY=VALUE')
    parser.add_argument('--long-lines', type=int, default=160)
    parser.add_argument('--context-chunks', type=int, default=1,
                        help='Accumulate 1..8 marker turns; growth allows at most160 lines per turn')
    parser.add_argument('--capture-modules', action='store_true',
                        help='Windows-only read-only native DLL path/base snapshot after ready')
    parser.add_argument('--max-tokens', type=int, default=96)
    parser.add_argument('--timeout', type=int, default=45)
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--short-only', action='store_true')
    parser.add_argument('--stress', action='store_true', help='Long decode followed by a reasoning/prefix rewrite')
    parser.add_argument('--env', action='append', default=[], metavar='GLIMMER_KEY=VALUE')
    args = parser.parse_args()
    runtime=args.runtime.resolve();output=args.output.resolve()
    if output.exists() and any(output.iterdir()):parser.error('Use a new, empty diagnostic output directory')
    if not 1 <= args.max_tokens <= 512 or not 1 <= args.timeout <= 120:parser.error('Bounded tokens/timeout required')
    try:prompts=marker_prompts(args.long_lines, args.context_chunks)
    except ValueError as error:parser.error(str(error))
    if args.short_only and args.context_chunks != 1:parser.error('Context growth is incompatible with --short-only')
    output.mkdir(parents=True,exist_ok=True)
    settings=dict(DEFAULT_SETTINGS, BackendKind=args.backend, LlamaModel=str(args.model.resolve()),
                  GlimmerModel=str(args.model.resolve()), Port=str(args.port), Effort='none',
                  LlamaContext=str(args.context),GlimmerContext=str(args.context),
                  LlamaKV=args.kv,GlimmerKV='fp16' if args.kv=='f16' else args.kv,
                  GlimmerSwaKV='fp16' if args.kv=='f16' else 'q8_0',
                  LlamaGpuLayers='all',LlamaMoeCache='关闭',LlamaThreads='6',
                  GlimmerSuffix='0',GlimmerRdna2Attention='0',LlamaVision='off',GlimmerVision='off')
    if args.draft:
        settings.update(LlamaSpecType='draft-dflash2',LlamaDraftModel=str(args.draft.resolve()),
                        GlimmerDrafting='dflash2',GlimmerDraftModel=str(args.draft.resolve()))
    for entry in args.set:
        key,sep,value=entry.partition('=')
        if not sep or key not in settings:parser.error('Unknown/malformed setting: '+entry)
        settings[key]=value
    (output/'settings.json').write_text(json.dumps(settings,ensure_ascii=False,indent=2),'utf8')
    adapter='llama_support' if args.backend=='llama.cpp' else 'glimmer_support'
    module=__import__(adapter);cfg=module.config(runtime,settings)
    cfg['cwd']=str(output)
    if args.backend=='strata-glimmer':
        cfg['log']=str(output/'Glimmer.log')
        cfg['tokenizer']=str(output/'tokenizer')
        if args.profile:cfg['args']+=['--profile','--profile-ops']
        for entry in args.env:
            key,sep,value=entry.partition('=')
            if not sep or not key.startswith('GLIMMER_'):parser.error('Only explicit native GLIMMER_ diagnostic variables allowed')
            cfg['env'][key]=value
    elif args.env:parser.error('--env is native Glimmer-only')
    else:cfg['args']+=['--verbosity','4']
    diagnostic_environment={key:os.environ[key] for key in (
        'LLAMA_HIP_DIAG_SYNC','LLAMA_HIP_DIAG_NO_FUSE_EXEC','LLAMA_HIP_DIAG_NO_MMVQ_REORDER',
        'GGML_CUDA_DISABLE_FUSION','GGML_CUDA_CONVERT_SCRATCH') if key in os.environ}
    cfg['diagnostic_environment']=diagnostic_environment
    (output/'launch-config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),'utf8')
    with socket.socket() as sock:
        if sock.connect_ex(('127.0.0.1',args.port))==0:raise OSError('Diagnostic port already occupied')
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    url=f'http://127.0.0.1:{args.port}'
    def get(path,timeout=2):
        with opener.open(url+path,timeout=timeout) as response:return json.load(response)
    results=[];report=dict(backend=args.backend,context=args.context,kv=args.kv,passed=False,cases=results,
                          long_lines=args.long_lines,context_chunks=args.context_chunks,max_prompt_tokens=0,
                          capture_modules=args.capture_modules,
                          max_tokens=args.max_tokens,stress=args.stress,
                           short_only=args.short_only,draft=str(args.draft) if args.draft else None,
                           diagnostic_environment=diagnostic_environment)
    bootstrap="import sys,json;from pathlib import Path;sys.path.insert(0,sys.argv[1]);m=__import__(sys.argv[2]);m.run(json.loads(Path(sys.argv[3]).read_text('utf8')))"
    proc=None
    try:
        with (output/'server.log').open('w',encoding='utf8') as log:
            proc=subprocess.Popen([str(runtime/'runtime/python.exe'),'-I','-X','utf8','-u','-c',bootstrap,
                                   str(PROJECT/'src'),adapter,str(output/'launch-config.json')],
                                  cwd=output,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,STRATA_HYBRID_LANGUAGE='en'))
            deadline=time.monotonic()+300
            while True:
                if proc.poll() is not None:raise RuntimeError('Engine exited during load')
                try:model=get('/v1/models')['data'][0]['id'];break
                except (OSError,TimeoutError):
                    if time.monotonic()>deadline:raise TimeoutError('Load timeout')
                    time.sleep(.5)
            if args.capture_modules:capture_modules(cfg['exe'],output/'loaded-modules.json')
            messages=[]
            def ask(label,prompt,reset=False):
                nonlocal messages
                if reset:messages=[]
                messages.append(dict(role='user',content=prompt))
                body=dict(model=model,messages=messages,max_tokens=args.max_tokens,temperature=0,seed=42,
                          reasoning_effort='none',chat_template_kwargs={'enable_thinking':False},
                          stream=True,stream_options={'include_usage':True})
                req=urllib.request.Request(url+'/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
                start=time.monotonic();first=None;content=[];reasoning=[];usage={};timings={};done=False;finish=None
                with opener.open(req,timeout=args.timeout) as response:
                    for line in response:
                        if time.monotonic()-start>args.timeout:raise TimeoutError('Request wall-time bound exceeded')
                        if not line.startswith(b'data:'):continue
                        data=line[5:].strip()
                        if data==b'[DONE]':done=True;break
                        if not data:continue
                        item=json.loads(data)
                        if 'error' in item:raise RuntimeError(str(item['error']))
                        usage=item.get('usage') or usage;timings=item.get('timings') or timings
                        for choice in item.get('choices',[]):
                            delta=choice.get('delta') or {}
                            if delta.get('content') or delta.get('reasoning_content'):
                                if first is None:first=time.monotonic()-start
                            content.append(delta.get('content') or '')
                            reasoning.append(delta.get('reasoning_content') or '')
                            finish=choice.get('finish_reason') or finish
                text=''.join(content)
                case=dict(case=label,elapsed_s=round(time.monotonic()-start,4),first_token_s=first,
                           content=text,reasoning_chars=len(''.join(reasoning)),usage=usage,timings=timings,finish=finish,done=done)
                if label=='swa-prompt' or label.startswith('context-grow-'):
                    case['crossed_4096_tokens']=usage.get('prompt_tokens',0)>4096
                report['max_prompt_tokens']=max(report['max_prompt_tokens'],usage.get('prompt_tokens',0))
                results.append(case)
                (output/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),'utf8')
                if not done or not text:raise AssertionError('No completed visible response: '+label)
                expected='42' if label=='short' else '43' if label=='short-followup' else 'emerald'
                correct=(list(map(int,re.findall(r'\d+',text)))==list(range(1,81)) if label=='long-decode'
                         else text.strip().lower().strip('.!` \n')==expected)
                if not correct:
                    raise AssertionError('Incorrect response for '+label+': '+repr(text))
                messages.append(dict(role='assistant',content=text))
                print(json.dumps(case,ensure_ascii=False),flush=True)
            ask('short','What is 17 + 25? Reply with just the number.',True)
            ask('short-followup','Add 1 to your previous answer. Reply with just the number.')
            if not args.short_only:
                for n,(label,prompt) in enumerate(prompts):ask(label,prompt,n==0)
                for n in range(3):ask('swa-followup-'+str(n+1),'What was the marker? Reply with one word.')
                if args.stress:
                    ask('long-decode','List the integers from 1 to 80 inclusive, separated by commas. Do not write anything else.')
                    # Emulate history normalization/editing, forcing a cached-prefix rollback.
                    messages[-1]['content']=','.join(str(n) for n in range(1,61))
                    ask('rewritten-followup','What was the validation marker? Reply with one word.')
            report['passed']=True
    except Exception as error:
        report['error']=type(error).__name__+': '+str(error)
        raise
    finally:
        # Persist failure evidence even when a poisoned driver stalls process-tree termination.
        (output/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),'utf8')
        if proc is not None:
            try:
                if proc.poll() is None:subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],capture_output=True,timeout=20)
                proc.wait(timeout=20)
            except (OSError,subprocess.TimeoutExpired) as error:
                report['cleanup_error']=str(error)
        (output/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),'utf8')
        print(json.dumps({k:v for k,v in report.items() if k!='cases'}),flush=True)


if __name__=='__main__':main()
