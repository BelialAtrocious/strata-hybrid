"""Opt-in real model/API validation using isolated configs and a disposable process tree."""
import argparse
import base64
import gzip
import json
import os
from pathlib import Path
import re
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zlib

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
from release import DEFAULT_SETTINGS
from llama_support import SPEC_TYPES


def color_png(rgb, size=224):
    """Small deterministic vision fixture, with no image library or network input."""
    def chunk(kind, data):
        return struct.pack('>I', len(data))+kind+data+struct.pack('>I', zlib.crc32(kind+data))
    pixels=(b'\0'+bytes(rgb)*size)*size
    return (b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR', struct.pack('>IIBBBBB', size, size, 8, 2, 0, 0, 0))
            +chunk(b'IDAT', zlib.compress(pixels))+chunk(b'IEND', b''))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['strata', 'llama.cpp', 'strata-glimmer'], required=True)
    parser.add_argument('--model', type=Path, required=True, help='original GGUF, first shard')
    parser.add_argument('--prepared', type=Path, help='existing Strata prepared model directory')
    parser.add_argument('--runtime', type=Path, default=PROJECT / 'backend')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preset', default='fast', choices=['auto', 'fast', 'strict'])
    parser.add_argument('--port', type=int, default=18179)
    parser.add_argument('--spec-type', choices=SPEC_TYPES, default='none', help='llama.cpp speculative mode')
    parser.add_argument('--draft', type=Path, help='matching llama.cpp or Glimmer draft GGUF')
    parser.add_argument('--projector', type=Path, help='matching vision projector GGUF')
    parser.add_argument('--vision', choices=['off','cpu','gpu'], default='off')
    args = parser.parse_args()
    if args.backend=='strata' and args.prepared is None:
        parser.error('--prepared is required for Strata')
    if args.backend!='llama.cpp' and args.spec_type!='none':parser.error('--spec-type is llama.cpp-only')
    if args.backend=='strata' and (args.vision!='off' or args.draft):parser.error('These vision/draft controls are for llama.cpp and Glimmer')
    if args.vision!='off' and args.projector is None:parser.error('--projector is required for vision')
    runtime=args.runtime.resolve(); output=args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    settings=dict(DEFAULT_SETTINGS, BackendKind=args.backend,Model=str(args.model.parent),LlamaModel=str(args.model),
                  LlamaContext='4096',LlamaMoeCache='开启',Context='8192',Resident='8192',Vision='关闭',Effort='none',
                   Port=str(args.port),RdnaPreset=args.preset)
    settings.update(GlimmerModel=str(args.model),GlimmerVision=args.vision,LlamaVision=args.vision,
                    LlamaSpecType=args.spec_type)
    if args.draft:
        settings.update(LlamaDraftModel=str(args.draft),GlimmerDraftModel=str(args.draft),GlimmerDrafting='dflash2')
    if args.projector:settings.update(LlamaProjector=str(args.projector),GlimmerProjector=str(args.projector))
    if args.backend=='strata':
        prepared=args.prepared.resolve()
        settings.update(Native=str(next(prepared.glob('trunk*.gguf'))),Pack=str(prepared/'pack'),
                        Tokenizer=str(prepared/'pack/tokenizer'),MtpDir=str(prepared/'mtp-rt-blk40'),
                        Ple=str(args.model.with_name(args.model.name.replace('00001-of','00002-of'))),
                        Profile=str(prepared/'expert-profile-40x256.bin'))
    config=output/'settings.json';config.write_text(json.dumps(settings,ensure_ascii=False,indent=2),'utf8')
    with socket.socket() as sock:
        if sock.connect_ex(('127.0.0.1',args.port))==0:raise OSError('Test port is already listening')
    url=f'http://127.0.0.1:{args.port}'
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def request(path,payload=None,timeout=240):
        data=None if payload is None else json.dumps(payload).encode()
        headers={'Content-Type':'application/json'} if data is not None else {}
        if path=='/':headers['Accept-Encoding']='gzip'
        req=urllib.request.Request(url+path,data,headers)
        return opener.open(req,timeout=timeout)
    def ask(payload):
        with request('/v1/chat/completions',payload) as r:return json.load(r)
    results=[]
    with (output/'server.log').open('w',encoding='utf8') as log:
        proc=subprocess.Popen([str(runtime/'runtime/python.exe'),'-I','-X','utf8','-u',str(runtime/'launch.py'),
                               '--settings',str(config)],cwd=runtime,stdout=log,stderr=subprocess.STDOUT,
                              env={**os.environ,'STRATA_HYBRID_LANGUAGE':'en'})
        try:
            deadline=time.monotonic()+900
            while True:
                if proc.poll() is not None:raise RuntimeError('Server exited; see '+str(output/'server.log'))
                try:
                    with request('/v1/models',timeout=2) as r:models=json.load(r)
                    break
                except (OSError,TimeoutError):
                    if time.monotonic()>deadline:raise TimeoutError('Model load timeout')
                    time.sleep(1)
            model=models['data'][0]['id']
            if args.backend=='llama.cpp':
                native_log=(output/'server.log').read_text('utf8',errors='replace')
                assert (re.search(r'offloaded [1-9]\d*/\d+ layers to GPU',native_log)
                        or re.search(r'layer \d+ is assigned to device ROCm\d+',native_log)), 'No HIP layer assignment was logged'
                script=(f"$p=Get-CimInstance Win32_Process -Filter 'ParentProcessId={proc.pid}' | "
                        "Where-Object {$_.Name -eq 'llama-server.exe'}; "
                        "if(@($p).Count -ne 1){throw 'Expected one native server'}; "
                        "@((Get-Process -Id $p.ProcessId).Modules | ForEach-Object {$_.FileName}) | ConvertTo-Json")
                native=subprocess.run(['powershell','-NoProfile','-Command',script],capture_output=True,check=True)
                modules=[Path(p) for p in json.loads(native.stdout.decode('utf-8-sig'))]
                for name in ('ggml-hip.dll','amdhip64_7.dll','hipblas.dll','rocblas.dll'):
                    assert (runtime/'llama'/name) in modules,'Isolated HIP runtime not loaded: '+name
                results.append(dict(case='hip-offload',passed=True,runtime_dlls=[str(p) for p in modules if p.parent==runtime/'llama']))
                if args.vision!='off':
                    expected='CPU' if args.vision=='cpu' else r'ROCm\d+'
                    evidence=re.findall(r'mtmd_backends: using '+expected+r' backend',native_log)
                    assert evidence,'Vision device assignment missing from native log'
                    results.append(dict(case='vision-placement',device=args.vision,evidence=evidence))
            if args.backend=='strata-glimmer':
                script=(f"$p=Get-CimInstance Win32_Process -Filter 'ParentProcessId={proc.pid}' | "
                        "Where-Object {$_.Name -eq 'strata-glimmer.exe'}; "
                        "if(@($p).Count -ne 1){throw 'Expected one Glimmer engine'}; "
                        "@((Get-Process -Id $p.ProcessId).Modules | ForEach-Object {$_.FileName}) | ConvertTo-Json")
                native=subprocess.run(['powershell','-NoProfile','-Command',script],capture_output=True,check=True)
                modules=[Path(p) for p in json.loads(native.stdout.decode('utf-8-sig'))]
                assert runtime/'glimmer/amdhip64_7.dll' in modules,'Glimmer must use its isolated HIP runtime'
                results.append(dict(case='glimmer-hip-runtime',passed=True))
            with request('/') as r:
                html=r.read()
                if r.headers.get('Content-Encoding')=='gzip':html=gzip.decompress(html)
                assert r.status==200 and b'<html' in html.lower(),'Native WebUI did not respond with HTML'
                results.append(dict(case='webui',status=r.status))
            body=dict(model=model,messages=[{'role':'user','content':'Return only the result: 17 + 25 = ?'}],
                      max_tokens=96,temperature=0,reasoning_effort='none',chat_template_kwargs={'enable_thinking':False})
            start=time.monotonic();result=ask(body);elapsed=time.monotonic()-start
            text=result['choices'][0]['message'].get('content') or ''
            assert '42' in text,(text,result)
            assert result['usage']['completion_tokens']>0,result
            results.append(dict(case='arithmetic',elapsed_s=round(elapsed,3),response=result))
            if args.backend=='llama.cpp' and args.spec_type!='none':
                result=ask({**body,'max_tokens':96,'messages':[{'role':'user','content':'Write the integers from 1 to 40, separated by commas. No other text.'}]})
                assert result.get('timings',{}).get('draft_n',0)>0,'Selected speculation never offered draft tokens'
                results.append(dict(case='speculative-active',spec_type=args.spec_type,response=result))
            if args.vision!='off':
                for color,rgb in [('red',(255,0,0)),('blue',(0,0,255))]:
                    image=color_png(rgb);(output/(color+'.png')).write_bytes(image)
                    content=[{'type':'text','text':'What is the dominant color in this image? Reply with one English color word only.'},
                             {'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(image).decode('ascii')}}]
                    start=time.monotonic();result=ask({**body,'messages':[{'role':'user','content':content}]})
                    text=result['choices'][0]['message'].get('content') or ''
                    assert re.search(r'\b'+color+r'\b',text,re.I),(color,result)
                    results.append(dict(case='vision-'+color,device=args.vision,elapsed_s=round(time.monotonic()-start,3),response=result))
            with request('/v1/chat/completions',{**body,'stream':True,'messages':[{'role':'user','content':'Reply with exactly: BLUE'}]}) as r:
                pieces=[];done=False
                for line in r:
                    if not line.startswith(b'data: '):continue
                    data=line[6:].strip()
                    if data==b'[DONE]':done=True;break
                    item=json.loads(data)
                    for c in item.get('choices',[]):pieces.append(c.get('delta',{}).get('content') or '')
                assert done and 'BLUE' in ''.join(pieces),pieces
                results.append(dict(case='stream',text=''.join(pieces),done=done))
            result=ask({**body,'messages':[{'role':'user','content':'Return a JSON object with key ok set to true.'}],
                        'response_format':{'type':'json_object'}})
            parsed=json.loads(result['choices'][0]['message']['content']);assert parsed.get('ok') is True,parsed
            results.append(dict(case='json',response=result))
            result=ask({**body,'messages':[{'role':'user','content':'Call get_weather for Paris.'}],
                        'tools':[{'type':'function','function':{'name':'get_weather','description':'Get weather in a city',
                                  'parameters':{'type':'object','properties':{'city':{'type':'string'}},'required':['city']}}}],
                        'tool_choice':{'type':'function','function':{'name':'get_weather'}}})
            tool=result['choices'][0]['message']['tool_calls'][0]['function']
            assert tool['name']=='get_weather' and json.loads(tool['arguments'])['city'].lower()=='paris',result
            results.append(dict(case='tool-call',response=result))
            try:
                unknown=ask({**body,'model':'not-a-loaded-model'})
                # Both native servers may treat model as a client label in single-model mode.
                assert unknown.get('choices'),unknown
                results.append(dict(case='unknown-model',status=200,behavior='upstream single-model routing'))
            except urllib.error.HTTPError as error:
                assert error.code==404,error
                results.append(dict(case='unknown-model',status=error.code))
            prefix='The validation marker is emerald. '*80
            for label in ('cold','repeat'):
                result=ask({**body,'messages':[{'role':'user','content':prefix+'What is the marker? One word.'}]})
                assert 'emerald' in (result['choices'][0]['message'].get('content') or '').lower(),result
                results.append(dict(case=label,response=result))
            if args.backend=='llama.cpp':
                assert results[-1]['response'].get('timings',{}).get('cache_n',0)>0,'Native prefix cache was not reused'
            else:
                assert results[-1]['response']['usage'].get('prompt_tokens_details',{}).get('cached_tokens',0)>0,'Strata prefix cache was not reused'
            with request('/metrics') as r:metrics=r.read().decode()
            (output/'metrics.txt').write_text(metrics,'utf8')
            (output/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),'utf8')
        finally:
            if proc.poll() is None:subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],capture_output=True)
            proc.wait(timeout=30)
            (output/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),'utf8')
    # A restart must not fail due to an orphaned listener from the child process.
    deadline=time.monotonic()+10
    while True:
        with socket.socket() as sock:
            if sock.connect_ex(('127.0.0.1',args.port))!=0:break
        if time.monotonic()>deadline:raise AssertionError('Orphaned model listener after stop')
        time.sleep(.1)
    print(json.dumps(dict(backend=args.backend,model=model,cases=len(results),passed=True)),flush=True)


if __name__=='__main__':main()
