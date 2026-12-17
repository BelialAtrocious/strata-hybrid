import json, os, sys, socket, _winapi, runpy, subprocess, shutil, re
from pathlib import Path

root=Path(__file__).resolve().parent
os.chdir(root)
def load(p): return Path(p).read_text(encoding='utf-8-sig')
def write(path,text):
    path=Path(path)
    tmp=path.with_suffix('.new')
    tmp.write_text(text,encoding='utf8')
    tmp.replace(path)

def convert(src,out):
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('输出目录必须为空')
    stem=re.sub(r'(?i)-00001-of-\d+$','',src.stem)
    native=out/('trunk40-'+stem+'.gguf')
    print('split',src.name,flush=True)
    subprocess.run([sys.executable,'-X','utf8',str(root/'terminal/tools/qwen4_split_gguf.py'),'--gguf',str(src),'--out',str(native)],check=True)
    print('pack',flush=True)
    subprocess.run([sys.executable,'-X','utf8',str(root/'terminal/tools/iq_pack.py'),'--gguf',str(native),'--out',str(out/'pack'),'--compat-bf16'],check=True)
    print('mtp',flush=True)
    subprocess.run([sys.executable,'-X','utf8',str(root/'terminal/tools/qwen4_mtp_rt.py'),'--gguf',str(src),'--out',str(out/'mtp-rt-blk40'),'--experts','native'],check=True)
    profile=root/'expert-profile-40x256.bin'
    if profile.is_file():shutil.copyfile(profile,out/'expert-profile-40x256.bin')
    files={p.name:p.stat().st_size for p in src.parent.glob('*.gguf') if p.name.startswith(stem) or p.name.lower().startswith('mmproj')}
    write(out/'model.json',json.dumps(files,indent=2))
    write(out/'source.txt',str(src))

def prepare(settings,export=None):
    def enabled(key,default='关闭'):return settings.get(key,default)=='开启'
    def require(path):
        if not Path(path).is_file():raise FileNotFoundError(str(path))
    def path(key,default):return Path(settings.get(key) or default).resolve()
    model=Path(settings['Model']).resolve()
    vision=settings['Vision']!='关闭'
    native=path('Native',root/'dense40-gsq3xxs.gguf');require(native)
    bundled=native.parent==root
    files=json.loads(load('model.json')) if (root/'model.json').is_file() else {}
    for p in ['bin/strata.exe','bin/amdhip64_7.dll','bin/rocm/bin/rocblas.dll','terminal/serve/server.py']:require(p)
    port=int(settings['Port'])
    host=settings.get('Host','127.0.0.1')
    if not export:
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
            s.bind((host,port))
    cfg=json.loads(load('Kickskii.json').replace('@root',json.dumps(str(root))[1:-1]).replace('@model',json.dumps(str(model))[1:-1]))
    cfg.update(port=port,reasoning_effort=settings['Effort'],reasoning_budget_tokens=int(settings['Budget']))
    cfg['host']=host
    pack=path('Pack',native.parent/'pack')
    if not bundled and pack==root/'pack':raise ValueError('请选择与 Native 匹配的独立 Pack 目录')
    tok=path('Tokenizer',pack/'tokenizer');require(tok/'tokenizer.json');cfg['tokenizer']=str(tok)
    args=cfg['args']=[]
    def add(flag,*values):args.extend(['--'+flag,*map(str,values)])
    if pack.is_dir() or settings.get('Pack'):
        require(pack/'index.txt');require(pack/'dense.bin');add('pack',pack)
    add('native',native)
    if enabled('DenseSame','开启'):add('native-dense-gguf',native)
    if enabled('PleOn','开启'):
        if settings.get('Ple'):ple=Path(settings['Ple'])
        elif files:ple=model/next((k for k in files if '00002-of' in k),'')
        else:ple=None
        if not ple:raise ValueError('请选择当前量化的 PLE 分片，或关闭 PLE')
        require(ple);add('ple-gguf',ple);add('ple-io',settings.get('PleIo','direct'))
    else:add('no-ple')
    profile=path('Profile',native.parent/'expert-profile-40x256.bin')
    if settings.get('Profile') or profile.exists():require(profile);add('expert-profile',profile)
    add('expert-cache','auto');add('resident-experts');add('prefill',settings.get('Prefill','auto'))
    for key,name in [('max-context','Context'),('kv-resident','Resident'),('kv','KV'),('vram-reserve-mib','Reserve')]:add(key,settings[name])
    add('prompt-cache',0);cache=int(settings.get('Cache',0));add('conversation-cache-mib',cache);add('conversation-cache-slots',settings.get('Slots',4) if cache else 0)
    if enabled('MtpOn','开启') and int(settings['Spec'])>0:
        mtp=path('MtpDir',native.parent/'mtp-rt-blk40');require(mtp/'experts.bin');require(mtp/'dense.bin')
        add('mtp',mtp);add('spec',settings['Spec']);add('spec-min-p',settings['Threshold'])
    if enabled('Deterministic'):add('deterministic')
    if not vision:cfg.pop('vision')
    else:
        hip=settings['Vision']=='HIP'
        if not bundled and not settings.get('Projector'):raise ValueError('请选择当前模型的 mmproj，或关闭视觉')
        reader=path('Reader',root/'bin'/('strata-vision-hip.exe' if hip else 'strata-vision.exe'))
        proj=path('Projector',cfg['vision']['mmproj']);require(reader);require(proj)
        cfg['vision'].update(threads=int(settings['Threads']),exe=str(reader),gpu=hip,mmproj=str(proj),model=str(native),max_tokens=int(settings.get('ImageTokens',1024)))
        add('vision')
    env={'STRATA_ROUTE_TAIL_SKIP':'0'}
    if any((root/'bin').glob('*-rocblas-*.txt')):env['STRATA_ROCBLAS_TUNING']=str(root/'bin')
    for key,names in {'Experimental':'GFX103X_EXPERIMENTAL','Mmq':'PREFILL_MMQ','Dense':'DENSE_I8 DENSE_I8_UPMIX DENSE_I8_F32O','Proven':'ROUTE_WIN HC_Q8 TSUM CVEC_FUSE','Expdec':'EXPDEC','Down':'EXPDEC_DOWN','Proxy':'MTP_HEAD_PROXY','StreamOff':'SH_STREAM'}.items():
        if settings.get(key,'自动')=='自动':continue
        for name in names.split():env['STRATA_'+name]=str(int(enabled(key)!=(key=='StreamOff')))
        if key=='Experimental':env['STRATA_NO_WAVE32_PATTN']=str(int(not enabled(key)))
    for key,name in {'R':'EXPDEC_R','DR':'EXPDEC_DR','MinB':'EXPDEC_MINB','Keep':'RAM_KEEP_GIB','Pin':'ARENA_PIN_GIB'}.items():
        if settings.get(key,'auto')!='auto':env['STRATA_'+name]=settings[key]
    cfg['env']=env
    if bundled and files:
        for file,size in files.items():
            if file.startswith('mmproj') and (not vision or settings.get('Projector')):continue
            if '00002-of' in file and (settings.get('Ple') or not enabled('PleOn','开启')):continue
            if (model/file).stat().st_size!=size:raise ValueError('模型文件大小不符 '+file)
        if pack==root/'pack' and not export:update_index(files,model)
    if export:
        cfg['open_browser']=enabled('Browser')
        write(export,json.dumps(cfg,ensure_ascii=False,indent=2))
        return
    print(' '.join(args),env)
    if '--check' in sys.argv:return
    write('run.json',json.dumps(cfg,ensure_ascii=False,indent=2))
    os.environ.update(env)
    os.environ.update(HIP_PATH=str(root/'bin/rocm'),ROCM_HOME=str(root/'bin/rocm'),STRATA_NO_PRESET='1',STRATA_ROUTE_TAIL_SKIP='0',
                      PATH=os.pathsep.join(cfg['lib_dirs']+[os.environ['PATH']]))
    server=str(root/'terminal/serve/server.py')
    sys.path.insert(0,str(Path(server).parent))
    sys.argv=[server,'--engine','strata','--config',str(root/'run.json'),'--host',host,'--port',str(port),'--offline']
    if host in ('127.0.0.1','localhost'):sys.argv.append('--no-api-key')
    runpy.run_path(server,run_name='__main__')

def update_index(files,model):
    shard=next((k for k in files if '00001-of' in k),None)
    if not shard:return
    raw=[s for s in load('pack/native_experts.txt').splitlines() if s]
    rows=[s.split() for s in raw if not s.startswith('#')]
    if len(rows)!=40 or any(len(r) not in (8,9) or int(r[0])!=i for i,r in enumerate(rows)):raise ValueError('专家索引错误')
    if all(len(r)==8 for r in rows):
        # 专家直接读自 --native（trunk40 视图）的绝对偏移，无需附加原始分片路径
        return
    if '--check' in sys.argv:return
    link=root/'model-source'
    try:source=os.path.relpath(model/shard,root)
    except ValueError:source=None
    if not source or ',' in source or not source.isascii() or any(c.isspace() for c in source):
        if link.is_junction() and link.resolve()!=model:os.rmdir(link)
        if not link.exists():_winapi.CreateJunction(str(model),str(link))
        if link.resolve()!=model:raise ValueError('model-source 路径已被占用')
        source='model-source/'+shard
    write('pack/native_experts.txt','# strata native experts v3\n'+''.join(' '.join(r[:8])+' '+source+'\n' for r in rows))

if __name__=='__main__':
    if '--prepare' in sys.argv:convert(Path(sys.argv[2]),Path(sys.argv[3]))
    elif '--export' in sys.argv:prepare(json.loads(load(sys.argv[2])),sys.argv[3])
    else:prepare(json.loads(load('manager.json')))
