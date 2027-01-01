import json, os, sys, socket, _winapi, runpy, subprocess, shutil, re, locale, hashlib, tempfile
from pathlib import Path

root=Path(__file__).resolve().parent
os.chdir(root)
def load(p): return Path(p).read_text(encoding='utf-8-sig')
def language():
    selected=os.environ.get('STRATA_HYBRID_LANGUAGE')
    if selected in ('zh-CN','en'):return selected
    try:
        pref=Path(os.environ['LOCALAPPDATA'])/'strata-hybrid/language.txt'
        selected=pref.read_text(encoding='utf-8-sig').strip()
        if selected in ('zh-CN','en'):return selected
    except (OSError,KeyError):pass
    import ctypes
    culture=locale.windows_locale.get(ctypes.windll.kernel32.GetUserDefaultUILanguage(),'en_US')
    return 'zh-CN' if culture.lower().startswith('zh') else 'en'

def message(zh,en):return zh if language()=='zh-CN' else en

def lora_paths(settings,native,pack,create):
    # Disabled legacy configurations do not import numpy, inspect adapters or create caches.
    if settings.get('LoraOn','关闭')!='开启':return pack,native,None
    if settings.get('DenseSame','开启')!='开启':
        raise ValueError(message('LoRA 需要启用 Native 同时用于 Dense','LoRA requires Use Native for Dense too'))
    adapter=settings.get('LoraPath','').strip()
    if not adapter:raise ValueError(message('请选择 LoRA 文件或 PEFT 目录','Select a LoRA file or PEFT folder'))
    sys.path.insert(0,str(root))
    from lora_support import prepare_adapter
    return prepare_adapter(root,native,pack,adapter,settings.get('LoraScale','1'),create=create)

def cache_arguments(settings):
    """Native, exact-prefix reuse. This is not KVMem paging or sparse recall.

    Keep the legacy conversation-cache budget independent, including an explicit
    zero. Old manager configs gain checkpoints without enabling RAM-heavy parking.
    """
    def number(key,default,low,high):
        raw=str(settings.get(key,default))
        if not raw.isascii() or not raw.isdecimal() or not low<=int(raw)<=high:
            raise ValueError(message('缓存参数无效：','Invalid cache setting: ')+key)
        return int(raw)
    checkpoints=number('PromptCache',6,0,64)
    every=number('CacheEvery',4096,0,524288)
    budget=number('Cache',0,0,16384)
    slots=number('Slots',4,1,128)
    args=['--prompt-cache',str(checkpoints),'--prompt-cache-every',str(every),
          '--conversation-cache-mib',str(budget),'--conversation-cache-slots',str(slots if budget else 0)]
    if checkpoints:
        if every and settings.get('CacheTail','开启')=='开启':args.append('--prompt-cache-tail')
        if settings.get('CacheSpread','开启')=='开启':args.append('--prompt-cache-spread')
    return args
def write(path,text):
    path=Path(path)
    tmp=path.with_suffix('.new')
    tmp.write_text(text,encoding='utf8')
    tmp.replace(path)

def convert(src,out):
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError(message('输出目录必须为空','Output folder must be empty'))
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

def rdna2_options(settings, cfg):
    if settings['KV'].lower()=='int8':
        raise ValueError(message('此 RDNA2 版本不支持 INT8 KV，请改用 nvfp4','INT8 KV is unsupported on this RDNA2 build; select nvfp4'))
    effort=settings['Effort']
    # 0.1.96 maps the bare family ID to Compact (.strata) before checking --native.
    if str(cfg.get('model_name','')).lower()=='qwen4-35b-a3b':
        cfg['aliases']=['Qwen4-35B-A3B','qwen4-35b-a3b']
        cfg['model_name']='qwen4-35b-a3b-gguf'
    cfg.update(arch='qwen4exp_q4_lite',backend='hip',drafting='off',gpu=0,hip_ordinal=0,
               effort='off' if effort=='none' else effort,thinking='off' if effort=='none' else 'on')
    context=int(settings['Context'])
    if context>262144:
        cfg['args'].extend(['--rope-scaling','yarn','--rope-scale',f'{context/262144:.2f}',
                            '--yarn-orig-ctx','262144'])
    cfg['env']={'STRATA_ROUTE_TAIL_SKIP':'0','STRATA_VERIFY_ASYNC_LAUNCH':'0',
                'STRATA_ATTN_V3':'0','STRATA_PREFILL_LAYER_MAJOR':'1','STRATA_LM_HIP':'1'}

def rdna2_preset(settings,env):
    mode=settings.get('RdnaPreset','auto')
    if mode not in ('auto','fast','strict'):raise ValueError('Invalid RDNA2 preset')
    if mode=='auto':return
    fast=mode=='fast'
    env.update(STRATA_GFX103_DEFAULTS='1',STRATA_PREFILL_MMQ='1',STRATA_LM_HIP='1',
               STRATA_HIP_PROMPT_F16='1',STRATA_GFX103_FAST_DEFAULTS=str(int(fast)),
               STRATA_EXP_MODE='8' if fast else '0',STRATA_EXP_IQ2S=str(int(fast)),
               STRATA_EXP_DOWN_EXPDEC='2' if fast else '0',STRATA_EXPDEC=str(int(fast)),
               STRATA_EXPDEC_DOWN=str(int(fast)),STRATA_MTP_HEAD_PROXY=str(int(fast)))
    for name in ('DENSE_I8','DENSE_I8_UPMIX','DENSE_I8_F32O'):env['STRATA_'+name]=str(int(fast))
    for name in ('ROUTE_WIN','HC_Q8','TSUM','CVEC_FUSE','DEQUANT_WIDE','PF_NOWIDEN','GR_Q32_G',
                 'HC_UPMIX16','TOPK_AUTO','SELECT_SIMT','VERIFY_DEVICE_HITS','MMVQ_SET','IDX_PAIR',
                 'NODE_FUSE','QSA_FUSE_GATE_Q8','QSA_GATE_Q8','HEAD_SAMPLE','MTP_HIP_PRIO','MMQ_KQ',
                 'KV_PREFETCH','PREFILL_ROUTED_STREAM'):env['STRATA_'+name]='1'
    env.update(STRATA_PF_IQ_TJ='20',STRATA_PF_NL_TJ='20',STRATA_HC_DOWNSK='8',STRATA_MTP_MULTI_COPY='2')

def check_expert_engine(pack):
    index=pack/'native_experts.txt'
    if not index.is_file():return
    with index.open(encoding='utf-8-sig') as stream:
        header=stream.readline()
    if not header.startswith(('# strata native experts v7:', '# strata native experts v6: layer g_type u_type d_type ')):return
    info=root/'bin/BUILD.json'
    if not info.is_file() or not json.loads(load(info)).get('hybrid_mixed_experts',False):
        raise ValueError(message('此 Pack 需要带混合专家补丁的 Hybrid 引擎，上游原版 0.1.96 无法读取',
                                 'This pack requires the Hybrid mixed-expert engine; upstream 0.1.96 cannot read it'))

# RadixArk/Qwen4-35B-A3B-Dflash2 at e2d573467f835d61d460885e34eb2b0fdd52f187.
# Both DF2P v1 packs retain the original BF16 selector tables.
QWEN_PACKS = {
    405419008: 'b7db0283da0ac68ee28a338876ca71216af285f958b65a2e5af6d4352d6d0476',
    539374592: 'ca3ab1736a53e2be35fce64b853c5d2d54b6bd795eb4cf15d8987c457b8136af',
}


def check_draft_file(path, expected):
    if not path.is_file():
        raise FileNotFoundError(str(path))
    with path.open('rb') as stream:
        if not expected or hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
            raise ValueError(message('Qwen4 DFlash2 文件不匹配，请核对版本或重新转换：',
                                     'Qwen4 DFlash2 file mismatch. Check revision or convert again: ') + str(path))


def convert_qwen_draft(source, output):
    source, output = Path(source).resolve(), Path(output).absolute()
    config = source.with_name('config.json')
    if output.suffix.lower() != '.pack' or output.exists():
        raise ValueError(message('请指定新的 .pack 文件。', 'Choose a new .pack file.'))
    check_draft_file(config, '62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f')
    check_draft_file(source, '50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d')
    # Never expose a partial pack. Windows rename also refuses a destination
    # created by another conversion while this one was running.
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        temp = Path(folder) / 'draft.pack'
        subprocess.run([sys.executable, '-I', '-B', '-X', 'utf8', '-u',
                        str(root/'terminal/tools/dflash2_pack.py'), '--q4_0',
                        str(source), str(config), str(temp)], check=True)
        check_draft_file(temp, QWEN_PACKS[405419008])
        temp.rename(output)
    print('Qwen4 DFlash2 Q4_0 + BF16:', output, flush=True)


def qwen_draft_args(settings):
    window = str(settings.get('QwenDraftWindow', '6'))
    confidence = float(str(settings.get('QwenDraftConf', '0.35')))
    if window not in ('2','3','4','5','6','7','8') or not 0 <= confidence <= 1:
        raise ValueError('QwenDraftWindow: 2–8; QwenDraftConf: 0–1')
    draft = Path(settings.get('QwenDraftPack') or '').resolve()
    if not draft.is_file() or draft.suffix.lower() != '.pack':
        raise ValueError(message('请选择 Qwen4 DFlash2 的 .pack 文件。', 'Select a Qwen4 DFlash2 .pack file.'))
    check_draft_file(draft, QWEN_PACKS.get(draft.stat().st_size))
    vocab = root/'terminal/data/draft_vocab.bin'
    check_draft_file(vocab, 'b1e1d3a7a9e4bf862dcd5923ce661fb59bbd07907e594df5cf86a62ac235cb91')
    return ['--spec', window, '--suffix-draft', '0', '--draft', 'dflash2', '--draft-model', str(draft),
            '--draft-fallback', 'none', '--draft-tap', 'block-input', '--mtp-draft-vocab', str(vocab),
            '--draft-conf', str(confidence), '--spec-min-p', '0.4']


def check_glimmer_profile(backend, cfg):
    # An older executable can silently ignore the new long-prefill pacing option.
    # Compare to the patch shipped with this manager, including for --check/export.
    sampled='0008-glimmer-rdna2-sampled-decode.patch'
    extended='0009-glimmer-hip-prefix-pacing.patch'
    required=(cfg['env'].get('GLIMMER_LONG_PREFILL_DUTY')=='auto' or
              cfg['args'][cfg['args'].index('--slot-cache-mib')+1]!='0')
    exe='strata-glimmer.exe'
    local=backend/'glimmer'
    try:
        manifest=json.loads(load(local/'BUILD.json'))
        patches=manifest['patches']
        if not isinstance(patches,list) or not patches:raise ValueError('Missing patches')
        use_extension=required or patches[-1].get('name')==extended
        names=[sampled,extended] if use_extension else [sampled]
        expected=[dict(name=p,sha256=hashlib.sha256((backend.parent/'engine-patches'/p).read_bytes()).hexdigest()) for p in names]
        if patches[-len(expected):]==expected:
            with (local/exe).open('rb') as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest()==manifest['files'][exe]:return
    except (OSError,ValueError,KeyError,TypeError,IndexError,AttributeError):
        pass
    profile='dot2-'+cfg['args'][cfg['args'].index('--prefill-chunk')+1]
    if required:
        raise ValueError(message(f'{profile} 的 auto 和会话缓存需要带 0009 补丁的匹配引擎。请更新附加包，或选择固定占空比并将会话缓存设为 0。',
                                  f'{profile} auto pacing and slot cache require the matching 0009 add-on. Update it or use a fixed duty and zero slot cache.'))
    raise ValueError(message(f'{profile} 需要匹配的 strata-glimmer 引擎。请重新解压同版本主包与附加包。',
                              f'{profile} requires a matching strata-glimmer engine. Extract the same version of both archives again.'))


def prepare(settings,export=None):
    backend=settings.get('BackendKind','strata')
    if backend not in ('strata','llama.cpp','strata-glimmer'):raise ValueError('Unknown inference backend')
    if backend in ('llama.cpp','strata-glimmer'):
        sys.path.insert(0,str(root))
        if backend=='llama.cpp':from llama_support import config,run
        else:
            if not (root/'glimmer_support.py').is_file() or not (root/'glimmer/strata-glimmer.exe').is_file():
                raise ValueError(message('请将同版本 strata-glimmer 附加包解压至管理器所在目录。',
                                         'Extract the matching strata-glimmer add-on next to the manager.'))
            from glimmer_support import config,run
        cfg=config(root,settings)
        if backend=='strata-glimmer' and 'GLIMMER_PROMPT_DOT2' in cfg['env']:
            check_glimmer_profile(root,cfg)
        if export:write(export,json.dumps(cfg,ensure_ascii=False,indent=2))
        elif '--check' in sys.argv:print(json.dumps(cfg,ensure_ascii=False),flush=True)
        else:run(cfg)
        return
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
            s.settimeout(1)
            if s.connect_ex(('127.0.0.1' if host in ('0.0.0.0','localhost') else host,port))==0:
                raise OSError(message('服务端口已被占用','The service port is already in use'))
    cfg=json.loads(load('Kickskii.json').replace('@root',json.dumps(str(root))[1:-1]).replace('@model',json.dumps(str(model))[1:-1]))
    cfg.update(port=port,reasoning_effort=settings['Effort'],reasoning_budget_tokens=int(settings['Budget']))
    cfg['host']=host
    pack=path('Pack',native.parent/'pack')
    if not bundled and pack==root/'pack':raise ValueError(message('请选择与 Native 匹配的独立 Pack 目录','Select a separate Pack folder matching Native'))
    tok=path('Tokenizer',pack/'tokenizer');require(tok/'tokenizer.json');cfg['tokenizer']=str(tok)
    args=cfg['args']=[]
    rdna2_options(settings,cfg)
    # Validate before any optional adapter conversion or model index update.
    draft_args = qwen_draft_args(settings) if settings.get('MtpOn') == 'DFlash2' else None
    def add(flag,*values):args.extend(['--'+flag,*map(str,values)])
    source_pack=pack
    check_expert_engine(pack)
    pack,dense,lora=lora_paths(settings,native,pack,create='--check' not in sys.argv)
    if lora:
        print('LoRA: '+json.dumps({k:v for k,v in lora.items() if k!='targets'},ensure_ascii=False),flush=True)
        cfg['strata_hybrid_lora']={'path':settings['LoraPath'],'scale':settings.get('LoraScale','1'),
            'source_pack':str(source_pack),'source_native':str(native),'source_tokenizer':str(tok)}
    if pack.is_dir() or settings.get('Pack'):
        require(pack/'index.txt');require(pack/'dense.bin');add('pack',pack)
    add('native',native)
    if enabled('DenseSame','开启'):add('native-dense-gguf',dense)
    if enabled('PleOn','开启'):
        if settings.get('Ple'):ple=Path(settings['Ple'])
        elif files:ple=model/next((k for k in files if '00002-of' in k),'')
        else:ple=None
        if not ple:raise ValueError(message('请选择当前量化的 PLE 分片，或关闭 PLE','Select the PLE shard for this quantization, or disable PLE'))
        require(ple);add('ple-gguf',ple);add('ple-io',settings.get('PleIo','direct'))
    else:add('no-ple')
    profile=path('Profile',native.parent/'expert-profile-40x256.bin')
    if settings.get('Profile') or profile.exists():require(profile);add('expert-profile',profile)
    add('expert-cache','auto');add('resident-experts');add('prefill',settings.get('Prefill','auto'))
    for key,name in [('max-context','Context'),('kv-resident','Resident'),('kv','KV'),('vram-reserve-mib','Reserve')]:add(key,settings[name])
    args.extend(cache_arguments(settings))
    if draft_args:
        # The bundled server preserves explicit flags in manual mode.
        cfg['drafting']='manual'
        cfg['env']['STRATA_POOL_SPIN_US']='1000'
        args.extend(draft_args)
    elif enabled('MtpOn','开启') and int(settings['Spec'])>0:
        mtp=path('MtpDir',native.parent/'mtp-rt-blk40');require(mtp/'experts.bin');require(mtp/'dense.bin')
        cfg.update(qwen4_mtp=str(mtp),qwen4_mtp_mode='on',qwen4_mtp_spec=int(settings['Spec']),
                   qwen4_mtp_min_p=float(settings['Threshold']))
    else:
        cfg['qwen4_mtp_mode']='off'
        add('spec',2)  # Native packs require a verification window even without a drafter.
    if enabled('Deterministic'):add('deterministic')
    if not vision:cfg.pop('vision')
    else:
        hip=settings['Vision']=='HIP'
        if not bundled and not settings.get('Projector'):raise ValueError(message('请选择当前模型的 mmproj，或关闭视觉','Select this model\'s mmproj, or disable vision'))
        reader=path('Reader',root/'bin'/('strata-vision-hip.exe' if hip else 'strata-vision.exe'))
        proj=path('Projector',cfg['vision']['mmproj']);require(reader);require(proj)
        cfg['vision'].update(threads=int(settings['Threads']),exe=str(reader),gpu=hip,mmproj=str(proj),model=str(native),max_tokens=int(settings.get('ImageTokens',1024)))
        add('vision')
    env=cfg['env']
    if any((root/'bin').glob('*-rocblas-*.txt')):env['STRATA_ROCBLAS_TUNING']=str(root/'bin')
    for key,names in {'Experimental':'GFX103_DEFAULTS GFX103_FAST_DEFAULTS','Mmq':'PREFILL_MMQ','Dense':'DENSE_I8 DENSE_I8_UPMIX DENSE_I8_F32O','Proven':'ROUTE_WIN HC_Q8 TSUM CVEC_FUSE','Expdec':'EXPDEC','Down':'EXPDEC_DOWN','Proxy':'MTP_HEAD_PROXY','StreamOff':'SH_STREAM'}.items():
        if settings.get(key,'自动')=='自动':continue
        for name in names.split():env['STRATA_'+name]=str(int(enabled(key)!=(key=='StreamOff')))
        if key=='Experimental':env['STRATA_NO_WAVE32_PATTN']=str(int(not enabled(key)))
    for key,name in {'R':'EXPDEC_R','DR':'EXPDEC_DR','MinB':'EXPDEC_MINB','Keep':'RAM_KEEP_GIB','Pin':'ARENA_PIN_GIB'}.items():
        if settings.get(key,'auto')!='auto':env['STRATA_'+name]=settings[key]
    rdna2_preset(settings,env)
    if draft_args:
        for name in ('STRATA_MTP_HEAD_PROXY','STRATA_MTP_HIP_PRIO','STRATA_MTP_MULTI_COPY'):
            env.pop(name,None)
    if bundled and files:
        for file,size in files.items():
            if file.startswith('mmproj') and (not vision or settings.get('Projector')):continue
            if '00002-of' in file and (settings.get('Ple') or not enabled('PleOn','开启')):continue
            if (model/file).stat().st_size!=size:raise ValueError(message('模型文件大小不符 ','Model file size mismatch: ')+file)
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
    header=next((s for s in raw if s.startswith('# strata native experts v')),'# strata native experts v3')
    version=re.match(r'# strata native experts v(\d+)',header)
    v=int(version[1]) if version else 3
    if v==6 and 'v6: layer g_type u_type d_type ' not in header:
        raise ValueError(message('不能改写 Q4S 专家索引','Cannot rewrite a Q4S expert index'))
    if v not in (2,3,4,5,6,7):raise ValueError(message('专家索引版本不支持','Unsupported expert index version'))
    fields=9 if v in (6,7) else 8
    if len(rows)!=40 or any(len(r) not in (fields,fields+1) or int(r[0])!=i for i,r in enumerate(rows)):raise ValueError(message('专家索引错误','Invalid expert index'))
    if all(len(r)==fields for r in rows):
        # 专家直接读自 --native（trunk40 视图）的绝对偏移，无需附加原始分片路径
        return
    if '--check' in sys.argv:return
    link=root/'model-source'
    try:source=os.path.relpath(model/shard,root)
    except ValueError:source=None
    if not source or ',' in source or not source.isascii() or any(c.isspace() for c in source):
        if link.is_junction() and link.resolve()!=model:os.rmdir(link)
        if not link.exists():_winapi.CreateJunction(str(model),str(link))
        if link.resolve()!=model:raise ValueError(message('model-source 路径已被占用','model-source path is already in use'))
        source='model-source/'+shard
    write('pack/native_experts.txt',header+'\n'+''.join(' '.join(r[:fields])+' '+source+'\n' for r in rows))

if __name__=='__main__':
    if '--prepare' in sys.argv:convert(Path(sys.argv[2]),Path(sys.argv[3]))
    elif sys.argv[1:2]==['--prepare-qwen-draft']:convert_qwen_draft(*sys.argv[2:])
    elif '--lora-inspect' in sys.argv:
        settings=json.loads(load(sys.argv[2]))
        # Force validation for the Inspect button, without changing the saved enable/disable setting.
        settings['LoraOn']='开启'
        native=Path(settings.get('Native') or root/'dense40-gsq3xxs.gguf').resolve()
        pack=Path(settings.get('Pack') or native.parent/'pack').resolve()
        print(json.dumps(lora_paths(settings,native,pack,False)[2],ensure_ascii=False,indent=2),flush=True)
    elif '--export' in sys.argv:prepare(json.loads(load(sys.argv[2])),sys.argv[3])
    elif '--settings' in sys.argv:prepare(json.loads(load(sys.argv[sys.argv.index('--settings')+1])))
    else:prepare(json.loads(load('manager.json')))
