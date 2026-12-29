from pathlib import Path
import json,os,shutil,sys

folder=Path(__file__).resolve().parent
src=folder.parents[1]/'Strata'
dst=folder.parent/'backend'
def copy(a,b):
    b.parent.mkdir(parents=True,exist_ok=True)
    if a.suffix in ('.gguf','.bin'):
        if b.exists() and b.samefile(a): return
        if b.exists():raise FileExistsError(f'已有独立权重，请先移走 {b}')
        try: os.link(a,b); return
        except OSError: pass
    shutil.copy2(a,b)
def tree(a,b):
    shutil.copytree(a,b,dirs_exist_ok=True,copy_function=lambda x,y:copy(Path(x),Path(y)),ignore=shutil.ignore_patterns('__pycache__','*.pyc','pip','pip-*.dist-info','tests','.git','*.log','*.jsonl'))
for item in ['bin','terminal','pack','mtp-rt-blk40']:
    tree(src/item,dst/item)
tree(src/'bin/tests',dst/'bin/tests')
copy(src/'docs/bench-results/2026-12-13-rx6800m-gfx1031-qwen4-gsq-rco/bench_ab.py',dst/'bin/bench_ab.py')
for item in ['dense40-gsq3xxs.gguf','expert-profile-40x256.bin','LICENSE']:
    copy(src/item,dst/item)
py=Path(sys.base_prefix)
for glob in ['*.dll','python.exe','LICENSE.txt']:
    for p in py.glob(glob): copy(p,dst/'runtime'/p.name)
for item in ['DLLs','Lib']: tree(py/item,dst/'runtime'/item)
tree(src/'fork-env/Lib/site-packages',dst/'runtime/Lib/site-packages')
cfg=json.loads((src/'Kickskii.json').read_text(encoding='utf-8-sig'))
model=Path(cfg['vision']['mmproj']).parent
data=json.dumps(cfg,ensure_ascii=False,indent=2)
for p,label in [(src,'@root'),(model,'@model')]:data=data.replace(str(p).replace('\\','\\\\'),label)
(dst/'Kickskii.json').write_text(data,encoding='utf8')
shards=sorted(model.glob('*IQ3_XXS-*.gguf'))+[Path(cfg['vision']['mmproj'])]
(dst/'model.json').write_text(json.dumps({p.name:p.stat().st_size for p in shards},indent=2))
