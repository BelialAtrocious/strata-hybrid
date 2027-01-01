"""Assemble a redistributable strata-hybrid release zip.

Includes the manager EXE and the engine/runtime parts of backend/.
Excludes model weights, prepared model artifacts (pack, mtp, dense/trunk),
logs and machine-local settings; those are created by one-click setup.
"""
from pathlib import Path
import argparse, hashlib, json, os, re, runpy, sys, zipfile

VERSION = "1.6.0-preview.5"
src = Path(__file__).resolve().parent
proj = src.parent
dist = proj / "dist"
backend = proj / "backend"
exe = proj / "strata-hybrid.exe"
BACKEND_ITEMS = ("bin", "runtime", "terminal", "llama", "Kickskii.json", "LICENSE", "launch.py",
                 "lora_support.py", "llama_support.py", "expert-profile-40x256.bin")
DOCUMENTS = ("使用说明.md", "USER-GUIDE.md", "CACHE-PORTING.md", "LORA.md", "LORA-VALIDATION.md", "MIXED-QUANT.md",
             "THREE-ENGINES.md", "MUSE-GLIMMER-RESEARCH.md", "RELEASE-NOTES.md", "LICENSE", "THIRD-PARTY.md")

DEFAULT_SETTINGS = {
    "BackendKind": "strata", "LlamaModel": "", "LlamaContext": "8192", "LlamaThreads": "6",
    "LlamaGpuLayers": "auto", "LlamaKV": "f16", "LlamaMoeCache": "关闭", "RdnaPreset": "auto",
    "LlamaFlash": "auto", "LlamaBatch": "2048", "LlamaUbatch": "512", "LlamaParallel": "1",
    "LlamaVision": "off", "LlamaProjector": "", "LlamaImageTokens": "1024", "LlamaGlimmerEmbedding": "auto",
    "LlamaSpecType": "none", "LlamaDraftModel": "", "LlamaDraftMax": "3", "LlamaDraftMin": "0",
    "LlamaDraftGpuLayers": "auto", "LlamaDraftThreads": "6", "LlamaDraftPMin": "0", "LlamaDraftSampling": "greedy",
    "GlimmerModel": "", "GlimmerContext": "8192", "GlimmerKV": "auto", "GlimmerSwaKV": "auto",
    "GlimmerDrafting": "off", "GlimmerDraftModel": "", "GlimmerDraftK": "7", "GlimmerSuffix": "auto",
    "GlimmerHostSelector": "auto", "GlimmerCpuFfn": "auto", "GlimmerVision": "off", "GlimmerProjector": "",
    "GlimmerSlotCache": "0", "GlimmerRdna2Attention": "0", "GlimmerPrefill": "standard", "GlimmerLongPrefillDuty": "30",
    "Context": "262144", "Resident": "32768", "KV": "nvfp4", "Reserve": "1536",
    "Spec": "3", "Threshold": "0.5", "Effort": "high", "Budget": "0",
    "QwenDraftPack": "", "QwenDraftWindow": "6", "QwenDraftConf": "0.35",
    "Vision": "开启", "Threads": "6", "Port": "8179",
    "temperature": "1", "top_p": "0.95", "top_k": "20", "seed": "",
    "Experimental": "自动", "Mmq": "自动", "Dense": "自动", "Proven": "自动",
    "Expdec": "自动", "Down": "自动", "Proxy": "自动", "StreamOff": "自动",
    "Deterministic": "关闭", "R": "auto", "DR": "auto", "MinB": "auto",
    "Prefill": "auto", "Cache": "0", "Slots": "4", "Pin": "auto", "Keep": "auto",
    "PromptCache": "6", "CacheEvery": "4096", "CacheTail": "开启", "CacheSpread": "开启",
    "PleIo": "direct", "LargePages": "开启", "PleOn": "开启", "MtpOn": "开启",
    "DenseSame": "开启", "Host": "127.0.0.1", "Browser": "关闭", "ImageTokens": "1024",
    "Pack": "", "Native": "", "Ple": "", "Profile": "", "MtpDir": "", "Tokenizer": "",
    "Projector": "", "Reader": "", "PythonExe": "",
    "LoraOn": "关闭", "LoraPath": "", "LoraScale": "1",
}


def include(rel: Path) -> bool:
    parts = tuple(part.lower() for part in rel.parts)
    if rel.anchor or '..' in parts or ':' in str(rel):return False
    if 'tests' in parts and parts[:2] != ('bin', 'tests'):
        return False
    if any(p in ("__pycache__", "logs", ".venv", ".git") for p in parts):
        return False
    if rel.name.lower() in ("launcher_state.json", ".gitignore", ".env", "auth.json", "credentials.json", "opencode.json",
                            "manager.json", "request.json", "run.json", "run.glimmer.json", "run.shared-settings.json",
                            "run.glimmer.shared-settings.json"):
        return False
    if re.fullmatch(r'gfx[0-9a-f]+-mp\d+-rocblas-.*\.txt', rel.name, re.I):
        return False  # Hardware-local tuning must be generated on the receiving machine.
    if rel.suffix.lower() in (".pyc", ".log", ".tmp", ".new", ".gguf", ".safetensors", ".pack"):
        return False
    return True


def manifest_paths(engine, files):
    """Return only canonical, distinct paths from the engine import manifest."""
    seen = {'build.json'}
    for name in files:
        rel = Path(name)
        key = name.casefold()
        if (not rel.parts or rel.as_posix() != name or not include(Path(engine)/rel)
                or key in seen or any(p.endswith((' ', '.')) for p in rel.parts)):
            raise ValueError(f'{engine} manifest references an invalid or excluded release file: {name}')
        seen.add(key)
    return sorted(files)


def verify_glimmer_release(info):
    provenance = runpy.run_path(str(src/'glimmer_provenance.py'))
    if (info.get('repository') != 'Niko1221/Strata' or info.get('commit') != provenance['COMMIT']
            or info.get('patches') != provenance['release_patches'](prefix_pacing=True)):
        raise ValueError('Glimmer source or patch list does not match this release')
    bundles = info.get('hip_bundles', {})
    digest = info['files'].get('strata-glimmer.exe')
    if not digest or bundles.get('sha256') != digest or bundles.get('all_bundles_have_all_archs') is not True:
        raise ValueError('Glimmer bundle inspection does not match its executable')


def engine_overrides(engine=None, build_info=None):
    if (engine is None) != (build_info is None):
        raise ValueError("--engine and --engine-build-info must be provided together")
    if engine is None:
        return {}
    engine, build_info = Path(engine), Path(build_info)
    data = json.loads(build_info.read_text("utf-8"))
    expected = {"gfx1030", "gfx1031", "gfx1032"}
    if set(data.get("archs", [])) != expected:
        raise ValueError("release engine must include gfx1030, gfx1031 and gfx1032")
    actual = hashlib.sha256(engine.read_bytes()).hexdigest()
    if data.get("engine_build", {}).get("sha256") != actual:
        raise ValueError("release engine SHA256 does not match build metadata")
    return {"backend/bin/strata.exe": engine, "backend/bin/BUILD.json": build_info}


def verify_backends(glimmer_runtime=None):
    info=json.loads((backend/'bin/BUILD.json').read_text('utf8'))
    if not info.get('hybrid_mixed_experts'):
        raise ValueError('Release requires the paired Hybrid mixed-expert engine and packer')
    for name,digest in info['sha256'].items():
        path=backend/'bin'/name
        if not include(Path('bin')/name):raise ValueError('Strata manifest references excluded release file: '+name)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError('Strata hash mismatch: '+name)
    llama=json.loads((backend/'llama/BUILD.json').read_text('utf8'))
    if llama.get('backend')!='hip' or llama.get('hip_sdk')!='7.2':raise ValueError('Release requires llama.cpp HIP 7.2')
    for name in manifest_paths('llama', llama['files']):
        digest=llama['files'][name]
        if hashlib.sha256((backend/'llama'/name).read_bytes()).hexdigest()!=digest:raise ValueError('llama.cpp hash mismatch: '+name)
    glimmer_root=Path(glimmer_runtime) if glimmer_runtime is not None else backend/'glimmer'
    glimmer=json.loads((glimmer_root/'BUILD.json').read_text('utf8'))
    if (glimmer.get('backend')!='hip' or glimmer.get('hip_sdk')!='7.2'
            or set(glimmer.get('archs',[]))!={'gfx1030','gfx1031','gfx1032'}):
        raise ValueError('Release requires three-architecture Glimmer HIP 7.2')
    for name in manifest_paths('glimmer', glimmer['files']):
        digest=glimmer['files'][name]
        if hashlib.sha256((glimmer_root/name).read_bytes()).hexdigest()!=digest:raise ValueError('Glimmer hash mismatch: '+name)
    verify_glimmer_release(glimmer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, help="use a separately tested release engine")
    parser.add_argument("--engine-build-info", type=Path, help="matching BUILD.json with engine SHA256")
    parser.add_argument("--glimmer-runtime", type=Path, help="separately imported Glimmer runtime; never replaces backend/glimmer")
    parser.add_argument("--manager", type=Path, help="separately built portable manager EXE")
    args = parser.parse_args()
    try:
        overrides = engine_overrides(args.engine, args.engine_build_info)
        verify_backends(args.glimmer_runtime)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    manager=args.manager if args.manager is not None else exe
    if not manager.is_file():
        sys.exit("strata-hybrid.exe not found; run build.ps1 first")
    for need in ("bin/strata.exe", "runtime/python.exe", "terminal/serve/server.py", "terminal/data/draft_vocab.bin",
                 "terminal/tools/dflash2_pack.py", "launch.py", "lora_support.py", "llama_support.py", "llama/llama-server.exe", "glimmer_support.py", "glimmer/strata-glimmer.exe"):
        path=(args.glimmer_runtime/'strata-glimmer.exe' if need=='glimmer/strata-glimmer.exe' and args.glimmer_runtime is not None
              else backend/need)
        if not path.is_file():
            sys.exit(f"backend incomplete: missing {need}")
    dist.mkdir(exist_ok=True)
    out = dist / f"strata-hybrid-{VERSION}.zip"
    if out.exists():
        out.unlink()
    count = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, allowZip64=True, compresslevel=6) as z:
        def add(path: Path, arc: str):
            nonlocal count
            z.write(overrides.get(arc, path), arc)
            count += 1
        add(manager, "strata-hybrid.exe")
        for doc in DOCUMENTS:
            add(proj / doc, doc)
        add(proj / "README.md", "README.md")
        for p in (proj / 'licenses').rglob('*'):
            if p.is_file():add(p,p.relative_to(proj).as_posix())
        for p in (proj / "engine-patches").iterdir():
            if p.is_file() and p.suffix in (".patch", ".md", ".ps1", ".py"):
                add(p, "engine-patches/" + p.name)
        for p in src.iterdir():
            if p.is_file() and (p.suffix in ('.cs','.ico','.iss','.ps1','.py','.ts','.xaml')
                                or p.name in ('English.json','opencode.example.json')):
                add(p, "src/" + p.name)
        for p in (proj / "tests").iterdir():
            if p.is_file() and p.suffix in (".py", ".cs", ".ps1", ".cu", ".cuh", ".cpp"):
                add(p, "tests/" + p.name)
        z.writestr("backend/manager.json", json.dumps(DEFAULT_SETTINGS, ensure_ascii=False, indent=2))
        for item in BACKEND_ITEMS:
            path = backend/item
            if item == 'llama':
                files = json.loads((path/'BUILD.json').read_text('utf8'))['files']
                for required in ('llama-server.exe','ggml-hip.dll'):
                    if required not in files:sys.exit(f'llama.cpp manifest missing {required}')
                for name in ['BUILD.json', *manifest_paths(item, files)]:
                    add(path/name, 'backend/llama/'+name)
                continue
            if path.is_file():
                add(path, "backend/" + item)
                continue
            for root, dirs, files in os.walk(path):
                dirs[:] = [d for d in dirs if d not in ("__pycache__", "logs", ".venv")]
                for name in files:
                    p = Path(root) / name
                    rel = Path(item)/p.relative_to(path)
                    if not include(rel):
                        continue
                    add(p, "backend/" + rel.as_posix())
    size = out.stat().st_size / 1024 / 1024
    print(f"{out}  {size:.1f} MiB  {count} files")
    # An overlay for either package. Only include files in the verified manifest;
    # an installed runtime may also contain local tokenizer or server state.
    glimmer = args.glimmer_runtime or backend/'glimmer'
    files = json.loads((glimmer/'BUILD.json').read_text('utf8'))['files']
    for required in ('strata-glimmer.exe','terminal/serve/server.py','LICENSE','amdhip64_7.dll'):
        if required not in files:sys.exit(f'Glimmer manifest missing {required}')
    addon = dist/f'strata-glimmer-{VERSION}.zip'
    with zipfile.ZipFile(addon, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.write(backend/'glimmer_support.py','backend/glimmer_support.py')
        for name in ['BUILD.json', *manifest_paths('glimmer', files)]:
            z.write(glimmer/name, 'backend/glimmer/'+name)
    print(f'{addon}  {addon.stat().st_size/1024/1024:.1f} MiB  {len(files)+2} files')


if __name__ == "__main__":
    main()
