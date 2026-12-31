"""Stage a pinned, independently built Glimmer HIP runtime without changing Qwen Strata."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import sys
import tempfile

if __name__ == '__main__':
    # The embedded runtime in isolated mode omits this script's directory.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from glimmer_provenance import COMMIT, validate_source


def stage(source, binary, hip, target, wave32_repair=False, repack_reserve_repair=False, prompt_gemm=False,
          prompt_int8=False, prompt_dot2=False, q8_decode=False, sampled_decode=False, prefix_pacing=False):
    if target.exists():raise FileExistsError(target)
    patches = validate_source(source, wave32_repair, repack_reserve_repair, prompt_gemm, prompt_int8, prompt_dot2, q8_decode, sampled_decode, prefix_pacing)
    project = Path(__file__).resolve().parents[1]
    inspect = runpy.run_path(str(project/'engine-patches/check-fatbins.py'))['inspect']
    archs = ['gfx1030', 'gfx1031', 'gfx1032']
    bundles = inspect(binary, archs)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        out = Path(temp)/'glimmer';out.mkdir()
        shutil.copy2(binary, out/'strata-glimmer.exe')
        for name in ('amdhip64_7.dll', 'amd_comgr0702.dll', 'amd_comgr_3.dll'):
            shutil.copy2(hip/'bin'/name, out/name)
        for name in ('msvcp140.dll', 'msvcp140_atomic_wait.dll', 'vcruntime140.dll', 'vcruntime140_1.dll'):
            shutil.copy2(project/'backend/bin'/name, out/name)
        shutil.copytree(source/'terminal', out/'terminal', ignore=shutil.ignore_patterns(
            '.git', '.gitignore', '.venv', '__pycache__', 'tests', 'test_*', 'conftest.py', 'bench', 'logs', '*.pyc', '*.log',
            '*.gguf', '*.safetensors', '*.bin', 'gfx*-rocblas-*.txt'))
        shutil.copy2(source/'LICENSE', out/'LICENSE')
        shutil.copytree(source/'notices', out/'notices')
        shutil.copytree(project/'licenses/hip-7.2', out/'licenses/hip-7.2')
        info = dict(repository='Niko1221/Strata', commit=COMMIT, backend='hip', hip_sdk='7.2', archs=archs,
                    hip_bundles=bundles, qwen_patches=False, patches=patches,
                    files={p.relative_to(out).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in out.rglob('*') if p.is_file()})
        (out/'BUILD.json').write_text(json.dumps(info, indent=2), 'utf8')
        out.rename(target)
    print('Staged Glimmer HIP 7.2:', target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--hip-root', type=Path, default=Path('C:/Program Files/AMD/ROCm/7.2'))
    parser.add_argument('--target', type=Path, default=Path(__file__).resolve().parents[1]/'backend/glimmer')
    parser.add_argument('--wave32-repair', action='store_true', help='Accept only the exact candidate Wave32 source repair')
    parser.add_argument('--repack-reserve-repair', action='store_true', help='Also require the exact WDDM repack reserve candidate (requires --wave32-repair)')
    parser.add_argument('--prompt-gemm', action='store_true')
    parser.add_argument('--prompt-int8', action='store_true')
    parser.add_argument('--prompt-dot2', action='store_true')
    parser.add_argument('--q8-decode', action='store_true')
    parser.add_argument('--sampled-decode', action='store_true')
    parser.add_argument('--prefix-pacing', action='store_true')
    args = parser.parse_args()
    stage(args.source, args.binary, args.hip_root, args.target, args.wave32_repair, args.repack_reserve_repair,
          args.prompt_gemm, args.prompt_int8, args.prompt_dot2, args.q8_decode, args.sampled_decode, args.prefix_pacing)
