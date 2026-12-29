"""Combine official b13791 CPU/server binaries with a matched HIP 7.2 plugin."""
import argparse
import hashlib
import json
import runpy
from pathlib import Path
import shutil
import tempfile
import zipfile

TAG = 'b13791'
SHA256 = '6a8ebb9ff26303a1d1516026c5b41f7d6db43658968a5edc743eacb748d2baf4'


def stage(archive, target, plugin, hip):
    if target.exists():
        raise FileExistsError(target)
    with archive.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest() != SHA256:
            raise ValueError('Unexpected llama.cpp archive SHA256')
        with tempfile.TemporaryDirectory(dir=target.parent) as temp:
            root=Path(temp)/'llama';root.mkdir()
            with zipfile.ZipFile(stream) as z:
                z.extractall(root)
            project=Path(__file__).resolve().parents[1]
            check=runpy.run_path(str(project/'engine-patches/check-fatbins.py'))['inspect']
            bundles=check(plugin,['gfx1030','gfx1031','gfx1032'])
            shutil.copy2(plugin,root/'ggml-hip.dll')
            for name in ('amdhip64_7.dll','amd_comgr0702.dll','amd_comgr_3.dll','hipblas.dll','hipblaslt.dll','rocblas.dll'):
                shutil.copy2(hip/'bin'/name,root/name)
            for component in ('rocblas','hipblaslt'):
                shutil.copytree(hip/'bin'/component,root/component)
                shutil.copytree(hip/'share/doc'/component,root/'licenses'/component)
            shutil.copytree(hip/'share/doc/hipblas',root/'licenses/hipblas')
            shutil.copytree(project/'licenses/hip-7.2',root/'licenses/hip-7.2')
            shutil.copy2(project/'licenses/llama.cpp-MIT.txt',root/'LICENSE')
            # Match the MSVC runtime already redistributed with the Strata bundle.
            for name in ('msvcp140.dll','msvcp140_atomic_wait.dll','vcruntime140.dll','vcruntime140_1.dll'):
                shutil.copy2(project/'backend/bin'/name,root/name)
            info=dict(repository='ggml-org/llama.cpp',tag=TAG,commit='fb89eb95f8936e56d5ca22241a37f5cb1075dadb',
                      backend='hip',hip_sdk='7.2',hip_plugin=bundles,archive_sha256=SHA256,
                      files={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()})
            (root/'BUILD.json').write_text(json.dumps(info,indent=2),'utf8')
            root.rename(target)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('--target',type=Path,default=Path(__file__).resolve().parents[1]/'backend/llama')
    parser.add_argument('--hip-plugin',type=Path,required=True,help='ggml-hip.dll built from b13791 with HIP SDK 7.2')
    parser.add_argument('--hip-root',type=Path,default=Path('C:/Program Files/AMD/ROCm/7.2'))
    args=parser.parse_args()
    stage(args.archive,args.target,args.hip_plugin,args.hip_root)
