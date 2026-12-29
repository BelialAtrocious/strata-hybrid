"""Stage a clean, model-free backend from the pinned release and Hybrid runtime."""
import argparse
import hashlib
import json
import runpy
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from release import DEFAULT_SETTINGS, proj

SHA256 = 'cd710d726bdd5b612983f575e932605b948bbd97a0015123878d16f838f1ecb4'
PREFIX = 'strata-0.1.96-rdna2-hotfix-windows-x64-hip'


def install_mixed(root, engine, source):
    patches = proj / 'engine-patches'
    patch = patches / '0001-native-mixed-experts.patch'
    pin = '42e8b41280aafc6976f1218a01303176905640b5'
    git = ['git', '-C', str(source)]
    if subprocess.check_output(git + ['rev-parse', 'HEAD'], text=True).strip() != pin:
        raise ValueError('Expected v0.1.96-rdna2-hotfix source')
    subprocess.run(git + ['apply', '--reverse', '--check', str(patch)], check=True)
    info = root / 'bin/BUILD.json'
    data = json.loads(info.read_text('utf8'))
    result = runpy.run_path(str(patches / 'check-fatbins.py'))['inspect'](engine, data['archs'])
    if result['sha256'] == data['sha256']['strata.exe']:
        raise ValueError('The upstream binary does not include the Hybrid patch')
    result.update(commit=pin, patch_sha256=hashlib.sha256(patch.read_bytes()).hexdigest())
    data.update(source='strata-hybrid', engine_build=result, hybrid_mixed_experts=True)
    data['sha256']['strata.exe'] = result['sha256']
    shutil.copy2(engine, root / 'bin/strata.exe')
    shutil.copy2(source / 'terminal/tools/iq_pack.py', root / 'terminal/tools/iq_pack.py')
    info.write_text(json.dumps(data, indent=2), 'utf8')


def stage(archive, previous, target, engine=None, source=None):
    if (engine is None) != (source is None):
        raise ValueError('Supply both --mixed-engine and --patched-source')
    if target.exists() or target.is_junction() or target.is_symlink():
        raise FileExistsError(target)
    with archive.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != SHA256:
            raise ValueError('Unexpected RDNA2 release SHA256')
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            with zipfile.ZipFile(stream) as z:
                z.extractall(tmp)
            root = Path(tmp) / PREFIX
            if engine:
                install_mixed(root, engine, source)
            for item in ('Kickskii.json', 'expert-profile-40x256.bin'):
                shutil.copy2(previous / item, root / item)
            shutil.copytree(previous / 'runtime', root / 'runtime',
                            ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.log'))
            for item in ('launch.py', 'lora_support.py', 'llama_support.py'):
                shutil.copy2(proj / 'src' / item, root / item)
            (root / 'manager.json').write_text(json.dumps(DEFAULT_SETTINGS, ensure_ascii=False, indent=2), 'utf8')
            root.rename(target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('previous', type=Path, help='backend from a clean Hybrid 1.4.1 installation')
    parser.add_argument('--target', type=Path, default=proj / 'backend')
    parser.add_argument('--mixed-engine', type=Path, help='strata.exe built from --patched-source')
    parser.add_argument('--patched-source', type=Path, help='patched v0.1.96-rdna2 Git checkout')
    args = parser.parse_args()
    stage(args.archive, args.previous, args.target, args.mixed_engine, args.patched_source)
