"""Validate pinned Glimmer source with explicitly selected, exact candidate patches."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

COMMIT = '233fe3b3d56092434d36943ce7128b102cda3534'
COMPAT = 'engine/src/glimmer/hip/glimmer_hip_compat.hpp'
PATCH = Path(__file__).resolve().parents[1]/'engine-patches/0002-glimmer-wave32-reduction.patch'
ENGINE = 'engine/src/glimmer/hip/glimmer_hip_engine.cu'
RESERVE_PATCH = Path(__file__).resolve().parents[1]/'engine-patches/0003-glimmer-wddm-repack-reserve.patch'


def validate_source(source, wave32_repair=False, repack_reserve_repair=False):
    if repack_reserve_repair and not wave32_repair:
        raise ValueError('--repack-reserve-repair requires --wave32-repair')
    source = Path(source).resolve()
    git = ['git', '-C', str(source)]
    env = dict(os.environ, GIT_OPTIONAL_LOCKS='0')
    if subprocess.check_output(git+['rev-parse', 'HEAD'], text=True, env=env).strip() != COMMIT:
        raise ValueError('Unexpected Glimmer source revision')
    dirty = subprocess.check_output(git+['status', '--porcelain', '--untracked-files=all', '--', 'engine', 'terminal'], text=True, env=env)
    if not wave32_repair:
        if dirty.strip():raise ValueError('Glimmer source must be unmodified (or opt in to --wave32-repair)')
        return []
    changed = subprocess.check_output(git+['diff', 'HEAD', '--name-only', '--', 'engine', 'terminal'], text=True, env=env).splitlines()
    staged = subprocess.check_output(git+['diff', '--cached', 'HEAD', '--name-only', '--', 'engine', 'terminal'], text=True, env=env).splitlines()
    untracked = subprocess.check_output(git+['ls-files', '--others', '--exclude-standard', '--', 'engine', 'terminal'], text=True, env=env)
    paths = [COMPAT, ENGINE] if repack_reserve_repair else [COMPAT]
    patches = [PATCH, RESERVE_PATCH] if repack_reserve_repair else [PATCH]
    if sorted(changed) != sorted(paths) or any(name not in paths for name in staged) or untracked.strip():
        raise ValueError('Expected only the exact selected Glimmer repairs; unrelated source changes are not allowed')
    originals = {path:subprocess.check_output(git+['show', 'HEAD:'+path], env=env) for path in paths}
    # Reconstruct the expected file away from the caller's checkout and Git index.
    temp_root = Path(tempfile.gettempdir())/'opencode'
    with tempfile.TemporaryDirectory(prefix='glimmer-source-check-', dir=temp_root if temp_root.is_dir() else None) as temp:
        for path, original in originals.items():
            expected = Path(temp)/path
            expected.parent.mkdir(parents=True, exist_ok=True)
            expected.write_bytes(original)
        for patch in patches:
            subprocess.run(['git', '-C', temp, 'apply', '-'], input=patch.read_bytes().replace(b'\r\n', b'\n'),
                           check=True, capture_output=True)
        for path in paths:
            expected = (Path(temp)/path).read_bytes().replace(b'\r\n', b'\n')
            if (source/path).read_bytes().replace(b'\r\n', b'\n') != expected:
                raise ValueError('Glimmer source does not match the exact selected repairs')
            if path in staged:
                indexed = subprocess.check_output(git+['show', ':'+path], env=env).replace(b'\r\n', b'\n')
                if indexed not in (originals[path].replace(b'\r\n', b'\n'), expected):
                    raise ValueError('Unrelated staged content in a selected Glimmer repair file')
    return [dict(name=patch.name, sha256=hashlib.sha256(patch.read_bytes()).hexdigest()) for patch in patches]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--wave32-repair', action='store_true')
    parser.add_argument('--repack-reserve-repair', action='store_true')
    args = parser.parse_args()
    validate_source(args.source, args.wave32_repair, args.repack_reserve_repair)
    print('Glimmer source provenance check passed')
