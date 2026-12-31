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
PROMPT_PATCH = PATCH.with_name('0004-glimmer-rdna2-prompt-gemm.patch')
INT8_PATCH = PATCH.with_name('0005-glimmer-rdna2-int8.patch')
INT8_HEADER = 'engine/src/glimmer/hip/glimmer_rdna2_i8.cuh'
DOT2_PATCH = PATCH.with_name('0006-glimmer-rdna2-prompt-dot2.patch')
DOT2_HEADER = 'engine/src/glimmer/hip/glimmer_hip_prompt_attn_rdna2.cuh'
DECODE_PATCH = PATCH.with_name('0007-glimmer-rdna2-q8-decode.patch')
DECODE_KERNELS = 'engine/src/glimmer/hip/glimmer_hip_kernels.cuh'
DECODE_QUANT = 'engine/src/glimmer/hip/glimmer_hip_quant.cu'
SAMPLED_PATCH = PATCH.with_name('0008-glimmer-rdna2-sampled-decode.patch')
EMBED_HEADER = 'engine/src/glimmer/hip/glimmer_hip_embed.cuh'


PREFIX_PATCH = PATCH.with_name('0009-glimmer-hip-prefix-pacing.patch')
GLIMMER_MAIN = 'engine/src/glimmer/glimmer_main.cpp'
PREFIX_HEADER = 'engine/src/glimmer/hip/glimmer_hip_prefix.hpp'
PACING_HEADER = 'engine/src/glimmer/hip/glimmer_hip_pacing.hpp'


def release_patches(prefix_pacing=False):
    """Ordered, byte-exact patch list expected by this preview's launcher."""
    patches = [PATCH, RESERVE_PATCH, PROMPT_PATCH, INT8_PATCH, DOT2_PATCH, DECODE_PATCH, SAMPLED_PATCH]
    if prefix_pacing:patches.append(PREFIX_PATCH)
    return [dict(name=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in patches]


def validate_source(source, wave32_repair=False, repack_reserve_repair=False, prompt_gemm=False,
                    prompt_int8=False, prompt_dot2=False, q8_decode=False, sampled_decode=False, prefix_pacing=False):
    if prefix_pacing and not sampled_decode:
        raise ValueError('--prefix-pacing requires --sampled-decode')
    if sampled_decode and not q8_decode:
        raise ValueError('--sampled-decode requires --q8-decode')
    if q8_decode and not prompt_dot2:
        raise ValueError('--q8-decode requires --prompt-dot2')
    if prompt_dot2 and not prompt_int8:
        raise ValueError('--prompt-dot2 requires --prompt-int8')
    if prompt_int8 and not prompt_gemm:
        raise ValueError('--prompt-int8 requires --prompt-gemm')
    if prompt_gemm and not repack_reserve_repair:
        raise ValueError('--prompt-gemm requires --repack-reserve-repair')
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
    if prompt_gemm:
        paths.append('engine/src/glimmer/hip/glimmer_hip_wmma.cuh')
        patches.append(PROMPT_PATCH)
    if prompt_int8:
        paths.append(INT8_HEADER)
        patches.append(INT8_PATCH)
    if prompt_dot2:
        paths.append(DOT2_HEADER)
        patches.append(DOT2_PATCH)
    if q8_decode:
        paths.extend([DECODE_KERNELS, DECODE_QUANT])
        patches.append(DECODE_PATCH)
    if sampled_decode:
        paths.append(EMBED_HEADER)
        patches.append(SAMPLED_PATCH)
    if prefix_pacing:
        paths.extend([GLIMMER_MAIN, PREFIX_HEADER, PACING_HEADER])
        patches.append(PREFIX_PATCH)
    # A new header may be staged, or still untracked after `git apply`.
    new_headers = {INT8_HEADER, EMBED_HEADER, PREFIX_HEADER, PACING_HEADER}
    extra = untracked.splitlines()
    if (sorted(changed + extra) != sorted(paths) or any(name not in paths for name in staged)
            or any(name not in new_headers for name in extra)):
        raise ValueError('Expected only the exact selected Glimmer repairs; unrelated source changes are not allowed')
    originals = {path:subprocess.check_output(git+['show', 'HEAD:'+path], env=env) for path in paths if path not in new_headers}
    # Reconstruct the expected file away from the caller's checkout and Git index.
    temp_root = Path(tempfile.gettempdir())/'opencode'
    with tempfile.TemporaryDirectory(prefix='glimmer-source-check-', dir=temp_root if temp_root.is_dir() else None) as temp:
        for path, original in originals.items():
            expected = Path(temp)/path
            expected.parent.mkdir(parents=True, exist_ok=True)
            # Some pinned upstream blobs have CRLF in Git itself. Apply patches
            # to LF copies regardless of the developer's global core.autocrlf.
            expected.write_bytes(original.replace(b'\r\n', b'\n'))
        for patch in patches:
            subprocess.run(['git', '-C', temp, '-c', 'core.autocrlf=false', 'apply', '-'],
                           input=patch.read_bytes().replace(b'\r\n', b'\n'),
                           check=True, capture_output=True)
        for path in paths:
            expected = (Path(temp)/path).read_bytes().replace(b'\r\n', b'\n')
            if (source/path).is_symlink() or (source/path).read_bytes().replace(b'\r\n', b'\n') != expected:
                raise ValueError('Glimmer source does not match the exact selected repairs')
            if path in staged:
                indexed = subprocess.check_output(git+['show', ':'+path], env=env).replace(b'\r\n', b'\n')
                if indexed != expected and (path not in originals or indexed != originals[path].replace(b'\r\n', b'\n')):
                    raise ValueError('Unrelated staged content in a selected Glimmer repair file')
    return [dict(name=patch.name, sha256=hashlib.sha256(patch.read_bytes()).hexdigest()) for patch in patches]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--wave32-repair', action='store_true')
    parser.add_argument('--repack-reserve-repair', action='store_true')
    parser.add_argument('--prompt-gemm', action='store_true')
    parser.add_argument('--prompt-int8', action='store_true')
    parser.add_argument('--prompt-dot2', action='store_true')
    parser.add_argument('--q8-decode', action='store_true')
    parser.add_argument('--sampled-decode', action='store_true')
    parser.add_argument('--prefix-pacing', action='store_true')
    args = parser.parse_args()
    validate_source(**vars(args))
    print('Glimmer source provenance check passed')
