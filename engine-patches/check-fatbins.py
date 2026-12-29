"""Check every embedded HIP bundle for the requested RDNA2 code objects."""
import argparse
import hashlib
import json
from pathlib import Path
import struct


def inspect(path, expected):
    data = Path(path).read_bytes()
    magic = b"__CLANG_OFFLOAD_BUNDLE__"
    start, bundles = 0, 0
    while True:
        start = data.find(magic, start)
        if start < 0:
            break
        pos = start + len(magic)
        count, = struct.unpack_from("<Q", data, pos)
        if not 0 < count <= 16:
            raise ValueError("invalid HIP bundle entry count")
        pos += 8
        found = set()
        for _ in range(count):
            offset, size, length = struct.unpack_from("<QQQ", data, pos)
            pos += 24
            if not 0 < length < 256 or pos + length > len(data):
                raise ValueError("invalid HIP target ID")
            target = data[pos:pos + length].decode("ascii")
            pos += length
            if start + offset + size > len(data):
                raise ValueError("HIP code object extends beyond executable")
            if target.startswith(("hipv4-amdgcn-amd-amdhsa--", "hip-amdgcn-amd-amdhsa--")):
                if size < 20 or data[start + offset:start + offset + 4] != b"\x7fELF":
                    raise ValueError("HIP device image is not an ELF code object")
                machine, = struct.unpack_from("<H", data, start + offset + 18)
                if machine != 224:  # EM_AMDGPU
                    raise ValueError("device code object is not AMDGPU")
                found.add(target.split("--", 1)[1].split(":", 1)[0])
        if found != set(expected):
            raise ValueError(f"bundle {bundles}: expected {sorted(expected)}, found {sorted(found)}")
        bundles += 1
        start += len(magic)
    if not bundles:
        raise ValueError("no uncompressed HIP bundles found")
    return {"file": Path(path).name, "sha256": hashlib.sha256(data).hexdigest(),
            "archs": sorted(expected), "hip_bundles": bundles,
            "all_bundles_have_all_archs": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("--arch", action="append", dest="archs")
    args = parser.parse_args()
    print(json.dumps(inspect(args.engine, args.archs or ["gfx1030", "gfx1031", "gfx1032"]), indent=2))
