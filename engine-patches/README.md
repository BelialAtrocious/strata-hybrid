# Native mixed-expert patch

Apply `0001-native-mixed-experts.patch` to Kickskii/Strata-gfx1031-fork commit `273191b5b308d97cb22b4b5d3c736329fe7fe9fb`.

Adds versioned v6 expert tables, independent up projection type/row geometry, raw GGUF role copying, CPU/GPU dispatch and mixed prompt dequantization. Homogeneous packs keep their existing v3/v4 encoding and fast paths. Tests and refusals are included in the patch.

Design reference: simplexai-labs/PolyStrata's `Layer::u_type/u_bytes/u_stride` and split expert projection dispatch (MIT). The adaptation is scoped to the existing Kickskii HIP engine. See `../MIXED-QUANT.md` for measured validation, build settings and limitations.

After applying the patch, run `build-rdna2.ps1 -SourceDir <engine-checkout> -BuildDir <output>` from an x64 MSVC developer shell. Requires CMake, Ninja, HIP SDK 7.2, MSVC 14.44 and Windows SDK. The script builds all three RDNA2 architectures; only gfx1030 has been tested locally on hardware. It does not change your installed backend.

Run `python check-fatbins.py <output>/strata.exe` to verify that **every** embedded uncompressed HIP bundle includes AMDGPU ELF code objects for all three architectures, rather than relying only on build flags or strings in the EXE. This is a packaging check, not hardware validation.
