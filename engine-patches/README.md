# Native mixed-expert patch

For the independent Glimmer HIP 7.2 backend, use `build-glimmer-hip72.ps1` against unmodified Niko1221/Strata `233fe3b3d56092434d36943ce7128b102cda3534`; do **not** apply `0001-native-mixed-experts.patch`. See `../THREE-ENGINES.md` for integration and untested real-model boundaries.

Apply `0001-native-mixed-experts.patch` to Kickskii/Strata-gfx1031-fork `v0.1.96-rdna2-hotfix` (`42e8b41280aafc6976f1218a01303176905640b5`). Older measurements in `MIXED-QUANT.md` refer to Hybrid 1.4.1; see `../RELEASE-NOTES.md` for current validation.

Hybrid now writes v7 for independent gate/up types. Upstream reserves v6 for Q4S; the reader recognizes legacy Hybrid v6 only by its explicit `layer g_type u_type d_type` header. Homogeneous packs retain v3/v4. The prebuilt upstream engine and packer lack these Hybrid extensions.

Design reference: simplexai-labs/PolyStrata's `Layer::u_type/u_bytes/u_stride` and split expert projection dispatch (MIT). The adaptation is scoped to the existing Kickskii HIP engine. See `../MIXED-QUANT.md` for measured validation, build settings and limitations.

After applying the patch, run `build-rdna2.ps1 -SourceDir <engine-checkout> -BuildDir <output>` from an x64 MSVC developer shell. Requires CMake, Ninja, HIP SDK 7.2, MSVC 14.44 and Windows SDK. The script targets all three RDNA2 architectures. It does not change your installed backend.

To stage a matched pair, append `--mixed-engine <output>/strata.exe --patched-source <engine-checkout>` to the `src/import_rdna2.py` command in the project README. Use a clean output directory. The importer checks the source revision, reverse patch and GPU bundles, copies the patched packer, and records build hashes. Supply the binary built from that exact checkout; these checks cannot establish binary provenance.

Run `python check-fatbins.py <output>/strata.exe` to verify that **every** embedded uncompressed HIP bundle includes AMDGPU ELF code objects for all three architectures, rather than relying only on build flags or strings in the EXE. This is a packaging check, not hardware validation.

## llama.cpp / HIP SDK 7.2

Use the same x64 MSVC 14.44 developer shell, CMake, Ninja and HIP SDK 7.2. The source is unmodified `ggml-org/llama.cpp@fb89eb95f8936e56d5ca22241a37f5cb1075dadb` (`b13791`).

```powershell
.\build-llama-hip72.ps1 -SourceDir <llama-source> -BuildDir <llama-build>
```

This builds a dynamic `ggml-hip.dll` for gfx1030/gfx1031/gfx1032. As in upstream's split release builds, the server, WebUI and portable CPU variants come from the **same b13791** official CPU archive; GPU execution uses our HIP 7.2 plugin, not Vulkan. `src/import_llama.py` checks the archive hash and every uncompressed HIP bundle, adds isolated HIP SDK 7.2 DLLs and their licenses, and records per-file hashes. Supply the DLL produced by this exact source/build; bundle checks alone do not prove provenance.

The llama.cpp wrapper sets local runtime paths and disables HIP graphs conservatively on Windows WDDM. It never loads Strata's TheRock DLLs. The Strata engine is also compiled with HIP SDK 7.2, but retains the hotfix release's own TheRock/rocBLAS distribution.
