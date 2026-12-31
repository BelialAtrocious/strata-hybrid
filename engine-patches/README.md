# RDNA2 engine builds and patches

For the independent Glimmer HIP 7.2 backend, use `build-glimmer-hip72.ps1` against pinned Niko1221/Strata `233fe3b3d56092434d36943ce7128b102cda3534`; default builds require unmodified source. The opt-in candidate repair is described below. Do **not** apply `0001-native-mixed-experts.patch`. See `../THREE-ENGINES.md` for integration and untested real-model boundaries.

### Reproduce the optional Glimmer add-on (preview.4)

Run in an x64 MSVC developer shell from this repository's root. Install Git, Python, CMake, Ninja and HIP SDK 7.2 first. Use a separate, clean checkout of the upstream project. Keep build and import directories outside it. The example expects `..\Strata` to be that checkout; it leaves the current manager and all three installed engines in place.

```powershell
$up = (Resolve-Path ..\Strata).Path
$build = Join-Path (Split-Path $up) 'build-glimmer-preview4'
$stage = Join-Path (Split-Path $up) 'stage-glimmer-preview4'
if ((git -C $up status --porcelain) -or $LASTEXITCODE) { throw 'Use a clean Strata checkout' }
git -C $up checkout --detach 233fe3b3d56092434d36943ce7128b102cda3534
if ($LASTEXITCODE) { throw 'Pinned revision unavailable' }
foreach ($n in 2..9) {
    $patch = Get-Item ('.\engine-patches\{0:d4}-glimmer-*.patch' -f $n) -ErrorAction Stop
    # The pinned tree contains a mix of CRLF and LF blobs.
    git -C $up -c core.autocrlf=true apply --whitespace=error $patch.FullName
    if ($LASTEXITCODE) { throw "Cannot apply $patch" }
}
.\engine-patches\build-glimmer-hip72.ps1 -SourceDir $up -BuildDir $build `
    -Wave32Repair -RepackReserveRepair -PromptGemm -PromptInt8 -PromptDot2 -Q8Decode -SampledDecode -PrefixPacing
python -I -X utf8 .\src\import_glimmer.py --source $up --binary "$build\strata-glimmer.exe" --target $stage `
    --wave32-repair --repack-reserve-repair --prompt-gemm --prompt-int8 --prompt-dot2 --q8-decode --sampled-decode --prefix-pacing
if ($LASTEXITCODE) { throw 'Glimmer import failed' }
```

The switches check the selected patches, in order, against the pinned files. The importer requires a new destination, inspects the HIP bundles, copies the matching terminal and runtime, and writes `BUILD.json`. For a release, `src/release.py` checks the ordered patch hashes, architecture list, executable digest and runtime file hashes. Keep the build log with the artifacts; manifest checks alone cannot prove how a binary was built.

**HIP prefix cache and pacing (0009).** The preview.4 packager requires the full chain through 0009. The build runs `tests/glimmer_hip_prefix_probe.cpp` on the CPU. Use the matching manager, launcher and add-on. The preview.3 add-on ends at 0008 and cannot restore these snapshots or use adaptive pacing. The preview.4 `dot2-1536` profile requires external drafting off. Native suffix prediction defaults to `auto`.

- For `dot2-1536` on one Windows RX 6800, `GlimmerLongPrefillDuty=auto` reads the MSI Afterburner hotspot from 513 uncached text tokens onward. Invalid or stale telemetry selects 30% for the remainder of the prompt. This controls prefill waits only. Keep monitoring the card. Fixed settings retain the 8192-token threshold.
- `GlimmerSlotCache=2048` gives the process a 2 GiB host-memory budget for text snapshots. It requires static Q8 global and sliding-window KV, one GPU, one slot, no CPU FFN or draft model, and context up to 131072. Insufficient usable host RAM can reduce or disable the cache. Check `[prefix]` in the log. A zero budget disables these extra snapshots. Same-process live prefix reuse is independent.
- With a fresh server, run `backend\runtime\python.exe -I -X utf8 tests\run_glimmer_prefix.py --switch` for a synthetic ~16K repeat and conversation switch. Add `--long` for the 126403-token native case. For a fresh llama.cpp comparison omit `--switch`. Compare request hashes; chat templates can produce different token counts. First-token timing includes reasoning. The script checks the two facts in the answer and requires exactly one new token on an unchanged native replay.

- `0002` and `0003` repair the Wave32 reduction and protect WDDM headroom. `0004` and `0005` enable optional prompt matrix multiplication, including the upstream INT8 implementation credited in [THIRD-PARTY.md](../THIRD-PARTY.md).
- `0006` separates Q8 prompt attention from the old, incorrect split decode. `0007` adds FP32 Wave32 decode. `0008` extends it to 1–4 queries, specializes small IQ/K projections, fuses the attention merge, gate and Q8_1 quantization where supported, and limits top-k sorting. Under `dot2-1536`, the CPU sampler can verify one proposed suffix token per round. The second draw requires a matching first sample and room to continue. Drafting, penalties and ZE use their existing paths.
- The old tiled prompt projection produced non-finite values in a narrow Q4_K stress case (K=6656, N=64, T=1536). `0008` routes Q4_K projections with fewer than 256 output rows through independent dot products. The test model has Q4_K output widths of 4096 and 6656. The probe covers both the small test widths and these model widths, with poisoned buffers and a nonblocking stream for repeat checks.
- On eligible single-GPU systems the engine can reuse scratch buffers and losslessly pack BF16 input embeddings on the device. If HIP or WDDM reports insufficient room it retains the host table. Check for `device BF16 embeddings` in the engine log. `gpu_emb=1` alone can also describe mapped host memory.
- For more than 8,192 uncached text tokens the launcher's `dot2-1536` profile sets `GLIMMER_LONG_PREFILL_DUTY=30` by default. On the single-GPU, non-paged path without CPU FFN or drafting, chunks larger than 64 tokens pause every two layers. Short chunks and other modes fall back to pauses between chunks. Host waits stay outside decode graph capture. This reduces sustained load and delays the first token; monitor temperatures separately.

**Numerical checks.** Build each probe separately with `tests/build_glimmer_quant_probe.ps1 -SourceDir $up -BuildDir $build -Output <unique.exe>` and the switches below. Put the matching HIP runtime on the process PATH. For the two projection probes set `$env:GLIMMER_PROMPT_DOT2='1'` in a test shell. Run probes sequentially. The hardware measurements cover gfx1030 only.

| Extra build flags | Arguments to the resulting EXE | Coverage on RX 6800 |
|---|---|---|
| none | `<model.gguf>` and separately `<model.gguf> --mixed-graphs` | 13 formats; 400 GEMV and 20 tile checks; 2,648 mixed cases, each replayed twice |
| `-PromptInt8` | `<model.gguf>` | 272 prompt projection comparisons, including T=1536, plus 40 bitwise Q4_K repeat checks |
| `-AttentionOnly -PromptDot2` | `--prefill` | 62 cases with explicit FP16 rounding in the reference; maximum relative RMSE 3.73×10⁻⁵ or less |
| `-AttentionOnly -Q8Decode` | `--graphs` | 3,600 FP32 attention comparisons, including sliding windows and wraparound; maximum relative RMSE below 10⁻⁶ |
| `-EmbeddingOnly` | `<model.gguf>` | All 65,536 BF16 bit patterns, an exceptional-exponent mix, and the 1,344,831,488-value input table; 21 exact normalized gather comparisons |

`python tests/glimmer_sample_probe.py --source $up --compiler 'C:\Program Files\AMD\ROCm\7.2\bin\clang++.exe'` compares 3,024 samples and RNG states to the pinned source, plus 64 proposal, rejection and end-token cases. For end-to-end tests see [THREE-ENGINES.md](../THREE-ENGINES.md). The older measurements below refer to earlier builds.

### Candidate native Glimmer numerical repair (preview.2 portable)

`0002-glimmer-wave32-reduction.patch` is exclusively for that pinned **Niko1221/Strata** checkout. It replaces the raw DPP/permlanex16 sum with HIP's Wave32 shuffle reduction. On HIP 7.2/gfx1030 the original gives wrong lane-0-only results, corrupting both small-N K-split GEMV dispatches; the exact compiler/ISA mechanism is not established. Do not apply this patch to Kickskii or llama.cpp. Build/import defaults still require unmodified source. Explicit `-Wave32Repair` / `--wave32-repair` accepts only this exact repair, rejecting unrelated tracked/untracked engine/terminal changes. It reconstructs the expected file in temporary storage without changing the source checkout or its index. No installed binary or release is replaced by these diagnostics.

Diagnostic workflow in a separate checkout/build, from the configured MSVC/Windows SDK shell:

1. Apply `git apply <project>/engine-patches/0002-glimmer-wave32-reduction.patch` to the pinned checkout; preserve the original binary and object for comparison.
2. Build with `build-glimmer-hip72.ps1 -SourceDir <checkout> -BuildDir <separate-output> -Wave32Repair -Python <python.exe>`. This validates source provenance before compiling, targets all three architectures, and runs protocol tests. The flag does not apply the patch for you.
3. Build `../tests/build_glimmer_quant_probe.ps1 -SourceDir <checkout> -BuildDir <build> -Output <probe.exe> -ReductionOnly` and run the probe. It tests lane-0-only and all-lane consumption against CPU sums; it needs no model. The unpatched implementation fails six cases; the patched one passes.
4. Build the probe again without `-ReductionOnly`, using a different output filename, and run `<probe.exe> <original-model.gguf>`. This reads only weight slices and tests supported on-disk/repacked formats, tiles, N=32/512/1024/2048/8192, and T=1/2/4/15. It never modifies the GGUF. `--health-only` runs allocation/memset/sync only, not numerical validation. Optional `--benchmark` adds bounded 64-round HIP-event timing at N=8192/T=1; run it without another GPU workload.
5. For model-free q8 attention isolation, build with `-AttentionOnly` (not together with `-ReductionOnly`) to another output filename. Run without arguments for eager execution; `--graphs` additionally captures/replays the same kernels across changing device positions and query contents, with two graph launches per case and re-poisoned scratch. Current coverage includes non-split and split-count 1/8/32/64, query counts 1/2/4/8/16, linear/ring layouts and boundary positions, always compared against CPU double softmax over the identical quantized cache. The expanded `--graphs` probe passes **1350 comparisons**, zero failures, worst relative RMSE **0.0000017781** on RX 6800. This is not proof about full-engine graph execution or real-model hidden-state distributions. Preserve old probe binaries/logs when rebuilding.

The Muse IQ3_XXS GGUF used locally passed **400 GEMV + 20 tile checks** with this candidate. At 8192 context, all eight real-model checks pass with no draft/FP16, DFlash2/FP16, and DFlash2/q8_0 KV, repack disabled: 42 → 43, a 4471-token marker prompt and three follow-ups, exact long decode 1..80, and a follow-up after history rewriting. FP16 DFlash2 reaches 37.0 tok/s on long decode; q8_0 shows severe draft-acceptance loss after the long prompt despite correct visible output. Repack-on FP16/no-draft is also correct but ~3× slower. Only RX 6800/gfx1030 has been physically tested. The Q4_K CPU reference includes the stored Q8_1 activation-sum affine term; tolerances were not loosened. Larger contexts, optional paths, and performance issues remain unvalidated/unresolved. See local `verification/muse-fix-investigation.md` for evidence and current boundaries.

For an explicitly requested candidate package in a NEW directory, `src/import_glimmer.py --source <checkout> --binary <matching-build>/strata-glimmer.exe --target <new-directory> --wave32-repair` checks this same exact-source contract, verifies all three GPU bundles, and records the patch SHA256 in `BUILD.json`. It does not change manager settings or an existing installation. Source/bundle checks cannot prove an arbitrary supplied binary was built from that checkout; supply your own matching build and preserve its logs. This opt-in build/import flow has now passed in temporary storage, including five protocol tests, all-three-architecture bundle inspection, imported-file hash verification, and all eight DFlash2 regression checks at 131072 configured context (actual prompts ~4.8K tokens), long decode 36.6 tok/s with global q8_0/SWA FP16 and IQ repack off. No user installation or published asset was replaced.

Further isolated 8192-context comparisons retain global/SWA q8_0: disabling Split-KV (`GLIMMER_KV_SPLIT=0`), or retaining it with both `GLIMMER_KV_SPLITS_T1=1` and `GLIMMER_KV_SPLITS_T16=1`, passes the same eight 4471-token ring-crossing checks and avoids the previous zero-draft-acceptance collapse. Both accept 243/259 drafts on long decode. Standalone attention arithmetic also passes with multiple partitions, so these observations do not yet establish a faulty merge formula; graph/workspace/real-data behavior remains open. These are process-local diagnostics, not changed defaults. CPU compilation overlapped these real-model comparisons, so their speed readings are not controlled benchmarks.

Subsequent independent repeats also pass with **default Split-KV and graphs enabled**, including the exact same old candidate EXE (243/259 drafts accepted, ~34.6 tok/s); therefore disabling split/graphs is NOT established as necessary and the earlier collapse is not consistently reproduced. In contrast, paired same-EXE FP16/no-draft repack-on/off repeats both pass all eight checks but show ~7.0 versus24.5 tok/s, with greater dedicated/shared process-memory usage when repacking. This supports further memory-budget/residency investigation, not a proven spill diagnosis or a lowered WDDM reserve.

A separate memory-diagnostic build confirms the original one-time delta-only repack budget can lose the intended2GiB reserve as actual DXGI budget/usage changes (ending~0.25GiB free). Requiring the **existing reserve before every transient repack allocation** preserves~2.00GiB at startup and passes the same eight cases at25.7tok/s versus9.8tok/s under the original policy in that same build. An independent repeat with memory logging off also passes8/8 at25.4tok/s. Broader131072/full-q8/DFlash2/default-graphs/default-split passes8/8 at37.0tok/s,243/259 accepted, but actually repacks0/239 matrices: enabled repacking is NOT proof of executed repack coverage. Actual occupancy remains~4.8K tokens. Diagnostic sources remain rejected even by the new combined opt-in below.

### Candidate Windows discrete-GPU repack reserve repair (preview.2 portable)

`0003-glimmer-wddm-repack-reserve.patch` is the minimal policy change for the same pinned native checkout, used together with `0002`. Under `_WIN32` and only on discrete GPUs, the per-allocation transient floor is at least the **existing** reserve. It never lowers a reserve; UMA/non-Windows behavior is unchanged. There are no diagnostic switches, extra observation logs, kernel/math changes or Kickskii/llama changes. It preserves observed startup headroom, not a universal guarantee against later external budget changes.

Apply both exact patches in a separate pinned worktree. Build with `-Wave32Repair -RepackReserveRepair`; import to a NEW temporary directory with `--wave32-repair --repack-reserve-repair`. The second flag requires the first. Unmodified-source default and reduction-only contract are unchanged. Combined validation rejects unrelated tracked/staged/untracked engine/terminal contents, including staged changes hidden by repaired working files, without changing caller checkout/index. Both patch digests are recorded in `BUILD.json`. Real graphdiag/memorydiag worktrees are rejected under the combined flags, not silently approved as candidate builds.

The minimal candidate has completed HIP7.2 all-three-architecture build, five protocol tests, separate combined-flag import, and756-file manifest verification; EXE SHA256 `1a14caae7b22f329d905a09ada92ef5e246ceb4e2bf8be9c4dbe146917b39ddc`. Its independent8192/FP16/no-draft/repack-on real-model test passes8/8 at26.0tok/s, actually repacking41/239 matrices,+0.70GiB and retaining2.00GiB reported free. Minimal-source131072/full-q8/DFlash2/default-split/default-graphs passes8/8 in TWO independent processes,37.9/37.5tok/s,243/259 accepted each; both repack0/239 and actual maximum prompt4792, not full128K. Smaller q8/draft/repack coverage and larger actual occupancy remain pending. Complete suite passes101 Python tests plus WPF localization/monitor tests. No installed engine, production default or published asset is replaced; diagnostic build results do not substitute for testing this minimal source.

For bounded larger-occupancy diagnostics, `tests/run_muse_regression.py --context-chunks 8 --long-lines 128` accumulates eight distinct marker turns before normal follow-ups/long decode/history rewrite. Default one chunk preserves original failure reproductions. Growth is limited to8chunks and160lines per turn; check observed `max_prompt_tokens`, never infer full context occupancy from `--context` alone. Run only one GPU workload at a time.

Additional minimal8192/full-q8/DFlash2/default-split/default-graphs test passes8/8 at38.4tok/s,243/259 accepted, with **10/239 actually repacked,+0.16GiB,2.00GiB reported free**. This covers repack+draft+q8 together, not just enabled-but-skipped repacking. Larger actual occupancy results follow below. Optional Windows-only `--capture-modules` saves one read-only loaded-module path/base snapshot after ready; it does not synchronize kernels, but may alter startup timing. Full suite now passes103 Python tests plus WPF checks.

That bounded native growth test completes15/15, **actual maximum12976 prompt tokens**,35.3tok/s,241/266 drafts accepted; global/SWA q8, DFlash2 and default graphs/splits stay enabled. Startup repacks0/239 at131072 configured context. This is larger real occupancy, not full128K or a general long-range recall/quality evaluation; the marker repeats in each chunk. No fault/reset. Original installation/settings/releases remain untouched.

## Strata-Qwen mixed-expert patch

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

Current local investigation (not deployment): clean uninstrumented three-architecture rebuild passes the original64K-configured/q8/DFlash2/max3 scenario8/8 in two independent processes with fusion ON,61.04/63.73tok/s. However, the original and new314074112-byte DLLs differ in ONLY3 COFF timestamp bytes; every other byte, all9 PE raw sections, all163 full gfx1030 ELFs, and61 sibling runtime files match. Do not call recompilation a causal code repair. Original known-failing runs and fusion-off controls remain preserved; loading/cache/state/timing and root cause are unresolved. Actual prompt is6501 tokens, not full64K. No production plugin replacement.

Further controls use **original bytes and original timestamp**, first from a new temporary copy and then the untouched original backend directory, with fusion ON and a one-time read-only module snapshot. Both pass8/8,62.78/64.06tok/s,185/186 drafts accepted. Loaded plugin paths/hashes verify the actual original DLL in each case; all64 shared module names have identical on-disk hashes. Thus recompilation, timestamp changes and path changes are not established necessary repairs. Snapshot startup timing/state remains a confound; historical failures are not invalidated, and no root-cause fix or universal stability is claimed. No new fault/reset, deployment or publication.
