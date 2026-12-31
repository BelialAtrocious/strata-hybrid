param(
    [Parameter(Mandatory=$true)][string]$SourceDir,
    [Parameter(Mandatory=$true)][string]$BuildDir,
    [Parameter(Mandatory=$true)][string]$Output,
    [string]$HipRoot='C:/Program Files/AMD/ROCm/7.2',
    [switch]$ReductionOnly,
    [switch]$AttentionOnly,
    [switch]$PromptInt8,
    [switch]$PromptDot2,
    [switch]$Q8Decode,
    [switch]$EmbeddingOnly
)
$ErrorActionPreference='Stop'
# Requires a configured MSVC/Windows SDK INCLUDE/LIB environment, like the engine build.
$glimmer=Join-Path $SourceDir 'engine/src/glimmer'
if($PromptDot2 -and !$AttentionOnly){throw 'Use -PromptDot2 with -AttentionOnly'}
if($Q8Decode -and (!$AttentionOnly -or $PromptDot2)){throw 'Use -Q8Decode with -AttentionOnly alone'}
if(@(@($ReductionOnly,$AttentionOnly,$EmbeddingOnly,$PromptInt8) | Where-Object { $_ }).Count -gt 1){throw 'Choose only one standalone probe'}
if($ReductionOnly -or $AttentionOnly -or $EmbeddingOnly){
    $probe=if($AttentionOnly){'glimmer_hip_attention_probe.cu'}elseif($EmbeddingOnly){'glimmer_hip_embedding_probe.cu'}else{'glimmer_hip_reduce_probe.cu'}
    $extra=@()
    if($PromptDot2){$extra+='-DPROBE_PROMPT_DOT2'}
    if($Q8Decode){$extra+='-DPROBE_Q8_DECODE'}
    & "$HipRoot/bin/clang++.exe" -x hip -O3 -std=c++20 --offload-arch=gfx1030 --offload-arch=gfx1031 --offload-arch=gfx1032 `
        -D__HIP_PLATFORM_AMD__ -D_DLL -D_MT -D_CRT_SECURE_NO_WARNINGS -Xclang --dependent-lib=msvcrt `
        @extra "-I$HipRoot/include" "-I$glimmer" "-I$SourceDir/engine/include" "$PSScriptRoot/$probe" "-L$HipRoot/lib" -lamdhip64 -ldxgi `
        -fuse-ld=lld --rtlib=compiler-rt -Xlinker /NODEFAULTLIB:libcmt -Xlinker /NODEFAULTLIB:libucrt -lucrt -o $Output
    if($LASTEXITCODE){throw 'HIP standalone probe build failed'}
    return
}
$quant=Join-Path $BuildDir 'CMakeFiles/strata-glimmer.dir/hip/glimmer_hip_quant.cu.obj'
if(!(Test-Path $quant)){throw 'Build the pinned HIP native engine first'}
$compilerArgs=@('-x','c++')
$objects=@($quant)
if($PromptInt8){
    $compilerArgs=@('-x','hip','--offload-arch=gfx1030','-DPROBE_PROMPT_INT8')
    foreach($arch in @('base','avx2','avx512')){
        $objects+=Join-Path $BuildDir "CMakeFiles/strata-glimmer.dir/glimmer_cpu_ffn_$arch.cpp.obj"
    }
}
& "$HipRoot/bin/clang++.exe" @compilerArgs -O2 -std=c++20 -D__HIP_PLATFORM_AMD__ -D_DLL -D_MT -D_CRT_SECURE_NO_WARNINGS `
    -Xclang --dependent-lib=msvcrt "-I$HipRoot/include" "-I$glimmer" "-I$SourceDir/engine/include" `
    "$PSScriptRoot/glimmer_hip_quant_probe.cu" -x none @objects "-L$HipRoot/lib" -lamdhip64 -ldxgi `
    -fuse-ld=lld --rtlib=compiler-rt -Xlinker /NODEFAULTLIB:libcmt -Xlinker /NODEFAULTLIB:libucrt -lucrt -o $Output
if($LASTEXITCODE){throw 'HIP numerical probe build failed'}
