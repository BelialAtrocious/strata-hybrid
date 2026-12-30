param(
    [Parameter(Mandatory=$true)][string]$SourceDir,
    [Parameter(Mandatory=$true)][string]$BuildDir,
    [Parameter(Mandatory=$true)][string]$Output,
    [string]$HipRoot='C:/Program Files/AMD/ROCm/7.2',
    [switch]$ReductionOnly,
    [switch]$AttentionOnly
)
$ErrorActionPreference='Stop'
# Requires a configured MSVC/Windows SDK INCLUDE/LIB environment, like the engine build.
$glimmer=Join-Path $SourceDir 'engine/src/glimmer'
if($ReductionOnly -and $AttentionOnly){throw 'Choose only one standalone probe'}
if($ReductionOnly -or $AttentionOnly){
    $probe=if($AttentionOnly){'glimmer_hip_attention_probe.cu'}else{'glimmer_hip_reduce_probe.cu'}
    & "$HipRoot/bin/clang++.exe" -x hip -O3 -std=c++20 --offload-arch=gfx1030 --offload-arch=gfx1031 --offload-arch=gfx1032 `
        -D__HIP_PLATFORM_AMD__ -D_DLL -D_MT -D_CRT_SECURE_NO_WARNINGS -Xclang --dependent-lib=msvcrt `
        "-I$HipRoot/include" "-I$glimmer" "$PSScriptRoot/$probe" "-L$HipRoot/lib" -lamdhip64 -ldxgi `
        -fuse-ld=lld --rtlib=compiler-rt -Xlinker /NODEFAULTLIB:libcmt -Xlinker /NODEFAULTLIB:libucrt -lucrt -o $Output
    if($LASTEXITCODE){throw 'HIP standalone probe build failed'}
    return
}
$quant=Join-Path $BuildDir 'CMakeFiles/strata-glimmer.dir/hip/glimmer_hip_quant.cu.obj'
if(!(Test-Path $quant)){throw 'Build the pinned HIP native engine first'}
& "$HipRoot/bin/clang++.exe" -x c++ -O2 -std=c++20 -D__HIP_PLATFORM_AMD__ -D_DLL -D_MT -D_CRT_SECURE_NO_WARNINGS `
    -Xclang --dependent-lib=msvcrt "-I$HipRoot/include" "-I$glimmer" "-I$SourceDir/engine/include" `
    "$PSScriptRoot/glimmer_hip_quant_probe.cu" -x none $quant "-L$HipRoot/lib" -lamdhip64 -ldxgi `
    -fuse-ld=lld --rtlib=compiler-rt -Xlinker /NODEFAULTLIB:libcmt -Xlinker /NODEFAULTLIB:libucrt -lucrt -o $Output
if($LASTEXITCODE){throw 'HIP numerical probe build failed'}
