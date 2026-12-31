param(
    [Parameter(Mandatory=$true)][string]$SourceDir,
    [Parameter(Mandatory=$true)][string]$BuildDir,
    [string]$HipRoot='C:/Program Files/AMD/ROCm/7.2',
    [string]$CMake='cmake',
    [string]$Ninja='ninja',
    [int]$Jobs=2,
    [switch]$Wave32Repair,
    [string]$Python='python',
    [switch]$RepackReserveRepair,
    [switch]$PromptGemm,
    [switch]$PromptInt8,
    [switch]$PromptDot2,
    [switch]$Q8Decode,
    [switch]$SampledDecode,
    [switch]$PrefixPacing
)
$ErrorActionPreference='Stop'
$HipRoot=$HipRoot.Replace('\','/')
$head=& git -C $SourceDir rev-parse HEAD
if($LASTEXITCODE -or $head -ne '233fe3b3d56092434d36943ce7128b102cda3534'){throw 'Expected pinned Niko1221/Strata Glimmer source'}
$verify=@((Join-Path $PSScriptRoot '../src/glimmer_provenance.py'),'--source',$SourceDir)
if($Wave32Repair){$verify+='--wave32-repair'}
if($RepackReserveRepair){$verify+='--repack-reserve-repair'}
if($PromptGemm){$verify+='--prompt-gemm'}
if($PromptInt8){$verify+='--prompt-int8'}
if($PromptDot2){$verify+='--prompt-dot2'}
if($Q8Decode){$verify+='--q8-decode'}
if($SampledDecode){$verify+='--sampled-decode'}
if($PrefixPacing){$verify+='--prefix-pacing'}
& $Python @verify
if($LASTEXITCODE){throw 'Glimmer source provenance check failed'}
$env:HIP_PATH=$HipRoot
$env:ROCM_PATH=$HipRoot
$env:HIP_PLATFORM='amd'
$env:PATH="$HipRoot/bin;"+$env:PATH
$options=@('-G','Ninja','-S',"$SourceDir/engine/src/glimmer",'-B',$BuildDir,'-DCMAKE_BUILD_TYPE=Release',
    '-DSTRATA_ENABLE_HIP=ON','-DSTRATA_ENABLE_CUDA=OFF','-DSTRATA_BUILD_TESTS=ON',
    '-DCMAKE_HIP_ARCHITECTURES=gfx1030;gfx1031;gfx1032',"-DCMAKE_PREFIX_PATH=$HipRoot",
    "-DCMAKE_CXX_COMPILER=$HipRoot/bin/clang++.exe","-DCMAKE_HIP_COMPILER=$HipRoot/bin/clang++.exe",
    "-DCMAKE_MAKE_PROGRAM=$Ninja")
if($PrefixPacing){
    [IO.Directory]::CreateDirectory($BuildDir) | Out-Null
    $probe=Join-Path $BuildDir 'glimmer_hip_prefix_probe.exe'
    & "$HipRoot/bin/clang++.exe" -std=c++20 -O2 -UNDEBUG "-I$SourceDir/engine/src/glimmer/hip" (Join-Path $PSScriptRoot '../tests/glimmer_hip_prefix_probe.cpp') -o $probe
    if($LASTEXITCODE){throw 'Glimmer prefix probe build failed'}
    & $probe
    if($LASTEXITCODE){throw 'Glimmer prefix probe failed'}
}
& $CMake @options
if($LASTEXITCODE){throw 'Glimmer HIP configure failed'}
& $CMake --build $BuildDir --parallel $Jobs --target strata-glimmer glimmer_protocol_tests
if($LASTEXITCODE){throw 'Glimmer HIP build failed'}
& (Join-Path $BuildDir 'glimmer_protocol_tests.exe')
if($LASTEXITCODE){throw 'Glimmer native protocol tests failed'}
