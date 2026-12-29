param(
    [Parameter(Mandatory=$true)][string]$SourceDir,
    [Parameter(Mandatory=$true)][string]$BuildDir,
    [string]$HipRoot='C:\Program Files\AMD\ROCm\7.2',
    [string]$CMake='cmake',
    [string]$Ninja='ninja',
    [int]$Jobs=4
)
$ErrorActionPreference='Stop'
$HipRoot=$HipRoot.Replace('\','/')
# Run from an x64 MSVC developer shell (VS 2022 / MSVC 14.44 + Windows SDK).
$SourceDir=(Resolve-Path $SourceDir).Path
$pin='42e8b41280aafc6976f1218a01303176905640b5'
$head=& git -C $SourceDir rev-parse HEAD
if($LASTEXITCODE -or $head -ne $pin){throw "Engine source must be at $pin"}
& git -C $SourceDir apply --reverse --check (Join-Path $PSScriptRoot '0001-native-mixed-experts.patch')
if($LASTEXITCODE){throw 'Apply the mixed-expert patch before building'}
$env:HIP_PATH=$HipRoot
$env:ROCM_PATH=$HipRoot
$env:HIP_PLATFORM='amd'
$env:PATH=(Join-Path $HipRoot 'bin')+';'+$env:PATH
$ninjaPath=(Get-Command $Ninja -ErrorAction Stop).Source
$options=@(
    '-G','Ninja','-S',(Join-Path $SourceDir 'engine'),'-B',$BuildDir,
    '-DCMAKE_BUILD_TYPE=Release','-DSTRATA_ENABLE_HIP=ON','-DSTRATA_ENABLE_CUDA=OFF',
    '-DSTRATA_BUILD_TESTS=ON','-DSTRATA_NATIVE_EXPERTS=ON','-DSTRATA_PORTABLE=ON',
    '-DSTRATA_GEOMETRY=q4_lite','-DSTRATA_PREFILL_MMQ=ON',
    '-DCMAKE_HIP_ARCHITECTURES=gfx1030;gfx1031;gfx1032',
    '-DCMAKE_DISABLE_FIND_PACKAGE_hipblaslt=TRUE',
    "-DCMAKE_C_COMPILER=$HipRoot/bin/clang.exe",
    "-DCMAKE_CXX_COMPILER=$HipRoot/bin/clang++.exe",
    "-DCMAKE_HIP_COMPILER=$HipRoot/bin/clang++.exe",
    "-DCMAKE_HIP_COMPILER_ROCM_ROOT=$HipRoot",
    "-DCMAKE_PREFIX_PATH=$HipRoot","-DCMAKE_MAKE_PROGRAM=$ninjaPath"
)
& $CMake @options
if($LASTEXITCODE){throw 'RDNA2 configure failed'}
& $CMake --build $BuildDir --parallel $Jobs --target strata native_expert_parity expert_layout_test
if($LASTEXITCODE){throw 'RDNA2 build failed'}
Write-Output 'Built gfx1030 / gfx1031 / gfx1032. Build success is not hardware validation.'
