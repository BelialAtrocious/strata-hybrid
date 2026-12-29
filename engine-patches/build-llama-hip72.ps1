param(
    [Parameter(Mandatory=$true)][string]$SourceDir,
    [Parameter(Mandatory=$true)][string]$BuildDir,
    [string]$HipRoot='C:/Program Files/AMD/ROCm/7.2',
    [string]$CMake='cmake',
    [string]$Ninja='ninja',
    [int]$Jobs=2
)
$ErrorActionPreference='Stop'
$HipRoot=$HipRoot.Replace('\','/')
$head=& git -C $SourceDir rev-parse HEAD
if($LASTEXITCODE -or $head -ne 'fb89eb95f8936e56d5ca22241a37f5cb1075dadb'){throw 'Expected llama.cpp b13791'}
$env:HIP_PATH=$HipRoot
$env:ROCM_PATH=$HipRoot
$env:HIP_PLATFORM='amd'
$env:PATH="$HipRoot/bin;"+$env:PATH
$options=@('-G','Ninja','-S',$SourceDir,'-B',$BuildDir,'-DCMAKE_BUILD_TYPE=Release',
    '-DGGML_HIP=ON','-DGGML_BACKEND_DL=ON','-DGGML_CPU=OFF','-DGGML_NATIVE=OFF',
    '-DGPU_TARGETS=gfx1030;gfx1031;gfx1032','-DGGML_HIP_GRAPHS=ON',
    '-DLLAMA_BUILD_COMMON=OFF','-DLLAMA_BUILD_TESTS=OFF','-DLLAMA_BUILD_EXAMPLES=OFF',
    '-DLLAMA_BUILD_SERVER=OFF','-DLLAMA_BUILD_APP=OFF','-DLLAMA_BUILD_TOOLS=OFF',
    '-DLLAMA_OPENSSL=OFF',"-DCMAKE_PREFIX_PATH=$HipRoot",
    "-DCMAKE_C_COMPILER=$HipRoot/bin/clang.exe","-DCMAKE_CXX_COMPILER=$HipRoot/bin/clang++.exe",
    "-DCMAKE_MAKE_PROGRAM=$Ninja")
& $CMake @options
if($LASTEXITCODE){throw 'llama.cpp HIP configure failed'}
& $CMake --build $BuildDir --parallel $Jobs --target ggml-hip
if($LASTEXITCODE){throw 'llama.cpp HIP build failed'}
