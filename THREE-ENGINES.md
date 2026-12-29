# 三引擎 / Three engines (1.6.0-preview.1)

本版为 GitHub 预发布测试版，不覆盖 GitHub v1.5.0 的文件或替代其正式版地位，建议使用新目录下的便携包测试。三种引擎共用管理器、Python 和进程作业管理，但不共用模型专用参数或 GPU DLL 搜索路径。切换前先停止当前服务；每种引擎的配置独立保留。

| 后端选择 | 用途 | 模型与 API 名称 |
|---|---|---|
| `strata` | Kickskii QWEN4 RDNA2 路径，保留现有混合专家扩展 | 原有 Pack/Native/PLE/MTP；`qwen4-35b-a3b` |
| `llama.cpp` | 通用 GGUF 稠密/MoE；实际架构、量化兼容性以所固定的 llama.cpp 为准 | 原始 GGUF 第一片；`strata-hybrid` |
| `strata-glimmer` | Niko1221/Strata 原生 Muse-Glimmer 稠密模型引擎，不是 llama.cpp 包装 | Muse-Glimmer GGUF；`muse-glimmer` |

三个后端均以 Windows x64 / RDNA2 为本包目标。llama.cpp 的“通用”指模型路由，不代表本包包含 CUDA、Vulkan、其他显卡代码或任意模型都已验证。新增 Glimmer 从上游 `233fe3b3d56092434d36943ce7128b102cda3534`（engine 0.1.97）构建；llama.cpp 继续固定 b13791。

## llama.cpp

可独立配置上下文、KV 类型、GPU 层数、Flash Attention、batch/microbatch 和并发槽位。上下文是所有槽位的总预算；GPU 层数 `0` 是主模型 CPU 模式。MoE 自动缓存仅在需要时启用。参数被原生解析不等于所有模型/硬件组合均可运行；例如量化 V cache 是否可用依赖所选 attention 路径。

投机解码默认 `none`：

- `draft-mtp`：模型须包含兼容的 MTP 头；可以使用内置头，也可显式指定匹配的草稿 GGUF。不使用 Strata 的 `mtp-rt-blk40` 目录。
- `draft-simple` / `draft-eagle3` / `draft-dflash` / `draft-dflash2` / `draft-dspark` / `draft-lilicorr`：必须指定匹配的草稿 GGUF。草稿模型的兼容性由原生加载器进一步检查，不能用文件名判断。支持草稿长度范围、最低概率、CPU 线程、GPU 层数和采样方式。
- `ngram-*`：无需草稿权重。效果依赖提示中可复用的文本，不保证提速。

视觉为 `off` / `cpu` / `gpu`；开启须选择匹配的 mmproj。`cpu` 显式传递 `--no-mmproj-offload --mmproj-device none`，主模型仍可保留在 GPU。关闭时不会访问保存过的视觉文件，也不会自动下载。离线模式不从网络补齐模型。

## strata-glimmer

模型按 GGUF `general.architecture=muse-glimmer` 识别，不强制文件名。仅选择主模型时即可检查配置；首次真实启动由引擎从原始 GGUF 导出 tokenizer 到 `backend/glimmer-cache/`，不写入模型所在目录。

- DFlash2 默认关闭，开启须提供 Glimmer 匹配的草稿 GGUF；`draft-k` 为 4/7/8/15。
- 支持独立的 `suffix` lookahead、CPU 草稿选择器、CPU FFN 分组和会话缓存设置。
- 视觉默认关闭；开启须选择匹配的 mmproj，可选择 `auto/cpu/gpu`。
- RDNA2 dot2 attention 保留上游显式启用语义，默认 `0`，不是已证明更快的新默认值。
- 用独立的 `backend/glimmer/terminal/` API 适配器，不替换既有 QWEN4 服务器。原生日志为 `Glimmer.log`，运行配置为 `run.glimmer.json`。

### 能否复用 Kickskii 优化

| 优化 | Glimmer 的处理 |
|---|---|
| HIP SDK 7.2、三架构构建、隔离 DLL、Windows 作业清理 | 复用构建/管理方法，运行文件独立 |
| Wave32/DP4A/dot2、FP16 分块预填充等 RDNA2 思路 | 使用 Glimmer 已有的专用实现；不能将 QWEN4 内核调用直接替换进去 |
| Kickskii rocBLAS 标定表 | 不复用：当前 Glimmer HIP 实现不链接 rocBLAS/hipBLAS |
| QWEN4 专家缓存、混合 gate/up 补丁、PLE、MTP 目录、Fast/Strict 环境预设 | 不传递；Glimmer 的模型结构、内存布局和草稿协议不同 |

未移植任何额外的 Kickskii 数值近似内核，不宣称新增性能提升。未来移植须逐算子适配，并在同一模型上做数值校验、贪心/投机一致性和多轮速度对照。

## 构建与验证

在已配置 x64 MSVC 的 shell 中：

```powershell
git clone https://github.com/Niko1221/Strata.git <upstream-source>
git -C <upstream-source> checkout --detach 233fe3b3d56092434d36943ce7128b102cda3534
.\engine-patches\build-glimmer-hip72.ps1 -SourceDir <upstream-source> -BuildDir <build-dir>
.\backend\runtime\python.exe -I -X utf8 .\src\import_glimmer.py --source <upstream-source> --binary <build-dir>\strata-glimmer.exe
.\src\build.ps1
.\tests\run.ps1
```

导入器要求新目标目录、干净的固定提交，检查三种架构，保留许可证并记录逐文件 SHA-256；不修改现有 QWEN4/llama.cpp 后端或安装目录。

Glimmer 已完成 HIP 7.2 三架构编译及原生协议测试。**本机尚无 Muse-Glimmer 主模型、DFlash2 或视觉权重，因此未完成真实 Glimmer 模型推理、图像识别、投机一致性或性能测试；不能把协议单测当成这些测试。** 模型须由用户提供，不自动下载数十 GB 权重。新开关的参数映射与真实模型验证分别记录在 `tests/` 和本机 `verification/`。

### 当前开发验证记录

RX 6800 / gfx1030，QWEN4-35B-A3B GSQ-RCO IQ3_XXS MoE（不是 Muse-Glimmer）：

| 检查 | 结果与限制 |
|---|---|
| Python / WPF | 79 项 Python 单测通过；三引擎切换、中英文、导入、监控和全部打包/UI 默认值一致性检查通过；打包前拒绝包含已过滤文件的后端清单 |
| llama.cpp 基线 | 9 项 API 检查通过 |
| llama.cpp 内置 MTP | 最终 10 项通过，实际 `draft_n=71`、`draft_n_accepted=71`；证明已激活，不代表一般性能提升或采样分布/投机一致性证明 |
| llama.cpp CPU 视觉 | 12 项通过，包括两张实际 PNG（纯红/纯蓝）识别；原生日志 `mtmd_backends: using CPU backend`，主模型 HIP 和包内 DLL 加载检查通过 |
| llama.cpp GPU 视觉 | 同样 12 项通过，原生日志 `mtmd_backends: using ROCm0 backend`；不是复杂图像质量基准 |
| WPF 真实进程生命周期 | CPU 视觉和内置 MTP 两种配置均通过启动、就绪、停止后监听器退出及配置检查 |
| 现有 Strata 原生回归 | NVFP4 量化/解码和 streamed/resident KV parity 通过；本轮原先准备好的 `GGUF/QWEN4` 目录已不存在，未重新执行完整 Fast/Strict 模型/API 回归，也未自动重建大体积派生权重。v1.5.0 历史测试不记作 v1.6.0 新测试 |
| Glimmer | 5 项原生协议测试、配套 API `--help` 及原生参数路由检查通过；真实权重测试仍缺失 |
| 完整性 | 三个后端文件清单及哈希通过；原始 GGUF 两片和 mmproj 的 SHA-256 均与先前记录一致 |

1.6.0-preview.1 仅作为用户测试用预发布版，不是正式 1.6.0。未验证 DFlash/EAGLE 等外部草稿、其他稠密模型、gfx1031/1032 实机、复杂视觉、长上下文或并发性能。完整日志保存在本机 `verification/three160-*`（不打入发布包）。

复现实际图片测试（纯色 PNG 由测试脚本确定性生成，无需图片库或联网）：

```powershell
.\backend\runtime\python.exe -I -X utf8 .\tests\run_backends.py --backend llama.cpp --model <first-shard.gguf> --projector <matching-mmproj.gguf> --vision cpu --output verification\vision-cpu --port 19280
# 使用 --vision gpu 可重复验证 GPU 视觉路径。
```

## English summary

Testing prerelease with three engines: existing QWEN4 Strata; general-purpose llama.cpp GGUF with native speculative decoding and CPU/GPU vision controls; and an independent upstream Muse-Glimmer HIP engine. All settings and GPU runtime paths are isolated. Glimmer uses its existing RDNA2 kernels, not transplanted Kickskii presets or rocBLAS tuning. It compiled for gfx1030/1031/1032 with HIP SDK 7.2 and passed native protocol tests. No local Muse-Glimmer weights are available, so real-model inference, vision, speculative correctness and performance remain unverified. Do not interpret configurable features as hardware/model validation or a speedup claim. This prerelease does not replace stable v1.5.0; test the portable archive in a new directory.
