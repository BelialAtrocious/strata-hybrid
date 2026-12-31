# 第三方组件

## strata-glimmer / HIP 7.2 (optional add-on, 1.6.0-preview.4)

The native add-on uses patches 0002–0009. Patch 0005 incorporates `glimmer_rdna2_i8.cuh` from [Niko1221/Strata at 03bfd7f](https://github.com/Niko1221/Strata/blob/03bfd7fa6b43cb5cde8f060b01ffb526eda0d7b3/engine/src/glimmer/hip/glimmer_rdna2_i8.cuh), MIT, copyright (c) 2026 Niko1221 and the Strata contributors. The license is included in the patch and in `backend/glimmer/LICENSE`. Patch 0006 extends that kernel and modifies the pinned Strata RDNA2 attention and dispatch code under the same license. Patch 0007 adds a Wave32 FP32 decode path and adjusts kernel selection. Patch 0008 extends the decode kernels, changes narrow Q4_K prompt projections, modifies Strata's sampling and suffix verification, and adds lossless device packing for BF16 embeddings and optional long-prompt pacing. Patch 0009 adds text prefix snapshots, sliding-window checkpoints and adaptive prefill waits using read-only MSI Afterburner telemetry when available. MSI Afterburner is not bundled. See the [build and diagnostic instructions](engine-patches/README.md).

`backend/glimmer/strata-glimmer.exe` 及独立 `terminal/` 来自 [Niko1221/Strata](https://github.com/Niko1221/Strata/tree/233fe3b3d56092434d36943ce7128b102cda3534)，固定提交 `233fe3b3d56092434d36943ce7128b102cda3534`，使用 HIP SDK 7.2 编译 `gfx1030/1031/1032`，未应用 QWEN4 混合专家补丁。上游 MIT 许可、组件 notices（包括 Glimmer HIP 内核归属）和 HIP/COMGR 许可保存在该目录。精确来源、目标架构和逐文件哈希见 `backend/glimmer/BUILD.json`。不使用 Kickskii rocBLAS 标定表，不包含模型权重。

应用和安装程序图标来自 [Niko1221/Strata](https://github.com/Niko1221/Strata/blob/5a390ff9c9b4091b4dfa290328e0588fcdf18537/app/desktop/src-tauri/icons/icon.ico)，见 [MIT 许可](licenses/Strata-MIT.txt)。

`backend/` 的 Strata 组件来自 [Kickskii/Strata-gfx1031-fork](https://github.com/Kickskii/Strata-gfx1031-fork) 的 `v0.1.96-rdna2-hotfix`，沿用 Hybrid 1.4.1 的 Python 运行时、配置模板和专家配置文件，包含：

| 组件 | 来源 | 说明 |
|---|---|---|
| Strata 引擎（`bin/strata*.exe`） | Kickskii/Strata-gfx1031-fork，基于 Niko1221/Strata、jstamagal/Strata-gfx1030、fgroo/NoTensorStrata | 遵循仓库内许可 |
| rocBLAS / ROCm 运行时 | AMD TheRock | 遵循 ROCm 许可 |
| `tune_rocblas.exe`、`StrataLauncher.exe` | Kickskii/Strata-gfx1031-fork | 上游发行包 |
| Onest、JetBrains Mono、Doto 字体 | 上游启动器随附 | SIL OFL，见 `backend/bin/fonts/` |
| 转换工具与服务器（`terminal/`） | Kickskii/Strata-gfx1031-fork | 遵循仓库内许可 |
| Python 运行时 | Python Software Foundation | PSF License |

完整许可文本见发布包 `backend/LICENSE` 及 `backend/runtime/LICENSE.txt`。

strata-hybrid 管理器自身以 MIT 许可发布，见 `LICENSE`。

本地 LoRA 实验功能的 GDN value-head 排列依据 llama.cpp 的 `_LinearAttentionVReorderBase`（ggml authors，MIT），通过现有 Strata GGUF/量化工具生成独立缓存；来源和具体边界见 `LORA.md`。ggml 的许可文本保留在 `licenses/llama.cpp-MIT.txt`。本机下载的两个测试适配器不属于本项目代码，不加入发布打包；其来源、版本和许可见各自 `adapters/` 目录中的 `SOURCE.json` 和模型卡。

## 混合专家补丁 / Mixed-expert patch

1.5.0 补丁基于 hotfix `42e8b41280aafc6976f1218a01303176905640b5`，使用 HIP SDK 7.2 构建；新混合索引版本为 v7，避免上游 Q4S v6 冲突。保留下述设计归属。

v1.4.1 混合专家构建在既有 Kickskii RDNA2 引擎上应用 `engine-patches/0001-native-mixed-experts.patch`；基座提交、设计参考、构建设置和测试范围见 `MIXED-QUANT.md`。混合 gate/up 的独立类型和步长设计参考 MIT 许可的 [simplexai-labs/PolyStrata](https://github.com/simplexai-labs/PolyStrata)。本次未更换后端运行库，原引擎与第三方组件的许可仍适用。

## llama.cpp / HIP 7.2

`backend/llama/` 的服务器、WebUI 和 CPU 变体来自 [ggml-org/llama.cpp b13791](https://github.com/ggml-org/llama.cpp/releases/tag/b13791)；`ggml-hip.dll` 从相同提交 `fb89eb95f8936e56d5ca22241a37f5cb1075dadb` 使用 AMD HIP SDK 7.2 自行编译。llama.cpp 遵循 MIT，随附 LLVM OpenMP 许可。版本、目标架构及文件哈希见 `backend/llama/BUILD.json`。

AMD 的 HIP/CLR、COMGR、hipBLAS、hipBLASLt、rocBLAS DLL 和设备库来自本机 HIP SDK 7.2，单独放在 `backend/llama/`，不替换 Strata 的运行库。许可见该目录 `licenses/` 和项目 `licenses/hip-7.2/`（MIT、Apache 2.0 with LLVM exceptions 等原始许可）。运行库与生成器均不包含用户模型。
