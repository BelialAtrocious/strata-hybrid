# 第三方组件

发布压缩包内 `backend/` 来自 [Kickskii/Strata-gfx1031-fork](https://github.com/Kickskii/Strata-gfx1031-fork) 的 `v0.1.75.2-rdna2` 发布与后续热修，包含：

| 组件 | 来源 | 说明 |
|---|---|---|
| Strata 引擎（`bin/strata*.exe`） | Kickskii/Strata-gfx1031-fork，基于 Niko1221/Strata、jstamagal/Strata-gfx1030、fgroo/NoTensorStrata | 遵循仓库内许可 |
| rocBLAS / ROCm 运行时 | AMD TheRock | 遵循 ROCm 许可 |
| `tune_rocblas.exe`、`StrataLauncher.exe` | Kickskii/Strata-gfx1031-fork | 上游热修 |
| 转换工具与服务器（`terminal/`） | Kickskii/Strata-gfx1031-fork | 遵循仓库内许可 |
| Python 运行时 | Python Software Foundation | PSF License |

完整许可文本见发布包 `backend/LICENSE` 及 `backend/runtime/LICENSE.txt`。

strata-hybrid 管理器自身以 MIT 许可发布，见 `LICENSE`。

本地 LoRA 实验功能的 GDN value-head 排列依据 llama.cpp 的 `_LinearAttentionVReorderBase`（ggml authors，MIT），通过现有 Strata GGUF/量化工具生成独立缓存；来源和具体边界见 `LORA.md`。ggml 的许可文本保留在 `licenses/llama.cpp-MIT.txt`。本机下载的两个测试适配器不属于本项目代码，不加入发布打包；其来源、版本和许可见各自 `adapters/` 目录中的 `SOURCE.json` 和模型卡。

## 混合专家补丁 / Mixed-expert patch

v1.4.1 混合专家构建在既有 Kickskii RDNA2 引擎上应用 `engine-patches/0001-native-mixed-experts.patch`；基座提交、设计参考、构建设置和测试范围见 `MIXED-QUANT.md`。混合 gate/up 的独立类型和步长设计参考 MIT 许可的 [simplexai-labs/PolyStrata](https://github.com/simplexai-labs/PolyStrata)。本次未更换后端运行库，原引擎与第三方组件的许可仍适用。
