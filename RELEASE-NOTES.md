# strata-hybrid 1.4.1 · Mixed Expert Quantization

**正式版（非预发布），适用于 Windows x64 / AMD RDNA2。LoRA 仍为实验功能，默认关闭。**

## 主要更新

- 参考 KVMem/PolyStrata 的独立 up 类型与步长设计，为现有 Kickskii 引擎增加 gate/up 混合专家量化支持，不切换后端。
- 引擎统一构建 `gfx1030 / gfx1031 / gfx1032`，覆盖原发布包的 RX 6800/6900、6700、6600 系列范围；未增加 RDNA3/4、APU 或 NVIDIA 支持。
- 新增 native_experts v6：独立记录 gate/up/down 类型与偏移，保留原始 GGUF 专家字节，不重新量化原始专家权重。
- CPU/GPU 解码独立分派 gate/up，预填充独立反量化后使用现有 FP16 GEMM；同类型模型保留旧格式与快路径。
- 修复启动器将混合专家索引误写为旧版格式的问题；补充引擎补丁、构建脚本和格式/回归测试。
- 保留 NVFP4 KV、PLE、内置 MTP、双语界面、监控、缓存、一键配置与已有 LoRA 功能；ROCm/rocBLAS 运行库不更换。

## 验证与边界

- **仅 RX 6800 / gfx1030 实机验证**。gfx1031 / gfx1032 已构建，但没有对应实机推理结果。
- 管理器 39 项 Python 测试及中英文 WPF/监控/LoRA 界面测试通过。
- 打包工具 37 项测试：36 通过，1 项因 Windows 符号链接权限跳过。
- Ora 40 层、每层抽样 expert 7 的 CPU/GPU 专家校验通过既有 3% 相对 L1 阈值；原始 GPU 反量化与 ggml 逐值一致，19 个混合层 FP16 交错布局无差异。
- Ora 三组短提示与三组 1728-token 提示完成推理，包含 NVFP4 KV、PLE、MTP 及强制 CPU 缓存缺失路径。
- ISTA Q3_K 三组 greedy message 与旧引擎一致。
- **这是兼容性支持，不代表 Ora 或其他量化的质量提升，也不保证更快。** 实际模型测试只覆盖 Ora 的混合组合；不同激活格式、混合 NVFP4 权重尾和混合 Hadamard 组合明确拒绝。
- 未测试：其他 GPU 实机、超长上下文、图片、多用户并发、混合专家与 LoRA 同时启用。LoRA 的加载前近似合并限制不变，见 `LORA.md`。

## 使用与升级

1. 下载 **`strata-hybrid-1.4.1.zip`**，建议解压到新目录，运行 `strata-hybrid.exe`。GitHub 的 Source code 压缩包不包含完整运行库。
2. 选择本地模型目录，到「工具 → 一键配置」重新生成混合模型的 Pack，再启动服务。不需要重新下载模型。
3. 保留旧目录作为回退。旧引擎不能加载 v6 混合专家表；引擎、打包工具与启动脚本必须配套使用。

完整 ZIP 包含 EXE、引擎/运行库、源码、测试、引擎补丁、三架构构建脚本和中英文说明；**不包含模型/LoRA 权重、生成缓存、个人设置、日志或备份**。ZIP 校验值见随附 `.sha256` 文件；精确构建信息见包内 `backend/bin/BUILD.json`。

## English

Stable release of mixed gate/up IQ/K expert support on the existing RDNA2 engine, inspired by PolyStrata. Built for **gfx1030/gfx1031/gfx1032**; hardware validation is limited to **RX 6800 (gfx1030)**. Preserves original expert encodings, NVFP4 KV, PLE and MTP. This is compatibility support, not a model-quality or performance improvement. LoRA remains experimental, opt-in and load-time merged, not hot-swappable. Mixed experts plus LoRA have not been integration-tested. Extract the full ZIP into a new folder and rerun One-click setup. No model/adapter weights, personal settings or caches are bundled. See `MIXED-QUANT.md`, `LORA.md` and the included build metadata for limits and provenance.
