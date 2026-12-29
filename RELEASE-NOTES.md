# 1.6.0-preview.1 · 三引擎预发布（仅供测试）

- 保留原有 Kickskii/QWEN4，完善通用 llama.cpp 的原生投机解码、CPU/GPU 视觉及运行参数，新增独立 `strata-glimmer` / HIP SDK 7.2。
- 78 项 Python 测试及 WPF 三引擎界面测试通过；llama.cpp 内置 MTP、CPU/GPU 两种视觉的实际图片请求、两种配置的 WPF 启停检查通过。模型测试仅代表本机 QWEN4 MoE / RX 6800。
- Glimmer 已完成三架构编译、5 项原生协议测试和配套 API 启动入口/参数路由检查，但**尚无真实 Muse-Glimmer 权重，不能宣称完成推理、视觉或投机性能验证**。
- 本轮原有 Strata 的 NVFP4/KV 原生回归通过；旧的准备模型目录已不存在，未重跑完整 Fast/Strict 模型回归。原始 GGUF 和 mmproj 哈希未变。
- GitHub Pre-release，不替代 v1.5.0 正式版。建议便携包解压到新目录，先测试 QWEN4，再提供 Muse-Glimmer 及可选的匹配 DFlash2/mmproj 做实测；不会自动下载模型。完整参数、优化复用边界及测试矩阵见 [THREE-ENGINES.md](THREE-ENGINES.md)。

---

# strata-hybrid 1.5.0 · Strata Hotfix + llama.cpp HIP 7.2

- Strata 同步 `v0.1.96-rdna2-hotfix`（`42e8b41280aafc6976f1218a01303176905640b5`），更新 Wave32 优化、Fast/Strict 预设和 V2 rocBLAS 标定检查。使用 HIP SDK 7.2 编译，保留上游分发的 Strata TheRock 运行库。
- 保留独立 gate/up 混合专家补丁，新表写 v7，旧 Hybrid v6 按列名识别，不与上游 Q4S v6 混淆。升级应使用成套引擎、打包器和启动脚本。
- 新增可切换的 llama.cpp 后端（`b13791` / `fb89eb95f8936e56d5ca22241a37f5cb1075dadb`）。使用同版本官方服务器/CPU 程序，加上以 **HIP SDK 7.2** 自行构建的 RDNA2 插件和隔离的 7.2 DLL。**不是 Vulkan 版。**
- llama.cpp 直接读取原始稠密或 MoE GGUF，支持多分片、GPU 层数、独立上下文/KV、可选 MoE 自动缓存、原生 WebUI、流式 API 和工具调用。不使用 Strata Pack、PLE/MTP 目录、检查点/停放缓存或 Hybrid LoRA。
- 修复停止服务后子进程尚在清理时的端口误判，管理器等待本次 Windows 作业内的子进程退出，不结束其他程序的模型进程。

## 使用

下载便携版 `strata-hybrid-1.5.0.zip` 解压到新目录，或运行 `strata-hybrid-1.5.0-Setup-x64.exe`。安装包未签名，可能触发 SmartScreen。

- Strata：选择 QWEN4 模型目录 → 一键配置（旧 V1 标定表需重做）→ 启动。
- llama.cpp：选择后端 `llama.cpp` → 选择原始 GGUF 第一片 → 检查配置 → 启动。默认上下文 8192，KV `f16`，GPU 层数 `auto`；GPU 层数 `0` 为 CPU 模式。没有模型时不会自动下载。
- API 地址默认 `http://127.0.0.1:8179/v1`。Strata 兼容 `qwen4-35b-a3b`，llama.cpp 模型名为 `strata-hybrid`。llama.cpp 目前仅允许本机监听；其采样默认值需停止后保存。
- 两种后端均包含 `gfx1030 / gfx1031 / gfx1032`；其他 GPU 不在本版支持范围。运行无需本机安装 HIP SDK。
- llama.cpp 监控显示原生均速/累计计数；未采集的 TTFT、硬件和请求明细不作伪造，显示 `—` 或指向原生日志。

## 验证边界

本次在 RX 6800 / gfx1030 上完成：

- 51 项 Python 测试及中英文 WPF/双后端界面测试通过；打包器 36 项通过，1 项因 Windows 符号链接权限跳过。
- Strata Fast、Strict 各 8 项模型/API 检查通过：算术、SSE、JSON、工具调用、WebUI、指标、重复前缀等。重复提示复用 586/591 个输入 token。
- 原始 QWEN4 的 40 层各抽样 expert 7，CPU/GPU 校验全部通过既有 3% 相对 L1 阈值；GPU 反量化与 ggml 逐值一致。另以 IQ2_XS/IQ2_S/IQ3_XXS 合成混合专家验证不同 gate/up 类型，预填充交错布局无差异；这不等于新版 Ora 实测。
- llama.cpp HIP 7.2 的 9 项模型/API 检查通过，并检查原生进程实际加载包内 `ggml-hip.dll`、HIP、hipBLAS 和 rocBLAS。两份原始 GGUF 的测试前后 SHA-256 不变。
- 两个后端均通过 WPF 管理器启动、就绪监控、停止清理和停止后配置检查；修复后台监控线程直接读取 WPF 后端选择控件导致无法进入就绪状态的问题。
- 两种原生服务器在当前单模型模式下均接受未知 `model` 标签并仍由已加载模型处理；不能依赖该字段隔离模型。llama.cpp 的 MoE 自动缓存开关已运行，但本模型完全适配显存，没有触发 CPU 专家缓存换入换出。部分 Flash Attention / conv 融合在此卡上由上游自动禁用，不作性能提升承诺。

本机为 RX 6800 / gfx1030，仅有 QWEN4-35B-A3B GSQ-RCO-IQ3_XXS MoE。本次不宣称验证了稠密模型、其他 GPU、长上下文、视觉、并发、混合专家与 LoRA 联用，历史 1.4.1 的 Ora 实测也不自动代表新版结果。模型文件不修改，发布包不包含模型、适配器、个人设置、日志或派生缓存。

Current build recipes and provenance: `engine-patches/README.md`, `backend/bin/BUILD.json`, `backend/llama/BUILD.json`. llama.cpp GPU execution uses HIP SDK 7.2; dense models are supported by the native GGUF route but were not available for local hardware validation.

---

# 1.4.1 历史发布说明 / Historical release notes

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
