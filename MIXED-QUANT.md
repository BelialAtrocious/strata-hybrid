# 混合专家量化支持（v1.4.1）

> **0.1.96 开发版**：新补丁改写 v7，旧 Hybrid v6 通过列名识别，避免与上游 Q4S v6 混淆。上游预编译包不含该补丁。新补丁尚未编译或实机验证，构建步骤见 [engine-patches](engine-patches/README.md)。以下为 1.4.1 历史记录，旧补丁请使用该版本的源码。

Ora 3.5bpw 的 40 个 Qwen4-35B-A3B 主干层中，19 层的 gate/up 使用不同量化类型。旧版打包工具和引擎仅记录一个 gate/up 类型，因而在 `pack` 阶段拒绝。

本补丁参考 PolyStrata 的独立 `u_type`、矩阵大小和步长设计，移植到原 Kickskii RDNA2 引擎，**不替换为 PolyStrata 后端，不重新量化或改写原始专家权重**。NVFP4 KV、PLE、内置 MTP、原有管理器与 LoRA 路径保持。

## 使用

下载完整的 `strata-hybrid-1.4.1.zip`，建议解压到新目录，运行 `strata-hybrid.exe`，选择混合量化模型目录后点击「工具 → 一键配置」。不需要再次下载模型。引擎、打包脚本与启动脚本需要配套使用。

发布范围与旧包保持一致：Windows x64，AMD RDNA2 `gfx1030 / gfx1031 / gfx1032`（RX 6800/6900、6700、6600 系列等）。**三种架构均构建；仅 RX 6800 / gfx1030 实机验证**，不能把该结果视为其他显卡、模型或量化组合的质量保证。未扩展到 RDNA3/4、APU 或 NVIDIA。

新生成的混合专家表是 **native_experts v6**：`layer g_type u_type d_type offset blob_bytes gate_off up_off down_off [shard]`。老引擎会拒绝这个版本；请勿单独把打包工具复制到旧引擎中。普通同类型模型仍写 v3/v4，原有 v5 Hadamard 规则不变。

当前混合 gate/up 支持使用共同 Q8_K 输入的 IQ/K 量化：IQ1_S、IQ1_M、IQ2_XXS、IQ2_XS、IQ2_S、IQ3_XXS、IQ3_S、IQ4_XS、Q2_K、Q3_K、Q4_K、Q5_K、Q6_K。实际模型测试仅覆盖 Ora 的组合；不同输入激活格式、混合 NVFP4 权重缩放尾或 Hadamard 组合明确拒绝。**NVFP4 权重量化与 NVFP4 KV 缓存是两回事**，后者已在 Ora 上实测可用。此改动不改善量化方案本身的质量，也不保证加速。

混合层在解码时按各自类型计算，预填充时按各自类型反量化并使用已有 FP16 GEMM；同类型层继续使用旧快路径。FP16 预填充与量化激活本身的既有数值舍入仍然存在；这里的“保留原始量化”是指不重新编码磁盘上的专家权重，不代表浮点运算完全无误差。

## 实测（2026-12-23）

Windows x64，RX 6800 / gfx1030：

- 打包工具 37 项测试：36 通过，1 项因 Windows 符号链接权限跳过。
- 管理器 39 项 Python 测试与中英文 WPF/监控/LoRA 界面回归测试通过；包含 v6 表保留、发布架构和二进制哈希校验。
- C++ v6 格式、三个不同角色的原字节组装、错误激活格式/重复层/未来版本拒绝测试通过。
- Ora 全部 40 层、每层抽取 expert 7：CPU/GPU 专家相对浮点参考通过已有 3% 相对 L1 阈值；三种矩阵的 GPU 反量化与 ggml 逐值一致。
- 19 个混合层的 gate/up FP16 交错布局逐值匹配独立参考。
- NVFP4 KV、PLE、MTP：三组短提示和三组 1728-token 提示推理通过；后者强制缓存缺失专家使用 CPU，包含多个 512-token 预填充块。
- ISTA GSQ-RCO Q3_K：旧/新引擎同参数下三组 greedy message 完全一致。这不是完整质量或性能基准。
- 未测试：其他 GPU、CUDA/SYCL/Metal、超长上下文、图片、多个并发请求、混合专家与 LoRA 同时启用。LoRA 默认仍关闭。

原始模型不修改。建议保留旧版解压目录作为回退；本机先前适配所生成的 `backup-before-ora-时间戳/` 不属于发布包。不要用旧引擎加载新的 v6 Pack；回退引擎后应重新准备同类型基座。一键配置会按原流程保存所选模型的管理器设置。

## 源码与构建

完整引擎修改保存在 [engine-patches/0001-native-mixed-experts.patch](engine-patches/0001-native-mixed-experts.patch)，包含打包和 C++ 测试修改；基于 Kickskii/Strata-gfx1031-fork `273191b5b308d97cb22b4b5d3c736329fe7fe9fb`。

1. 检出该提交，运行 `git apply --check <patch>`，再 `git apply <patch>`。
2. Windows 需要 CMake、Ninja、MSVC 头文件/链接器及 Windows SDK、AMD HIP SDK；先设置 MSVC 构建环境。
3. 使用 [engine-patches/build-rdna2.ps1](engine-patches/build-rdna2.ps1) 构建。使用 HIP SDK 的 clang/clang++ 同时编译主机和 HIP 代码，配置 `STRATA_ENABLE_HIP=ON`、`STRATA_ENABLE_CUDA=OFF`、`STRATA_GEOMETRY=q4_lite`、`STRATA_NATIVE_EXPERTS=ON`、`STRATA_PORTABLE=ON`、`STRATA_PREFILL_MMQ=ON`、`STRATA_BUILD_TESTS=ON`、`CMAKE_HIP_ARCHITECTURES=gfx1030;gfx1031;gfx1032`。
4. 本机使用 HIP SDK 7.2 / Clang 21 / MSVC 14.44；禁用可选 hipBLASLt 包查找（`CMAKE_DISABLE_FIND_PACKAGE_hipblaslt=TRUE`），避免 SDK 与分发包 DLL 名称不同。RDNA2 继续使用发布包现有 rocBLAS 与已标定表，不更换运行时 DLL。
5. 构建 `strata`、`native_expert_parity` 和 `expert_layout_test`。`backend/bin/BUILD.json` 记录架构、源提交、补丁哈希、编译器与引擎哈希；其中 ROCm 字段描述保留的分发运行库，不是构建 SDK 版本。`gfx1031 / gfx1032` 未实机验证，欢迎反馈独立测试结果。
6. 部署编译后的引擎和补丁后的 `terminal/tools/iq_pack.py`；同步本仓库 `src/launch.py` 到 `backend/launch.py`。管理器 EXE 本次不需要重编译。

不替换本机已安装引擎也可打包：`backend/runtime/python.exe -I -X utf8 src/release.py --engine <build>/strata.exe --engine-build-info <BUILD.json>`。两个参数必须成对提供；元数据需含三种架构和 `engine_build.sha256`，打包前校验引擎字节。发布包仅替换这两个对应条目，原安装目录不变。

参考：
- [PolyStrata Layer 混合 gate/up 元数据](https://github.com/simplexai-labs/PolyStrata/blob/main/engine/src/poly/engine.hpp)
- [PolyStrata CPU 专家独立类型分派](https://github.com/simplexai-labs/PolyStrata/blob/main/engine/src/poly/cpu_experts.cpp)
- [KVMem PolyStrata 集成](https://github.com/kvmem/kvmem/blob/master/docs/polystrata-integration.md)

This release preserves each expert projection's original GGUF encoding and extends the existing RDNA2 engine. It is not a backend switch, weight requantization or a model-quality improvement. Built for gfx1030/gfx1031/gfx1032; hardware validation is limited to RX 6800 (gfx1030). NVFP4 KV is independent of NVFP4 weight encoding. LoRA remains experimental and off by default; mixed experts combined with LoRA have not been integration-tested.
