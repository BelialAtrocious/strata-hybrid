# strata-hybrid

> **1.6.0-preview.5 预发布**：[下载 Windows x64 主包和可选的 Glimmer 附加包](https://github.com/BelialAtrocious/strata-hybrid/releases/tag/v1.6.0-preview.5)。管理器新增 Qwen4 外置 DFlash2 选择与离线转换、原生 Glimmer 后缀预测预设和 `dot2-512`。沿用 preview.4 的引擎与默认设置。**llama.cpp 的 Muse-Glimmer GPU Q8 路径仍有 HIP 超时风险。** 详见[发布说明](RELEASE-NOTES.md)和[引擎及实测说明](THREE-ENGINES.md)。

> **1.5.0 正式版：双后端。** Strata 同步 [v0.1.96-rdna2-hotfix](https://github.com/Kickskii/Strata-gfx1031-fork/releases/tag/v0.1.96-rdna2-hotfix)，保留混合专家扩展；新增 **llama.cpp b13791 / HIP SDK 7.2**，直接运行通用稠密或 MoE GGUF。目标架构均为 `gfx1030 / gfx1031 / gfx1032`。1.5.0 发布时只在 RX 6800 上测试过 QWEN4 MoE。各版验证范围见[发布说明](RELEASE-NOTES.md)。

> **1.4.1 正式版：混合专家量化支持。** 参考 PolyStrata，为现有 RDNA2 引擎增加独立 gate/up 量化类型，包含 `gfx1030 / gfx1031 / gfx1032`，保留原始专家权重、NVFP4 KV、PLE 和 MTP。仅 RX 6800 实机验证，其他两种架构已构建但未实机验证；这是兼容性支持，不代表量化质量或速度提升。使用与限制见 [MIXED-QUANT.md](./MIXED-QUANT.md)。

> **保留实验性 LoRA 支持，默认关闭。** 启动配置页可选择 PEFT / GGUF 适配器并调整强度。采用独立缓存的加载前合并，不是运行时热加载，存在重新量化误差和显存开销。使用与限制见 [LORA.md](./LORA.md)，实测摘要见 [LORA-VALIDATION.md](./LORA-VALIDATION.md)。

[English guide](./USER-GUIDE.md) | [中文说明](./使用说明.md)

**1.3.1 更新：** 参考 KVMem 重做监控：9 个指标卡片、4 条实时曲线、系统/引擎详情、缓存和累计统计、TTFT 请求明细。保留 1.3.0 的中英文自动选择与手动切换、原生输入前缀复用，以及现有 RDNA2 引擎和 NVFP4。完整 KVMem 移植范围见 [缓存说明](./CACHE-PORTING.md)。

面向 AMD RDNA2（RX 6800 / 6800 XT / 6700 XT / 6600 等）的 [Strata](https://github.com/Kickskii/Strata-gfx1031-fork) 独立 Windows 桌面管理器。参考 KVMem Manager 的托盘与监控交互，使用 WPF 单文件 EXE，支持深浅色与跟随系统主题。

## 三步使用

1. 从 [Releases](https://github.com/BelialAtrocious/strata-hybrid/releases/tag/v1.6.0-preview.5) 下载 `strata-hybrid-1.6.0-preview.5.zip` 解压至新目录，或使用 `Setup-x64.exe` 安装。若需测试原生 Glimmer，完全退出管理器，将同版本 `strata-glimmer-1.6.0-preview.5.zip` 解压到 `strata-hybrid.exe` 所在目录，合并 `backend` 文件夹，然后重新打开管理器。
2. 选择**推理后端**：Strata 选择 Qwen4 模型目录，到「工具」页执行一键配置。默认使用 MTP；如需 DFlash2，在「启动配置」切换投机解码，选择已验证的 `.pack` 或[离线转换草稿](使用说明.md)。llama.cpp 和 strata-glimmer 直接选原始 GGUF 第一片。原生 Glimmer 点击「应用后缀预测预设」即可配置 `dot2-1536`，无需草稿模型。
3. 点击**检查配置**、**启动服务**。API 地址默认为 `http://127.0.0.1:8179/v1`，模型名见 `/v1/models`。在已配置 `strata-hybrid` 的 OpenCode 中，两个 Glimmer 后端均选择 `strata-hybrid/muse-glimmer`，Qwen4 选择 `strata-hybrid/qwen4-35b-a3b`。切换前停止当前服务；切换模型后新建会话，避免沿用旧模型的提示和历史。

Strata 的一键配置会自动完成：

- 运行库完整性检查；
- 检测显卡并通过上游 `tune_rocblas` 生成当前显卡（如 gfx1030）的 rocBLAS 标定表；
- 申请大页权限（默认开启，需要管理员授权，首次启用后重新登录生效）；
- 原始 GGUF 分片的分割、Pack 打包、MTP 运行时与专家索引生成（已准备的模型直接识别）；
- 写入配置并执行启动前校验。

## 功能

- **llama.cpp**：原始 GGUF（含多分片）直读、HIP 7.2 GPU offload 或显式 CPU 模式（GPU 层数 `0`）、原生 WebUI、OpenAI 流式 API 与工具调用。默认上下文 8192、KV `f16`；MoE 自动缓存按需开启，稠密模型无需开启。运行时 DLL 与 Strata 隔离，用户无需安装 HIP SDK。
- llama.cpp 使用原生 `/metrics` 均速与累计计数；未提供的 TTFT、请求历史、硬件指标显示 `—`。它不使用 Strata Pack、PLE/MTP 目录、停放缓存或实验 LoRA；相关控件禁用。llama.cpp 的采样默认值需停止后保存，请求仍可自行覆盖。目前仅允许本机监听。
- Strata Fast/Strict 按 hotfix 更新：Strict 保留精确 Wave32、MMQ 和 FP16/rocBLAS 预填充，关闭近似解码及草稿代理。旧 V1 标定表不再视为就绪，升级后需重新标定。

- Strata 默认使用 `nvfp4`，按上游 WDDM 建议禁用 `int8` KV。上下文超过 262144 时自动启用 YaRN，最高 512K。
- 原版 Fast / Strict 预设、RDNA2 内核开关、EXPDEC、PLE、MTP、内存与会话缓存设置。
- 实时监控速度、显存、内存、常驻 KV 与最近请求。
- 配置导入导出（管理器 JSON、原版 `launcher_state.json`、引擎 `run.json`）。
- 模型自动识别、准备 GGUF、设备检测、一致性测试、基准测试、大页工具。
- 主题：跟随系统 / 浅色 / 深色，自动记忆。
- 语言：首次读取 Windows 界面语言；中文系统显示中文，其他系统显示英文。顶部可切换自动 / 简体中文 / English，立即生效并记忆，不改变模型路径和配置值。
- 输入检查点：默认 6 个、间隔 4096 tokens，启用尾部及分散保留；会话 RAM 缓存单独控制，默认仍为 0。最近请求显示引擎实际上报的复用量。
- 精确显示社区量化标识，例如 `GSQ-RCO-IQ3_XXS`。

## 许可与上游

管理器自身代码以 MIT 许可发布，见 [LICENSE](./LICENSE)。

后端引擎、ROCm 运行时、视觉读取器、转换工具与文档来自
[Kickskii/Strata-gfx1031-fork](https://github.com/Kickskii/Strata-gfx1031-fork)
及其中引用的上游项目，遵循各自原始许可，详见发布包内 `backend/LICENSE` 与 [THIRD-PARTY.md](./THIRD-PARTY.md)。
主模型和外置草稿由用户本地提供，发布包不含权重。

## 从源码构建

需要 Windows x64、.NET Framework 4.x（系统自带 `csc.exe`）。在干净工作目录准备上游 ZIP 和 Hybrid 1.4.1 后端（提供 Python 3.12、配置模板与专家配置文件）。导入工具校验 ZIP 的 SHA-256，要求目标目录不存在，不复制模型或用户设置。

```powershell
$old = "$env:LOCALAPPDATA\Programs\Strata Hybrid\backend"
& "$old\runtime\python.exe" -X utf8 .\src\import_rdna2.py "$HOME\Downloads\strata-0.1.96-rdna2-hotfix-windows-x64-hip.zip" $old --mixed-engine "<Strata build>\strata.exe" --patched-source "<Strata source>"
& .\backend\runtime\python.exe -X utf8 .\src\import_llama.py "$HOME\Downloads\llama-b13791-bin-win-cpu-x64.zip" --hip-plugin "<llama build>\bin\ggml-hip.dll"
powershell -NoProfile -ExecutionPolicy Bypass -File .\src\build.ps1
```

原生构建命令见 [engine-patches](engine-patches/README.md)。llama.cpp 使用同版本官方 CPU/服务器程序与自行编译的 HIP 7.2 插件，构建元数据和逐文件哈希见 `backend/llama/BUILD.json`。开发分支还须按 [三引擎说明](THREE-ENGINES.md) 导入 Glimmer。`build.ps1` 同步 Python 启动/适配模块并编译管理器。源码仓库不包含 `backend/`。

preview.5 的附加包需要在固定版本 Glimmer 上按顺序应用并核验[补丁 0002 至 0009](engine-patches/README.md)。打包脚本会比对构建清单与补丁哈希。也可使用 `release.ps1 -GlimmerRuntime <新导入的glimmer目录> -Manager <单独编译的管理器EXE>`，直接从隔离产物读取，保留现有后端和管理器。

生成可直接分发的发布压缩包（排除模型与运行时派生物）：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\src\release.ps1
```

制作完整预发布：安装 Inno Setup 6.7.3，准备 [简体中文翻译](https://github.com/jrsoftware/issrc/blob/is-6_7_3/Files/Languages/Unofficial/ChineseSimplified.isl)，运行 `powershell -NoProfile -ExecutionPolicy Bypass -File .\src\make_release.ps1 -Chinese <ChineseSimplified.isl 路径>`。脚本运行测试，生成主 ZIP、独立附加包、仅含主包的安装程序和 SHA256 校验文件。请使用干净构建目录，避免混入本地数据。

## 目录

| 路径 | 说明 |
|---|---|
| `strata-hybrid/src/Manager.cs` | WPF 入口、表单、状态、托盘、进程树管理 |
| `strata-hybrid/src/Advanced.cs` | 主题、预设、路径、配置导入导出、工具 |
| `strata-hybrid/src/Setup.cs` | 一键配置流程与状态检查 |
| `strata-hybrid/src/Localization.cs` | 语言检测、切换、显示层翻译；保留原始参数值 |
| `strata-hybrid/src/Monitor.cs` | 监控指标、60 点趋势图、资源与缓存统计、空值处理 |
| `strata-hybrid/src/English.json` | 英文翻译表 |
| `strata-hybrid/src/launch.py` | 后端启动、参数映射、模型准备 |
| `strata-hybrid/src/build.ps1` | 编译管理器 |
| `strata-hybrid/src/release.py` | 组装发布压缩包 |
| `strata-hybrid/使用说明.md` | 中文详细说明 |
| `strata-hybrid/USER-GUIDE.md` | English user guide |
| `strata-hybrid/CACHE-PORTING.md` | 原生缓存与完整 KVMem 移植的边界 |

## 测试

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\tests\run.ps1
```

原生缓存集成测试会临时加载本地模型、使用独立端口并占用 GPU / RAM；完成后停止测试服务，不修改现有管理器配置：

```powershell
.\backend\runtime\python.exe .\tests\run_integration.py --output "$env:LOCALAPPDATA\Temp\opencode\strata-cache-test"
```
