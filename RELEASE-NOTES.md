# 1.6.0-preview.5 · Qwen4 外置 DFlash2 与 Glimmer 后缀预测预设

**Windows x64 预发布。** 本版把 preview.4 引擎已有的预测能力接入管理器，新增离线转换、参数校验和预设。三个引擎二进制保持不变。原配置可继续使用，初始默认仍为 Qwen4 MTP 和 Glimmer `standard` / `suffix auto`。

## 下载和升级

1. 主包二选一：`strata-hybrid-1.6.0-preview.5.zip`（解压至新目录）或 `strata-hybrid-1.6.0-preview.5-Setup-x64.exe`（未签名，安装到 Preview 目录，保留已有设置）。两者均含 Strata-Qwen 和 llama.cpp。
2. 需要原生 Glimmer 时，先停止服务并从托盘退出管理器。将 `strata-glimmer-1.6.0-preview.5.zip` 解压到 `strata-hybrid.exe` 所在目录，合并 `backend` 后重启管理器。升级时请同步更新附加包。卸载主包会保留手动添加的文件。
3. 用 `SHA256SUMS-1.6.0-preview.5.txt` 核对上述三个文件。模型、外置草稿和个人配置均由用户自行提供。GitHub 的 Source code 压缩包仅含源码。

## 使用新功能

- **Qwen4**：准备主模型后，在「启动配置 → Qwen4 投机解码」选 `DFlash2`，浏览指定 `.pack`，或用「转换 safetensors…」将 [RadixArk 固定版本](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/e2d573467f835d61d460885e34eb2b0fdd52f187) 的 `model.safetensors` 与同目录 `config.json` 离线转换为新文件。默认窗口 `6`、置信度 `0.35`，与 MTP 设置独立。检查不通过时请核对版本或手动切回 MTP。
- **原生 Glimmer**：选择 `strata-glimmer` 和 Muse-Glimmer GGUF，点击「应用后缀预测预设」。使用 `dot2-1536`、双 `q8_0`、上下文 ≤131072、草稿 `off`、后缀和 CPU FFN `auto`。无需草稿模型。测试新增的 `dot2-512` 时请将 Glimmer 会话缓存设为 `0`。两个 dot2 档均支持长提示占空比。预设保留 `auto` 调速，固定档设为 `30`。

## 验证边界

RX 6800 历史实验中，Glimmer `dot2-512` 在相同的 13546 输入、1024 输出样本上开启后缀后，解码从 37.2 提至 44.5 token/s，请求总时长从 59.55 降至 55.14 秒。Qwen4 SVG 改稿实验中，MTP 与 DFlash2 分别为 151.9 和 179.2 token/s；DFlash2 输出更长，总时长从 76.30 增至 80.60 秒。这些单次对照使用实验引擎，不能代表随包版本或其他任务的速度。未打包实验内核。详见[配置和实测条件](THREE-ENGINES.md)。

发布构建覆盖 `gfx1030 / gfx1031 / gfx1032`，实机记录仅限 RX 6800。**llama.cpp 的 Muse-Glimmer GPU Q8 路径仍有 HIP 超时风险。** 长提示请监测散热，遇到卡顿或 HIP 错误请停止服务并保留日志。

**English:** Choose the portable ZIP or the unsigned installer. Qwen4 now offers external DFlash2 with offline conversion and independent settings. For native Muse-Glimmer, extract the matching optional add-on beside the manager and click **Apply suffix preset**. Both dot2 profiles require drafting off. Keep slot cache at zero for `dot2-512`. Weights are excluded. The engines and defaults are unchanged from preview.4. Historical RX 6800 experiments used separate builds; speed varies by task. The llama.cpp Muse-Glimmer GPU Q8 timeout risk remains. See the [English guide](USER-GUIDE.md) and [中文说明](使用说明.md).

---

# 1.6.0-preview.4 · 原生 Glimmer 后缀预测与长文本复用

**Windows x64 预发布。** 本次原生 `dot2-1536` 使用 `suffix auto`，无需草稿模型。未合并 DFlash2 实验内核或仅面向 gfx1030 的 FFN 试验。Strata-Qwen 和 llama.cpp 引擎沿用 preview.3。

## 下载和升级

1. 主包二选一：`strata-hybrid-1.6.0-preview.4.zip`（解压到新目录）或 `strata-hybrid-1.6.0-preview.4-Setup-x64.exe`（Preview 目录，未签名）。内含 Strata-Qwen 和 llama.cpp。
2. **需要原生 Glimmer 时再下载** `strata-glimmer-1.6.0-preview.4.zip`。先停止服务并从托盘退出管理器，将附加包解压到 `strata-hybrid.exe` 旁，合并 `backend` 文件夹，重新启动管理器。升级时请同时更换附加包。安装程序会保留已有设置，卸载不会删除手动添加的引擎。
3. 通过 `SHA256SUMS-1.6.0-preview.4.txt` 校验上述三个文件。所有包均不含模型。GitHub 的 Source code 压缩包只含源码。

## 使用原生后缀预测

- 选择 `strata-glimmer`，指定 Muse-Glimmer GGUF。全局和滑窗 KV 均设为 `q8_0`，上下文不超过 `131072`，CPU FFN `auto` 或 `0`，预填充 `dot2-1536`，Glimmer 投机解码 `off`，`Suffix lookahead` 选 `auto`。选择此档且旧配置中启用了 DFlash2 时，启动器会提示关闭草稿，避免预填充自动降至 `int8-512`。
- **多轮对话**：将「Glimmer 会话缓存 MiB」设为 `2048`，允许在系统内存中保存文本前缀和滑窗检查点。单卡单槽，可用内存不足时会缩减或停用。默认 `0` 仍可复用当前连续前缀。重启服务后缓存失效。
- **长提示**：固定档默认 `30`，超过 8192 个未缓存文本 token 后分段暂停。RX 6800 可手动选择 `auto`，从 513 个未缓存文本 token 起只读 MSI Afterburner 热点。读数无效或过期时该请求按 30% 运行。不会更改风扇、频率或功耗设置。请自行监测散热，温度异常时停止服务。

## RX 6800 实测

Muse-Glimmer IQ3_XXS，131072 上下文，双 Q8，主机输入嵌入，`dot2-1536`、`suffix auto`、自动调速、2048 MiB 会话缓存。`low`、温度 0.25、top_p 0.95、top_k 20、seed 42。首 token 含思考，排除模型加载。

| 文本请求 | 命中 / 输入 token | 首 token |
| --- | ---: | ---: |
| 126K 合成检索，首次 | 0 / 126403 | 508.792 s |
| 原样重发 | 126402 / 126403 | 0.273 s |
| 切到算术题后返回原文 | 126402 / 126403 | 0.377 s |
| 仅改末尾 | 126378 / 126401 | 0.991 s |

同一轮的三次原文回答一致。另一次冷请求为 536.594 秒。独立的 SVG 任务输入 7284、输出 2311 token，首 token 16.339 秒，解码 44.20 token/s。复用要求前缀一致且缓存可恢复；首次读取新文本仍需完整计算。详见[实测条件与复测命令](THREE-ENGINES.md)。

**验证范围**：三架构 HIP 7.2 构建，实机仅 RX 6800 / gfx1030 文本推理。gfx1031、gfx1032 和图像理解未实测。llama.cpp 的 Muse-Glimmer GPU Q8 路径仍有 HIP 超时风险。发生卡顿或 HIP 错误时请停止推理、保存日志，避免反复重试。

**English:** Install the portable ZIP or the installer, then extract the matching optional `strata-glimmer` ZIP next to the manager. The native `dot2-1536` profile uses suffix prediction with drafting off. Patch 0009 adds optional in-memory text snapshots, sliding-window checkpoints and adaptive prefill pacing. Only RX 6800 has been tested. See [the guide](USER-GUIDE.md).

---

# 1.6.0-preview.3 · 预发布 / Prerelease

## 选择下载文件

- `strata-hybrid-1.6.0-preview.3.zip` 或 `strata-hybrid-1.6.0-preview.3-Setup-x64.exe`：均含 Strata-Qwen 和 llama.cpp。安装版使用独立的 Preview 目录。使用 llama.cpp 运行 Muse-Glimmer 只需主包。
- `strata-glimmer-1.6.0-preview.3.zip`：实验性原生引擎，依赖同版本主包。退出管理器，解压到 `strata-hybrid.exe` 旁并合并 `backend` 文件夹；重启管理器后自动出现 `strata-glimmer` 选项。升级便携版请使用新目录。`dot2-1536` 会校验主包补丁和附加包的引擎哈希。卸载预览版保留手动添加的文件。所有包均不含模型。
- `SHA256SUMS-1.6.0-preview.3.txt`：三个下载文件的 SHA256。

正式版和预览版可以分别安装。切换版本前，请先停止服务并在托盘中退出原管理器。两版共用单实例限制；只关闭窗口可能会重新唤起已运行的版本。

## 模型识别与推理设置

- llama.cpp 从 GGUF 元数据区分 Muse-Glimmer 与 Qwen4-35B-A3B。OpenCode V2 示例和插件见 `src/opencode.example.json`、`src/opencode-strata-hybrid.ts`。插件按 `/v1/models` 核对当前服务。两个 Glimmer 后端都选 `strata-hybrid/muse-glimmer`，换模型后请新建会话。`low / medium / high / xhigh` 对应模板强度 `8 / 32 / 256 / 512`，不限定思考长度。
- 原生 `dot2-1536` 需要全局和滑窗 KV 均为 `q8_0`、上下文 ≤131072、草稿关闭、CPU FFN `auto` 或 `0`。提示使用 INT8 投影和带半精度舍入的注意力，解码使用 FP32 Wave32。关闭曾导致乱码的旧解码路径；增加采样优化、后缀预测验证、窄 Q4_K 投影回退和无损 BF16 嵌入压缩。具体配置和复测方法见[引擎说明](THREE-ENGINES.md)。
- **散热**：原生 `dot2-1536` 超过 8192 个未缓存文本 token 时，默认以 30% 占空比分段暂停，测试配置下每两层暂停一次，等待时间计入首个 token。持续预填充曾令本机显卡热点达到 110°C。此选项不测温；长输入前请确认散热，过热立即停止推理。
- **驱动超时仍有风险**：llama.cpp 已拦截 Muse-Glimmer 的 GPU Q8 KV 与 DFlash2 组合。即便关闭草稿、禁用 SDMA、限制硬件队列并同步 HIP 复制，一轮连续请求仍在第三条卡住。测试守护程序中止了该进程，随后显卡自行恢复。根因尚未确定。遇到卡顿或 HIP 错误，请停止推理，保存日志，避免连续重试。

## RX 6800 实测

Windows，RX 6800 16 GiB，HIP 7.2，Muse-Glimmer 1.5 30B GSQ-RCO IQ3_XXS。双方均配置 131072 上下文、Q8 KV、单并发、CPU 视觉投影、无草稿模型，文本权重全放入显存。llama.cpp b13791 采用 `batch 384 / ubatch 128`、Flash Attention `on`、输入嵌入 `ROCm0`；原生选择 `dot2-1536`、`suffix auto`。这些是本机测试参数，需手动选择。

| 测量项 | strata-glimmer | llama.cpp |
| --- | ---: | ---: |
| 鹈鹕骑自行车 SVG，固定 2048 输出：首个 token | 16.19 s | 19.63 s |
| 同一请求：解码速度 | 45.74 tok/s | 32.17 tok/s |
| 同一请求：总时间 | 60.94 s | 83.25 s |
| 完整 SVG：输出 token / 总时间 | 2622 / 73.67 s | 2807 / 106.81 s |
| 复用提示后首个 token | 0.344 s | 0.437 s |
| 随后六次算术追问 | 6/6 正确 | 首次追问卡住，停止测试 |
| 小说、Python 和方案分析，定长加权解码 | 40.18 tok/s | 32.25 tok/s |

上表原生数据取自调整长提示暂停方式前的候选 R3，均未触发长提示暂停。附加包 R4 的六组数值测试输出与 R3 逐字节一致。完整 SVG 均正常结束并通过 XML 解析，输出长度不同。多任务另起服务，前三项分别截断在 1024、1024 和 768 个输出 token，两边另测的 JSON 排序与求和都正确。llama.cpp 多任务数据取自相同二进制和 HIP 设置的较早测试。原生多任务的热点峰值达到 98°C。

各组使用新服务和同一套 OpenCode 系统提示、11 个工具定义，`low`、温度 0.25、top_k 20、top_p 0.95、seed 42。窗口最小化；桌面负载会影响速度。计时不含加载，解码速度按（完成 token 数 − 1）÷（总时间 − 首个 token 时间）计算，包含思考。定长样本仅用于比较速度。实机仅验证 gfx1030 文本推理；gfx1031、gfx1032 已构建，图像理解与其他显卡未实测。

**接近 128K 的单次检索：** 附加包 R4 在 30% 占空比下处理了 126,403 个未缓存 token，首个 token 用时 1,157.80 秒，总计 **19 分 20 秒**，热点峰值 93°C。早期 llama.cpp 对照为 126,454 个未缓存 token、**7 分 42 秒**，该轮输入嵌入仍在主机，未开启本轮三项 HIP 设置。两边均答对了资料开头的名字和车架颜色。此项使用重复填充文本，不能代表一般的长文本理解能力。考虑到长提示延迟和散热，原生引擎继续单独提供。

**English:** The portable ZIP and the installer include Strata-Qwen and llama.cpp. Exit any running manager from the system tray before switching versions. To test the experimental native engine, extract the matching `strata-glimmer` ZIP next to `strata-hybrid.exe`, merge `backend` and reopen the manager. Native `dot2-1536` improved decoding on RX 6800. Its default cooling pauses made the uncached 126K retrieval take 19 min 20 s, with a 93°C peak hotspot. Monitor temperatures separately. The llama.cpp HIP timeout remains unresolved. See [the guide](USER-GUIDE.md).

---

# 1.6.0-preview.2 · Glimmer 修复候选（仅便携版）

**GitHub Pre-release，仅用于真实任务反馈；不替代 v1.5.0 正式版。下载 ZIP 解压到新目录，不覆盖旧便携版／安装版。本次不提供 Setup 安装包。**

## 本版变更

- 原生 Glimmer：固定 Niko1221/Strata engine0.1.97，纳入精确 `0002` Wave32求和修复及 `0003` Windows独显逐次保留既有WDDM显存余量的最小候选。不修改模型权重／量化容差，不降低原有余量，不含诊断引擎代码。
- 打包的原生EXE SHA-256：`1a14caae7b22f329d905a09ada92ef5e246ceb4e2bf8be9c4dbe146917b39ddc`。所有HIP bundle均含gfx1030/gfx1031/gfx1032，仅RX6800/gfx1030实机验证。
- 独立导入／构建支持显式两补丁来源校验；默认仍要求固定干净源码。打包可读取隔离管理器／Glimmer产物，无需覆盖原始运行目录。
- Kickskii/QWEN4路径和llama.cpp原始HIP插件保留；不把QWEN4专用优化移植到Glimmer，不使用Vulkan。
- 新增[研究与实测报告](MUSE-GLIMMER-RESEARCH.md)，同时提供独立 `.md` 附件；公开源码含数值、注意力、模型回归和来源验证工具，不发布个人设置／原始故障日志。

## 已验证的有界结果

- 400项GEMV＋20项tile、1350项q8注意力CPU参考／图重放检查通过；5项原生协议测试及三架构bundle检查通过。
- 原生最小候选：8K/FP16/无草稿8/8，26.0tok/s，实际重排41/239；8K/双q8/DFlash2 8/8，38.4tok/s，实际重排10/239，均保留约2GiB报告余量。
- 131072配置/双q8/DFlash2/默认图与分片，两个独立进程均8/8，37.9/37.5tok/s；实际最大提示约4.8K。
- 八段累积实模15/15，实际最大提示12976token，35.3tok/s。不是完整128K占用；上述131072配置实际重排0/239，不混作真实重排覆盖。
- 研究阶段103项Python及WPF检查通过；新增隔离打包检查后完整套件104项Python及WPF检查通过。
- 性能为同一提供模型的有界观测，不是严格通用基准；本轮最小候选验证没有新增驱动故障／设备重启。

## 仍然存在的风险

**llama.cpp：历史q8 KV＋DFlash2的HIP驱动崩溃尚未定位根因，也没有在本版声称修复。** 原始DLL后来在原目录、融合开启、一次性只读加载观察下也8/8、约64tok/s；重编译版本仅时间戳3字节不同。因此换构建、时间戳、目录或关闭融合未被确立为必要修复。观察时序、驱动／进程状态等仍有混杂因素，不能把后续通过当作全面稳定。

未验证完整128K、其他两架构实机、复杂视觉、并发和长期真实负载；完整QWEN4 Fast/Strict新版实模回归仍待恢复准备环境。默认参数不因测试成绩自动改成高上下文或开启草稿。初测本次原生修复请选择strata-glimmer，建议先8K/FP16/无草稿，再逐项开启需要的功能。发生驱动超时请停止测试、保存日志并恢复健康，勿反复盲目重试。

---

# 1.6.0-preview.1 · 三引擎预发布（历史发布时记录）

- 保留原有 Kickskii/QWEN4，完善通用 llama.cpp 的原生投机解码、CPU/GPU 视觉及运行参数，新增独立 `strata-glimmer` / HIP SDK 7.2。
- 79 项 Python 测试及 WPF 三引擎界面测试通过；llama.cpp 内置 MTP、CPU/GPU 两种视觉的实际图片请求、两种配置的 WPF 启停检查通过。模型测试仅代表本机 QWEN4 MoE / RX 6800。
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
