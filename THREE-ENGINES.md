# 引擎说明 / Engines (1.6.0-preview.5)

## 主包与原生 Glimmer 附加包

主包和安装版均包含 Strata-Qwen 和 llama.cpp。使用 llama.cpp 加载 Muse-Glimmer 时无需附加包。要测试独立引擎，请退出管理器，将同版本 `strata-glimmer-1.6.0-preview.5.zip` 解压至 `strata-hybrid.exe` 所在目录。确认存在 `backend/glimmer/strata-glimmer.exe` 和 `backend/glimmer_support.py`，再启动管理器。附加包依赖主包的 Python 环境。移除时先停止服务，切换回主包引擎并保存，退出管理器后只移走上述 `backend/glimmer` 目录及 `backend/glimmer_support.py`。卸载程序不会删除手动解压的附加包。

升级便携版请使用新目录。preview.5 沿用 preview.4 的三套引擎，打包时核对 `0002` 至 `0009` 的全部 Glimmer 补丁。启用 dot2 时，启动器按 `backend/glimmer/BUILD.json` 核对末尾的 `0008`、`0009` 补丁及原生 EXE 的 SHA256。preview.3 只到 `0008`，仅兼容固定档且额外会话缓存为零的旧配置。构建方式见 [engine-patches/README.md](engine-patches/README.md)。

### Qwen4 外置 DFlash2 / External draft packs

`strata` 读取 `MtpOn`：`开启` 使用原 MTP（窗口 `Spec`、置信度 `Threshold`），`关闭` 保留原无草稿模式，`DFlash2` 使用独立 `QwenDraftPack`、`QwenDraftWindow` 和 `QwenDraftConf`。DFlash2 使用 `drafting=manual`、`--draft-tap block-input`、`--draft-fallback none`、`--suffix-draft 0`、`--spec-min-p 0.4` 和随包 `draft_vocab.bin`，仅在该模式的后端进程设置 `STRATA_POOL_SPIN_US=1000`。启动器检查文件后才准备可选适配器。重新导入运行配置时，`--spec` 与 `--draft-conf` 分别还原到 DFlash2 的窗口和置信度。

固定来源 / Source: [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/e2d573467f835d61d460885e34eb2b0fdd52f187)。输入文件须同目录。以下两个 DF2P v1 包均保留 BF16 选择器，管理器生成 Q4_0。`QwenDraftPack` 请指向单个 `.pack` 文件。

| 文件 / File | SHA256 |
| --- | --- |
| `model.safetensors` | `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d` |
| `config.json` | `62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f` |
| Q4_0 · 405419008 bytes | `b7db0283da0ac68ee28a338876ca71216af285f958b65a2e5af6d4352d6d0476` |
| Q8_0 · 539374592 bytes | `ca3ab1736a53e2be35fce64b853c5d2d54b6bd795eb4cf15d8987c457b8136af` |
| `terminal/data/draft_vocab.bin` | `b1e1d3a7a9e4bf862dcd5923ce661fb59bbd07907e594df5cf86a62ac235cb91` |

从主包目录运行等效的离线转换，输入和输出均用绝对路径。输出文件必须尚不存在。

```powershell
.\backend\runtime\python.exe -I -B -X utf8 -u .\backend\launch.py --prepare-qwen-draft "D:\Draft\model.safetensors" "D:\Draft\Qwen4-DFlash2.q4_0.pack"
```

### RX 6800：预测实验与发布范围

以下为每项一次的历史文本实验，未在本次打包时重跑 GPU。随包 Strata 引擎 SHA256 前缀为 `e258e0308bfd`，Glimmer 为 `54edf3144153`。实验内核和草稿权重未随包分发。

| 任务 | 对照顺序 | 解码 token/s | 请求总时长（秒） | API 输出 token |
| --- | --- | ---: | ---: | ---: |
| Qwen4 SVG 初稿，输入 5120 | MTP → DFlash2 | 148.5 → 161.1 | 42.64 → 35.36 | 5949 → 5279 |
| Qwen4 SVG 改稿，输入 14920 | MTP → DFlash2 | 151.9 → 179.2 | 76.30 → 80.60 | 10492 → 13147 |
| Glimmer 冷输入 13546 | 后缀关 → 开 | 37.2 → 44.5 | 59.55 → 55.14 | 1024 → 1024 |

Qwen4 对照采用实验引擎 `b76e6ddf4c1b`，DFlash2 窗口 6、置信度 0.35。两种模式输出内容和长度不同，改稿时 DFlash2 解码更快但耗时更长。随包 Strata 引擎另一次测试实际接受了 507 个草稿 token 中的 329 个，1024 token 内只有思考内容，不能据此判断成稿质量或复现上表速度。

Glimmer 使用同一实验版 `dot2-512`、Muse-Glimmer 1.5 30B IQ3_XXS、双 Q8、131072 上下文、主机嵌入，`xhigh`、温度 1、top_p 0.95、top_k 64、seed 42。只切换后缀，两次都达到输出上限，正文与含思考的响应哈希均相同。引擎生成 1018 个 token，服务另插入 6 个收尾 token；开启后缀时接受 222/236 个提议。总时长含预填充和收尾，不含模型加载。该样本不能预测其他任务的收益。Glimmer 的选择性 Q4_0 草稿属于另一项实验，本版预设不使用外置草稿。

### 0009：输入复用和自动暂停

同一服务内，连续追问可以复用完全一致且 KV 仍可恢复的 token 前缀。原样重发也要重算最后一个 token。若系统提示、工具定义、模板或思考档位发生变化，开头就可能分叉。命中数见 `usage.prompt_tokens_details.cached_tokens`。

- 设置 `GlimmerSlotCache=2048`，在系统内存中为文本对话和滑窗检查点设置 2 GiB 总预算。仅限单卡单槽、静态双 Q8、`dot2-1536`、上下文 ≤131072、无草稿和 CPU FFN。可用内存预算低于 8 GiB 时关闭，其他情况下最多使用可用预算的一半。查看 `[prefix]` 的实际容量、保存和恢复记录。空间不足会淘汰旧记录或跳过保存。切换服务、重启、异常、显式位置和多模态输入均可能清空缓存。设为 `0` 关闭额外缓存，仍保留原有连续前缀复用。
- `GlimmerLongPrefillDuty=auto` 在满足条件时从 513 个未缓存文本 token 起读取 Afterburner 热点；新样本决定逐层暂停时间。监测缺失、过期或设备不匹配时，本次请求退到 30%。日志 `[pacing]` 列出工作、暂停时间与是否回退。此功能不调风扇、功率或频率，也不替代硬件温控。下文的 8192 阈值适用于固定档。
- 新服务运行 `backend\runtime\python.exe -I -X utf8 tests\run_glimmer_prefix.py --switch` 验证约 16K 的冷请求、重发、切换、返回；加 `--long` 验证约 126K。用 llama.cpp 单次对照时去掉 `--switch`。建议独占 GPU 并监测热点。测试使用固定的模拟资料和 11 个工具定义，不读取对话历史。

#### 0009 与 R4、llama.cpp 的本机复测（2026-12-31）

RX 6800，Muse-Glimmer IQ3_XXS，131072 上下文，双 Q8，单并发，关闭 LoRA、草稿和思考预算。`low`、温度 0.25、top_k 20、top_p 0.95、seed 42。首 token 从发出请求计到流中首个非空思考或正文，排除加载。下列主表两侧均使用主机输入嵌入，原生 `dot2-1536`、`auto`、2048 MiB，llama.cpp `384/128`、Flash Attention 开启。每组各一次，先启动新服务，按规范化请求 SHA256 核对输入；各自模板展开相差 51 个 token。

| 冷请求 | 输入 / 输出 | 首 token | 正文开始 | 总时间 |
| --- | ---: | ---: | ---: | ---: |
| 0009，长检索 | 126403 / 71 | 508.792 s | 510.447 s | 510.776 s |
| llama.cpp，长检索 | 126454 / 70 | 457.075 s | 459.392 s | 459.910 s |
| 0009，完整鹈鹕 SVG | 7284 / 2311 | 16.339 s | 17.836 s | 68.604 s |
| llama.cpp，完整鹈鹕 SVG | 7335 / 2322 | 19.616 s | 21.418 s | 92.792 s |

两侧长检索都答对了名字和颜色。原生首响应多用 11.3%，日志记录 350.343 秒分段工作、156.582 秒主动暂停；工作时间包含同步开销，不能直接换算成无暂停实测。首响应前热点峰值分别为 101°C 和 98°C，风扇最高 1935 和 1933 RPM（Afterburner 和 ADL 热点取高值，转速来自 ADL）。本轮独立测试脚本在 106°C 中止，管理器不含此保护。两份 SVG 均正常结束并通过 XML 解析，生成速度 44.20 / 31.72 tok/s，均超过提示的 1500 token 目标。

- **固定档阈值。** 同一 R4 全显存配置下，30% 档从 8192 到 8193 个未缓存 token，首响应从 18.225 秒变为 60.676 秒；只将后者改成 100% 为 18.431 秒。独立插桩显示 8193 输入时分块内 57.249 秒中睡眠 40.280 秒。0009 的 `auto` 在这两个长度分别为 18.352 / 18.528 秒，均未暂停。散热条件变化时结果会变。
- **连续与跨会话复用。** 0009 在上述长检索后原样重发命中 126402 个 token，首响应 0.273 秒；先切到短算术再返回，命中相同，首响应 0.377 秒，正文 2.035 秒，答案一致。只改末尾命中 126378 个，追加追问命中 126443 个。缓存不跨服务，不能省掉首次读取陌生文本的成本。
- **隔离缓存效果。** R4 和 0009 使用主机输入嵌入、固定 50% 和同一组 16448 输入，冷启动后首响应 68.793 / 68.955 秒；原样重发均命中 16447 个。修改中间记录后命中 0 / 11462 个，首响应 68.736 / 11.978 秒；改掉开头事实，两版均更新答案，随后切走再返回命中 30 / 16447 个，首响应 69.313 / 0.154 秒。中间修改还使新算部分低于固定档暂停阈值。随包脚本简版 16K 不填充到指定长度，本机 16423 输入，切回命中 16422 个。

### 运行与构建

引擎管理参考 [KVMem 的多后端设计](https://github.com/kvmem/kvmem/blob/master/docs/multi-backend.md)：管理器统一处理启动和停止，各后端在自己的进程里加载模型、运行库和 KV 缓存。切换前先停止当前服务。缓存命中数来自当前引擎的 API；不能跨引擎复用，也未移植 KVMem 的 RAM / SSD 活跃 KV 分层。Strata-Qwen 保留 Kickskii 分支的专家缓存、PLE、MTP 和 rocBLAS 标定。原生 Glimmer 的稠密投影和注意力按自身权重布局单独验证，不能直接套用 Qwen 的优化开关。

OpenCode V2：将 `src/opencode.example.json` 的 `providers.strata-hybrid` 合并到已有的 `~/.config/opencode/opencode.json`。按需将 `src/opencode-strata-hybrid.ts` 复制到 `~/.config/opencode/plugins/strata-hybrid/index.ts`。插件检查模型并让后端管理采样参数和输出上限。示例使用本机 8179 端口，Glimmer 上下文 131072；使用其他端口请同时修改两处地址，使用其他上下文时同步更新模型限制。长输入可能需要等待十多分钟，示例将此 provider 的 `headerTimeout` 和 `chunkTimeout` 均设为 1800000 毫秒。切换模型后新建会话。

- 选择与 `/v1/models` 相符的模型。Muse-Glimmer 的 `reasoning_effort` 支持 `low`、`medium`、`high`、`xhigh`，对应模板强度 8、32、256、512。这些数值不限制实际思考 token 数。管理器中的 `none` 对 Glimmer 按 `low` 处理。请求指定档位时优先于默认值。
- RX 6800 上，llama.cpp 的 Muse-Glimmer GPU 路径已拦截 `q8_0` KV 与 `draft-dflash2` 的组合。已测试的配置为 131072 上下文、`q8_0` KV、batch 384、microbatch 128、投机解码 `none`。关闭草稿、检查点、算子融合或单独禁用 SDMA 时仍发生过 HIP 超时。当前启动器保留前缀和检查点复用，仅为该模型的 GPU Q8 服务子进程设置 `PAL_DISABLE_SDMA=1`、`GPU_MAX_HW_QUEUES=2`、`AMD_SERIALIZE_COPY=3`，限制硬件队列数并在复制前后等待完成。[HIP 7.2 环境变量说明](https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.0/reference/env_variables.html)。这些措施可能影响吞吐，超时原因尚未确定。
- llama.cpp 的 `53/53` 层卸载不包括默认映射在 CPU 的输入嵌入表。显存足够时将“Glimmer 输入嵌入”设为 `ROCm0` 可指定 `--override-tensor ^token_embd\.weight$=ROCm0`。本机 IQ3_XXS 的设备权重缓冲区从 9465 MiB 增至 12030 MiB；双 Q8 KV 占约 931 MiB。该选择可能妨碍自动分层，默认 `auto`。CPU 模式和其他架构不应用此选项。
- 构建原生 Glimmer 时，在 `Niko1221/Strata@233fe3b3d56092434d36943ce7128b102cda3534` 依次应用 `engine-patches/0002` 至 `0009`。构建和导入时分别选到 `-PrefixPacing` 和 `--prefix-pacing`，验证所有补丁。`0005` 采用[上游 INT8 内核](https://github.com/Niko1221/Strata/blob/03bfd7fa6b43cb5cde8f060b01ffb526eda0d7b3/engine/src/glimmer/hip/glimmer_rdna2_i8.cuh)和本地调度，MIT 许可随补丁及运行库提供。[完整命令和数值测试](engine-patches/README.md)。
- 原生版 `GlimmerPrefill` 默认 `standard`。其余四档都要求全局和滑窗 KV 设为 `q8_0`，上下文不超过 131072，并关闭 IQ 重排。`fp32-512` 和 `int8-512` 使用 FP32 分块注意力，后者启用 INT8 提示投影。`dot2-1536` 和 `dot2-512` 选择不同的预填充分块，使用带 FP16 舍入的 dot2 提示注意力，均要求关闭外置草稿。`dot2-1536` 手动指定 CPU FFN 层数大于零时仍退回 `int8-512`。新增的 `dot2-512` 要求 CPU FFN `auto` 或 `0`、会话缓存 `0`，条件不满足时直接提示错误。旧版导致乱码的 dot2 解码路径始终关闭，Q8 单步解码沿用 FP32 注意力。
- `tests/build_glimmer_quant_probe.ps1 -AttentionOnly` 编译 FP32 注意力探针，加 `-PromptDot2` 编译独立的预填充探针。两者以 `--prefill` 运行；后者在 CPU 参考中按内核规则对查询、概率和反量化后的 V 做 FP16 舍入，误差门槛保持不变。两种精度的输出可能不同。使用 `-PromptInt8` 单独编译 gfx1030 投影探针，以本地 GGUF 路径为参数运行。
- `0007` 在 `dot2-1536` 档为单步解码启用独立的 FP32 Wave32 内核，按 32 个查询头、2 个 KV 头和 128 维处理 Q8 缓存。17–64 个新增 token 可使用 INT8 短提示投影。用 `-AttentionOnly -Q8Decode` 编译独立探针并带 `--graphs` 运行，覆盖空分片、滑窗、环形缓存和图重放。
- `0008` 在该档为 1–4 个查询使用 FP32 Wave32 解码，针对单、双 token 优化 IQ/K 投影。小 top_k 采样只保留前 k+1 项，遇到影响次序的同分项回退。采样时 `suffix` 可用已有文本预测下一个 token，只有模型采样命中且未结束才采样第二行。此路径要求单卡、无草稿、无惩罚、未启用 ZE，收益随文本重复程度变化。将 `suffix` 设为 `0` 可关闭预测。
- `dot2-1536` 在满足条件的 Windows 独显上复用已结束计算的工作区，并尝试将 BF16 输入嵌入无损压缩后放入显存。每组 256 个数只对指数编码，符号和尾数原样保留；不可压缩的组使用原始值。当前 IQ3_XXS 实测从 2565 MiB 缩至约 1730 MiB。单卡、双 Q8、无草稿、无 CPU FFN、非分页、固定 KV、无 GPU 视觉时才尝试。HIP 和 WDDM 在分配前后均须满足至少 2 GiB 的原有保留量，另留 128 MiB；显存不足会保留主机表。日志出现 `device BF16 embeddings` 表示设备放置成功，仅有 `gpu_emb=1` 也可能是主机映射。桌面占用和预算会变化。
- 长提示占空比 `GlimmerLongPrefillDuty` 除 `auto` 外还有固定档 `30 / 40 / 50 / 60 / 75 / 100`，默认 `30`。两个 dot2 档的固定占空比仅在未缓存文本超过 8192 token 时生效。单卡、无草稿、无 CPU FFN、非分页且当前分块超过 64 个 token 时，每两层暂停一次；其余情况在分块之间暂停。`30` 代表每计算 1 秒累计约暂停 2.33 秒，`100` 表示不暂停。固定档不读取温度，不改驱动、功率或频率设置，也不限制解码。长输入请先确认散热。本机在无间歇长预填充时曾观察到热点 110°C，早期按整块暂停的 40% 测试也触发过 99°C 中止保护。
- 服务就绪后运行 `backend\runtime\python.exe tests\run_pelican.py --backend llama.cpp --output <新目录>`；原生引擎使用 `--backend strata-glimmer`。可用 `--fixture <本地请求.json>` 复用系统消息和工具定义。脚本检查四档模板和流式 SVG，保存计时和正文哈希。完整 SVG 会在追问前单独保存为 `pelican.svg.txt`。先检查内容，再用隔离的图片查看器核对画面。请勿提交含个人信息的请求文件。

各组对照前重启服务，保持请求模板、采样和硬件设置一致。首个 token 可以是思考内容，`answer_s` 单列正文开始时间。流式解码速度按 `(completion_tokens - 1) / (total_s - first_s)` 计算，包括思考。可选参数：

- `--fixed 384` 或 `--fixed 2048`：确认首轮缓存命中为零、出现 SVG 标签并达到指定上限。截断样本只用于计时。
- `--follow-ups`：在完整或定长 SVG 后，复用系统和工具前缀做一句描述和六次算术追问，记录缓存命中并核对答案。没有提供 `--fixture` 时，可共享的前缀通常较短。
- `--varied`：依次计时中文小说、Python 代码、方案分析和 JSON 排序求和。前三项仅检查长度和基本内容，最后一项核对完整答案。脚本不运行生成的代码。
- `--long`：一次无缓存的近 128K 请求，核对资料开头的名字和颜色。中间为重复填充，仅检验单个检索样例。服务需要为回复留出可用上下文。长输入可能持续满载数分钟，脚本本身没有温控功能，请先确认散热和显卡热点温度，过热时立即停止测试。

### RX 6800 早期 R3 / R4 实测与已知故障

本轮采用 Muse-Glimmer 1.5 30B GSQ-RCO IQ3_XXS、131072 上下文、Q8 KV、单并发、无草稿、CPU 视觉投影，实际输入为文本。OpenCode 窗口最小化，两侧共用系统消息、11 个工具定义和用户提示。冷请求不包含模型加载；`low`、温度 0.25、top_k 20、top_p 0.95、seed 42。llama.cpp 使用 `384/128`、Flash Attention `on`、输入嵌入 `ROCm0`；原生使用 `dot2-1536`、`suffix auto`。两侧的文本权重均放入显存。定长 SVG 及其缓存请求后，按进程计的专用 / 共享显存分别为原生 12888 / 120 MiB、llama.cpp 13660 / 128 MiB。

下表中的原生数据测自调整长提示暂停方式前的候选 R3。这些请求均未触发长提示暂停。附加包 R4 的量化、投影、混合图重放、注意力预填充与解码、嵌入共六组测试输出均与 R3 逐字节一致。原生 EXE 的 SHA256 为 `fae572f586973a42e52373b701d5c643184f9cfd1ac39821fb9daac803377165`。

| 请求 | strata-glimmer | llama.cpp b13791 |
| --- | ---: | ---: |
| 鹈鹕骑自行车，固定 2048 输出：首个 token / 总时间 | 16.188 / 60.938 s | 19.625 / 83.250 s |
| 同一请求：生成速度 | 45.74 tok/s | 32.17 tok/s |
| 独立的完整 SVG：输入 / 输出 | 7284 / 2622 | 7335 / 2807 |
| 完整 SVG：首个 token / 正文开始 / 总时间 | 16.156 / 17.578 / 73.672 s | 19.438 / 21.500 / 106.813 s |
| 复用系统提示和工具后的首个 token | 0.344 s | 0.437 s |
| 随后六次算术追问 | 6/6 正确，首个 token 中位数 0.328 s | 第一次追问卡住，停止测试 |
| 中文小说 / Python / 方案分析，固定输出 | 39.51 / 41.31 / 39.62 tok/s | 32.22 / 32.24 / 32.32 tok/s |
| JSON 排序与求和 | 正确 | 正确 |

定长样本只用于比较速度。完整 SVG 均正常结束并通过 XML 解析，两边都超过提示中的 1500 token 目标。多任务单独启动服务，前三项分别在 1024、1024、768 个输出 token 截断，代码未执行；llama.cpp 数据来自同一二进制与同一组 HIP 选项的较早一轮。原生多任务的热点峰值为 98°C。窗口状态、桌面负载、散热和驱动都会影响结果。

**接近 128K 的无缓存检索。** 资料开头指定鹈鹕叫星舟、车架为红色，填入 119,145 个重复文本 token 后提问。两个后端都回答“鹈鹕叫星舟，车架是红色。”这是单个定位样例，不能据此判断对不同长文的理解能力。

| 测试条件 | 输入 / 输出 | 首个 token | 正文开始 | 总时间 |
| --- | ---: | ---: | ---: | ---: |
| 原生 R4，全显存，30% 占空比 | 126403 / 74 | 1157.797 s | 1159.531 s | 1159.860 s |
| 早期 llama.cpp，主机映射输入嵌入 | 126454 / 73 | 459.437 s | 461.937 s | 462.453 s |

R4 本轮启用每两层暂停，热点评估来自 1180 份 Afterburner 采样，峰值 93°C；设备放置后可用预算 2599 MiB。早期 llama.cpp 的三项 HIP 设置还未启用。两轮硬件相同，运行配置不同，时间只作参考。默认散热设置会显著增加长提示等待时间，不能由短提示的解码速度推断长输入性能。

**连续请求仍可能卡住。** 上述 llama.cpp 的完整 SVG 和一句描述均完成。第三个请求卡住时，三项 HIP 环境设置均生效，日志最后记录了 7296 / 7300 个输入 token。显卡连续约 18 秒显示 99% 占用、接近最高核心频率，但功耗和显存频率很低。独立测试程序停止该进程后显卡自行恢复，HIP 写入和读回检查通过。末条日志不足以确定是哪一步发生故障。管理器不包含该测试程序的自动中止逻辑；遇到异常请停止推理并保留日志。

### 为什么选择 llama.cpp 的 384 / 128

早期在本机 131072 上下文、双 Q8、无草稿、默认主机映射输入嵌入的配置下，每组单独启动一次，输入 7335 token，输出上限 384。下列两项均为 llama.cpp 日志读数（tok/s），不与上表的流式计时混用。

| batch | ubatch 96：预填充 / 解码 | ubatch 128：预填充 / 解码 |
| ---: | ---: | ---: |
| 256 | 329.24 / 31.33 | 373.31 / 31.73 |
| 384 | 342.50 / 31.91 | 376.59 / 32.03 |
| 512 | 334.51 / 32.01 | 376.82 / 31.32 |

`384 / 128` 与 `512 / 128` 的预填充差异不到 0.1%，前者这次解码略快。每组只测一次，其他模型、驱动、设备和输入长度可能有不同结果。

### 反馈与复测

请注明显卡、驱动、HIP 版本、GGUF 量化、上下文、两种 KV、预填充档位、是否启用草稿，以及首次请求还是复用前缀后出现问题。原生引擎请附 `device BF16 embeddings` 或主机映射有关日志、`cpu_ffn`、剩余预算和 `Long prefill duty`；llama.cpp 请附实际卸载层数、各设备模型缓冲区与最后完成的请求。请先移除个人路径、提示词、私有工具参数及认证信息。若已出现显示异常或 HIP 超时，不要为了收集更多日志继续触发故障。

## 预发布历史记录（以下为 preview.2 及更早版本）

> **本次仅便携预发布**：已将下述原生两补丁候选纳入preview.2 ZIP，包含[独立研究报告](MUSE-GLIMMER-RESEARCH.md)，不制作安装包、不覆盖既有发布。其余发布时历史表保留并注明边界。llama.cpp原版插件保留，历史崩溃根因仍未定位。源码／最终打包套件104项Python及WPF检查通过；不是正式稳定版。

> **研究结论（2026-12-30，非稳定版）**：下文preview.1发布时验证记录不等于当前状态。用户原始 Muse-Glimmer IQ3_XXS 已在 RX 6800/HIP 7.2 上完成原生错误复现；候选 `0002-glimmer-wave32-reduction.patch` 通过 400 项 GEMV、20 项 tile 和多组实模测试。早先 SWA q8 草稿接受率崩塌在同一旧 EXE 独立重测时未复现，默认 Split-KV／图开启也通过，不能把关闭它们认定为必要修复。注意力 CPU 参考含图重放的 1350 项通过。原生新增分段累积测试 15/15、实际最大提示 **12,976 token**；llama 目前约 6.7K，均非完整 128K／64K 验证。

> **重排内存候选**：原生重排开／关同 EXE 对照均正确，但为 7.0／24.5 tok/s。独立诊断确认一次性显存预算会随 DXGI 用量／预算变化失去原有 2 GiB 余量。最小 `0003-glimmer-wddm-repack-reserve.patch` 只在 Windows 独显逐次保留原有余量；显式第二修复标志须同时选 Wave32 标志，精确验证两补丁。三架构构建、5 项协议测试、隔离导入和 756 文件哈希通过。最小源码 8K／FP16／无草稿 8/8、26.0 tok/s，实际重排 41/239；8K／双 q8／DFlash2 8/8、38.4 tok/s，实际重排 10/239，均报告余量 2.00 GiB。131072／双 q8／DFlash2／默认图与分片两个独立进程均 8/8、37.9／37.5 tok/s；累积实际约 13K 的 15 项测试亦通过、35.3 tok/s。这些 131072 配置测试实际重排 0/239，不能充当重排路径覆盖。最新 103 项 Python 及 WPF 检查通过；尚未部署。

> **llama.cpp 未定位**：原始 DLL 的 64K/DFlash2/q8 在 max1 和 max3 均发生过驱动故障，FP16 及原版关闭融合的对照通过。无插桩三架构重建在融合开启时两次 8/8，但整个 DLL 与原版仅 COFF 时间戳 3 字节不同。进一步使用原始字节／时间戳，在临时目录及原目录、融合开启、一次性只读 DLL 加载观察下也均 8/8，62.78／64.06 tok/s；加载记录确认是原版 DLL。因此换构建、改时间戳、换目录或关闭融合都未被确立为必要修复；观察时序、驱动／进程状态和间歇故障仍未解释。不能宣称已修复；MMVQ 分组重排仅支持 NVIDIA，不应归因为 RX 6800 故障。本轮没有新故障／重启，未改安装、默认值或发布资产，未提交／推送；详见 `verification/muse-fix-investigation.md`。

本版为 GitHub 预发布测试版，不覆盖 GitHub v1.5.0 的文件或替代其正式版地位，建议使用新目录下的便携包测试。三种引擎共用管理器、Python 和进程作业管理，但不共用模型专用参数或 GPU DLL 搜索路径。切换前先停止当前服务；每种引擎的配置独立保留。

| 后端选择 | 用途 | 模型与 API 名称 |
|---|---|---|
| `strata` | Kickskii QWEN4 RDNA2 路径，保留现有混合专家扩展 | 原有 Pack/Native/PLE/MTP；`qwen4-35b-a3b` |
| `llama.cpp` | 通用 GGUF 稠密/MoE；实际架构、量化兼容性以所固定的 llama.cpp 为准 | 按 GGUF 架构使用 `muse-glimmer`、`Qwen4-35B-A3B`，其余回退到 `strata-hybrid` |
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

- 本版 `dot2-1536` 只使用原生后缀预测。其余预填充档保留上游可选的 DFlash2 接口，默认关闭；`draft-k` 为 4/7/8/15。附加包不提供草稿模型或实验优化内核。
- 支持独立的 `suffix` lookahead、CPU 草稿选择器、CPU FFN 分组和会话缓存设置。
- 视觉默认关闭；开启须选择匹配的 mmproj，可选择 `auto/cpu/gpu`。
- RX 6800 实测启用 RDNA2 dot2 attention 后出现乱码，管理器已停用该选项，启动器也会覆盖旧配置中的 `1`。该选项与预填充矩阵乘法补丁相互独立。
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

Glimmer 已完成 HIP 7.2 三架构编译及原生协议测试。**preview.1发布时没有本地Muse权重，因此当时没有实模结论；preview.2已使用用户提供的主模型和DFlash2完成本文开头及研究报告所列有界实测，但视觉和全面投机分布一致性仍未验证。** 模型须由用户提供，不自动下载数十 GB 权重。不能把协议单测当成真实任务、图像质量或一般稳定性证明。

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

## English summary (preview.1 release-time validation)

Testing prerelease with three engines: existing QWEN4 Strata; general-purpose llama.cpp GGUF with native speculative decoding and CPU/GPU vision controls; and an independent upstream Muse-Glimmer HIP engine. All settings and GPU runtime paths are isolated. Glimmer uses its existing RDNA2 kernels, not transplanted Kickskii presets or rocBLAS tuning. It compiled for gfx1030/1031/1032 with HIP SDK 7.2 and passed native protocol tests. No local Muse-Glimmer weights are available, so real-model inference, vision, speculative correctness and performance remain unverified. Do not interpret configurable features as hardware/model validation or a speedup claim. This prerelease does not replace stable v1.5.0; test the portable archive in a new directory.
