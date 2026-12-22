# Input reuse / 输入复用与 KVMem 移植

## 本次完成 / Implemented

当前引擎支持原生前缀检查点，但 1.2.0 的 `launch.py` 显式设置了 `--prompt-cache 0`，本机日志也显示 `0 reused` 与 `0 checkpoints`。1.3.0 通过当前引擎已有接口启用复用，不替换 `backend/bin/strata.exe`、ROCm、RDNA2 内核、模型或 KV 格式。

The existing engine already supports native prefix checkpoints. The 1.2.0 launcher explicitly disabled them with `--prompt-cache 0`. Version 1.3.0 exposes and enables those native controls while preserving the current binary, RDNA2 kernels, model format and NVFP4.

Default arguments / 默认参数：

```text
--prompt-cache 6
--prompt-cache-every 4096
--prompt-cache-tail
--prompt-cache-spread
--conversation-cache-mib 0
--conversation-cache-slots 0
```

输入检查点约 118 MB/个（来自当前引擎 `--help`），6 个约 708 MB，加上元数据。额外停放会话的 RAM 预算仍默认关闭。旧 `manager.json` 不自动重写；新字段在加载时使用默认值，用户保存后才写入。设置 `PromptCache=0` 可以恢复每次从头读取的行为。

Checkpoint memory is approximately 118 MB each according to this binary's help. Conversation parking remains disabled by default. Legacy settings load with the new defaults without an in-place config migration; saving writes the new fields. Set `PromptCache` to `0` to restore the old no-reuse behavior.

## 完整 KVMem：可移植，但不是配置开关 / Full KVMem needs an engine port

### 本机短请求验证 / Local short-request validation

2026-12-22，当前 gfx1030 后端、Qwen4-35B-A3B GSQ-RCO-IQ3_XXS、NVFP4、MTP 窗口设置 2。独立测试服务使用端口 18179，测试后已停止。第二轮测试结果：

| 请求 / Request | 输入 / Input | 实际复用 / Cached | 请求耗时 / Wall time |
|---|---:|---:|---:|
| 首次 / Cold | 787 | 0 | 1.281 s |
| 完全重复 / Repeat | 787 | 782 | 0.219 s |
| 追加对话 / Appended turn | 813 | 793 | 0.265 s |
| 修改原消息末尾 / Edited original tail | 792 | 0 | 1.047 s |

这只证明当前短请求的重复及追加对话能够命中，并非长上下文、工具、视觉或质量的完整验证。修改原消息末尾未命中；不能据此承诺任意公共前缀均可复用。耗时包含生成，不能作为纯预填充加速比。原始日志及 metrics 保存在 `%LOCALAPPDATA%\Temp\opencode\strata-hybrid-reuse-multiturn-20261222`，未放入可分发包。

These short synthetic requests verify actual native reuse for repeated prompts and appended conversation turns only. Editing the original tail missed the cache. This is not long-context, tool, vision or quality qualification. Wall time includes generation and is not a pure-prefill speedup measurement.

对照用户提供的本地 `kvmem-v0.20.poly2/BUILD-INFO.json`，该包基于 PolyStrata `v0.2.20-poly.13`（`7c055a76…`），包含以下互相依赖的修改：

| 部分 / Component | 作用 / Purpose | 当前状态 / Status |
|---|---|---|
| `kvmem-core` | KV archive, paging, transfer/capture kernels, memory budgets | 未移植 / Not ported |
| `engine-runtime` | Lifecycle, working sets, SoloHold/tool refresh, restore/reset boundaries | 未移植 / Not ported |
| `qwen4-kvmem-dmtp` | Native Qwen4 KV planes, QSA index pool, GDN/PLE checkpoints, drafting | 未移植 / Not ported |
| `kvmem-frontend` | Query/turn boundaries, history reuse and monitor protocol | 未移植 / Not ported |
| `kvmem-generic-user-anchor` | Client-independent anchors and tool/history recovery | 未移植 / Not ported |
| Native prefix checkpoints | Exact prefix reuse through existing Strata arguments | 已启用 / Enabled |

关键兼容性问题 / Compatibility constraints:

1. **两套引擎接口不同。** 当前 Strata 使用 native/trunk GGUF、Pack、独立 MTP 和 RDNA2 专用内核；PolyStrata 的原生模型、内存和会话对象不同，不能直接把补丁应用到当前二进制。
2. **必须保存全部状态。** Qwen4 不只有 K/V；还包括 QSA 的索引池/环形状态、GDN 和 PLE 状态以及已接受的 MTP 状态。仅缓存 token 或复制 Python 层会产生错误的续写状态。
3. **本地版本的 KV 限制。** 用户所给 poly2 包的构建信息明确记录 KVMem 下拒绝 `nvfp4`，列出的格式为 FP16/Q8/INT8/FP8 等。不能用它替换当前 NVFP4 后端并声称行为不变。后续上游已有 CUDA NVFP4 进展，但不等于这个本地版本或 RDNA2 HIP 路径已支持。
4. **HIP 打包不等于硬件验证。** 本地包含 gfx1030/1031/1032 编译目标，但不能据此承诺当前 RX 6800 与 GSQ-RCO 量化的长上下文速度和质量。
5. **语义不同。** 原生前缀复用省去重复预填充；KVMem 还限制活跃 GPU 工作集、从 RAM/SSD 召回历史页。启用前者不等于获得后者的长上下文或显存收益。

The engines have different model/session interfaces. A correct port must checkpoint QSA indexing, GDN/PLE recurrent state and accepted draft state along with K/V. The supplied poly2 build explicitly refuses NVFP4 under KVMem; newer upstream CUDA features do not establish support for this local package or AMD RDNA2. Prefix reuse alone does not provide KVMem's bounded working set or page recall.

## 后续可选路线 / Follow-up options

- **保留当前引擎：** 获取与当前二进制严格对应的 C++/HIP 源码与工具链，分阶段实现内存后端适配、完整状态快照和恢复，然后补查询锚点/工具轮次刷新。需要 NVFP4/HIP 专项测试。
- **并列可选后端：** 给管理器新增独立 PolyStrata 适配器，保留现有引擎作为默认与回退。为其使用独立参数、KV 格式、模型准备路径与能力检查；先做相同硬件/量化的实际 A/B 验证。

Either port the native memory adapter into a source-matched Strata build, or add PolyStrata as a separate optional backend. Do not silently replace the working engine. Both require real hardware qualification beyond a successful build.

至少验证 / Minimum qualification: exact repeated prompts, appended turns, edited history, tool results, interleaved sessions, image replacement, MTP accept/reject, RAM pressure, 32K/128K/256K context, real cached-token accounting and retrieval quality. Speed and quality claims must use matched hardware, quantization and workload.

## Sources / 来源

- Local `kvmem-v0.20.poly2/BUILD-INFO.json` and `backends/polystrata/serve/kvmem.py`, `server.py`.
- Current `backend/bin/strata.exe --help` and `backend/launch.py`.
- [KVMem repository](https://github.com/kvmem/kvmem)
- [v0.20.poly2 release](https://github.com/kvmem/kvmem/releases/tag/v0.20.poly2)
- [Current PolyStrata integration documentation](https://github.com/kvmem/kvmem/blob/master/docs/polystrata-integration.md) — this evolves beyond the supplied local release.
