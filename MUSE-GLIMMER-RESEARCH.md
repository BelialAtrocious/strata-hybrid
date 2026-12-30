# Muse-Glimmer / HIP 7.2 研究与实测报告

日期：2026-12-30 · 对应便携预发布：**1.6.0-preview.2**

> **结论与风险先行**：本版包含原生 Glimmer 的 Wave32 数值修复候选和 Windows 独显重排显存余量修复候选。它们已完成下列有界验证，不是全配置稳定性保证。**llama.cpp 的历史驱动崩溃尚未定位根因，本版不宣称修复了它。** 仅提供便携 ZIP，不制作安装包；v1.5.0 继续作为正式版。

## 1. 环境、模型与组件范围

- Windows x64，Radeon RX 6800 / **gfx1030**，驱动 `32.0.21045.35002`，HIP SDK **7.2**。
- 构建含 `gfx1030 / gfx1031 / gfx1032`；后两者仅完成代码对象检查，**没有实机验证**。
- MSVC 14.44.35207、Windows SDK 10.0.26100.0、CMake 4.5.2、Ninja 1.13.2。
- 用户提供的主模型：`Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf`。
- 配套草稿：`dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`。
- 模型权重不修改、不随包发布。结果不能泛化为所有模型、量化或 GPU 的成绩。

| 组件 | 固定来源 / 本版处理 |
|---|---|
| Kickskii / QWEN4 | `42e8b41280aafc6976f1218a01303176905640b5`；保留既有独立混合专家路径，不套用 Glimmer 补丁 |
| llama.cpp | b13791，`fb89eb95f8936e56d5ca22241a37f5cb1075dadb`；保留原始 HIP 插件，不把重编译冒充崩溃修复 |
| 原生 Glimmer | `233fe3b3d56092434d36943ce7128b102cda3534`；engine 0.1.97，加两项最小候选补丁 |

三个后端仍然独立。未移植 QWEN4 专家缓存、Fast/Strict 预设、rocBLAS 标定或其他模型专用近似内核到 Glimmer；GPU 路径不是 Vulkan。

## 2. 原生 Glimmer：输出错误的数值定位

### 现象与定位

原始原生引擎对简单算术也会产生错误或重复输出；关闭 IQ 重排仍然错误，因此不能仅归因于重排。

独立 CPU 参考测试把问题定位到 `hip_dev::wsum32`：在两个小 N、K-split GEMV 分派中，原始 raw DPP/permlanex16 求和在**只有 lane 0 消费结果**时出错。相同数据的全 lane 消费对照通过；无模型微型回归可复现六项失败。具体编译器／ISA 机制尚未证明。

补丁 `engine-patches/0002-glimmer-wave32-reduction.patch` 将此求和替换为 HIP 的 width-32 XOR shuffle；不修改权重、量化尺度、容差或分派阈值。

### 数值验证

- **400 项 GEMV＋20 项 FP16 tile 检查通过**。
- 覆盖提供 GGUF 中的 13 种磁盘类型及其支持的重排类型。
- N 覆盖 32/512/1024/2048/8192；T 覆盖 1/2/4/15。
- 最大相对 RMSE：GEMV 约 `0.0000007`，tile 约 `0.0002134`。
- Q4_K CPU 参考曾遗漏 Q8_1 中保存的原激活 FP16 求和项；按内核实际契约修正参考后消除差异，**没有放宽容差**。

## 3. 原生 Glimmer：IQ 重排的异常降速

在数值修复后，同一旧候选 EXE、8192 上下文、FP16 KV、无草稿、同一八项任务下：

| 重排 | 长解码 | 正确性 |
|---|---:|---|
| 开启 | 7.0 tok/s | 8/8 |
| 关闭 | 24.5 tok/s | 8/8 |

这不是“重排内核本身普遍更慢”：单算子对照中，多数已测重排 GEMV 反而更快。

### 直接观察到的预算问题

独立内存诊断构建显示，一次性、按净增长扣减的重排预算无法持续保留既有 WDDM 余量：DXGI 实际用量增长、预算本身下降后，结束有效可用量仅约 **0.25 GiB**，旧账本却仍认为约 **1.33 GiB** 可用。

在同一诊断构建、相同初始预算／用量下，每次瞬时分配均要求保留**既有 2 GiB 余量**：

| 策略 | 实际重排矩阵 | 结束有效可用 | 长解码 | 正确性 |
|---|---:|---:|---:|---|
| 原策略 | 187/239 | 约 0.25 GiB | 9.8 tok/s | 8/8 |
| 逐次保留余量 | 41/239 | 约 2.00 GiB | 25.7 tok/s | 8/8 |
| 同策略，额外诊断日志关闭的独立复测 | 41/239 | 约 2.00 GiB | 25.4 tok/s | 8/8 |

补丁 `engine-patches/0003-glimmer-wddm-repack-reserve.patch` 仅将该最小检查用于 **Windows 独显**；不降低原有保留量，不更改 UMA／非 Windows 行为，不含诊断开关或额外逐矩阵观察日志。

这支持内存压力解释，但共享 GPU 内存计数本身**不能证明驱动发生了何种驱逐／换页**。补丁也不是对未来外部预算变化的永久驻留保证。7–10→约26 tok/s 是消除异常降速，不是相对正常无重排基线提高三倍。

## 4. 本版实际打包的最小候选验证

下表为最小两补丁源码、显式来源验证、三架构重新构建并导入到新目录后的结果，不以含诊断代码的构建替代。

| 配置 | 检查 | 长解码 | 草稿接受 | 实际重排 |
|---|---:|---:|---:|---:|
| 8192 / FP16 / 无草稿 | 8/8 | 26.0 tok/s | 不适用 | 41/239，+0.70 GiB |
| 8192 / 全局与 SWA 双 q8 / DFlash2 | 8/8 | 38.4 tok/s | 243/259 | 10/239，+0.16 GiB |
| 131072 配置 / 双 q8 / DFlash2，进程一 | 8/8 | 37.9 tok/s | 243/259 | 0/239 |
| 同配置，独立进程二 | 8/8 | 37.5 tok/s | 243/259 | 0/239 |
| 131072 配置 / 双 q8 / DFlash2 / 八段累积上下文 | 15/15 | 35.3 tok/s | 241/266 | 0/239 |

- 默认图和 Split-KV 保持开启；suffix、实验 attention、视觉关闭，草稿测试显式关闭主机选择器。
- 标准八项含：42→43、4471-token 标记提示、三次追问、精确列出 1..80、改写助手历史后的追问。
- 标准 131072 配置测试实际最大提示约 **4792 token**；八段累积测试实际最大提示 **12976 token**，不是完整 128K。
- 累积测试每段128行，提示从1687增长到12686，随后继续长回答与历史回退；标记在各段重复，因此它不是复杂长程召回质量基准。
- 所列最小候选实模测试未出现新的驱动故障或设备重启。
- 某些早期比较与 CPU 编译重叠；速度是有界工作负载观测，**不是严格控制变量或通用性能基准**。
- 131072 配置可用余量不足时，策略会跳过全部重排。**重排已启用，不等于重排内核实际执行。** 表中8192两项才覆盖真实重排路径。

### SWA q8 与图／分片结论的修正

早期曾出现跨滑窗后草稿接受率降到零；关闭分片或改 SWA FP16 的对照通过。但后续**同一旧 EXE、默认图与分片开启**也独立通过，因此这些开关未被确立为必要修复。

独立 q8 注意力 CPU 参考测试含 T=1/2/4/8/16、分片0/1/8/32/64、线性／环形边界、污染 scratch、跨位置／查询变化的重复图重放，**1350 项通过**，最大相对 RMSE 约 `0.0000017781`。这没有证明所有真实数据或整个引擎执行均无问题。

## 5. llama.cpp：60+ tok/s 已观测，但驱动崩溃未修复

### 保留的故障证据

64K 配置、q8 KV、DFlash2，在 max1 与 max3 都曾出现多轮／长解码停顿，最终 HIP `unspecified launch failure`。有的故障后小型新进程 HIP 分配／同步也失败，GPU 持续高占用，需要恢复设备后才能继续。

无草稿 q8、FP16 KV 草稿、原版关闭融合的有界对照都曾通过。但这**不足以证明融合或某个注意力内核是根因**：错误在异步同步调用处上报，不是最先出错内核的直接定位。只关闭转换 scratch 仍复现过故障。MMVQ 分组重排在该版只支持 NVIDIA，在 RX 6800 上本已禁用，不能作为致因解释。

### 为何没有发布“重编译修复”

- 无插桩三架构重建、融合开启、无诊断环境变量时，两个独立进程都8/8，约61.04／63.73 tok/s。
- 但是完整314074112字节 DLL 与原始 DLL **仅 COFF 时间戳的3个字节不同**；全部9个 PE raw section 和163个完整 gfx1030 ELF 相同，其余61个相邻可执行／Python运行文件也相同。
- 随后用**原始字节和时间戳**，在新临时目录、一次性只读 DLL 加载观察下也8/8，62.78 tok/s。
- 再用**原目录、原始 DLL、融合开启**及相同只读观察，也8/8，64.06 tok/s。两次均185/186草稿接受；实际长解码提示6501、最大提示6641。
- 加载路径／磁盘哈希确认实际使用的是原版 DLL；64个共享已加载模块名对应的磁盘哈希相同。临时副本额外加载 `apphelp.dll`，因此不称为完整加载状态完全相同。

**结论：换构建、改时间戳、换目录或关闭融合，都没有被确立为通过测试的必要条件。** 一次性加载观察会改变启动时序；驱动／进程状态、缓存／加载行为、执行竞争等仍是待验证方向，不是已证明根因。历史崩溃有效，后续通过不能抹去故障，也不能作为全面稳定证明。

本版保留原始 llama.cpp HIP 插件；**不声称修复崩溃，也不默认关闭融合来掩盖问题**。所有原生 Glimmer 修复与该问题分开报告。

## 6. 构建来源与重现入口

最小原生候选 EXE SHA-256：

```text
1a14caae7b22f329d905a09ada92ef5e246ceb4e2bf8be9c4dbe146917b39ddc
```

两补丁文件 SHA-256：

```text
0002-glimmer-wave32-reduction.patch
3874c2c26b9d6bcf4174d0c6bc618b1e5db69f4a65c768312ca770024e22573d
0003-glimmer-wddm-repack-reserve.patch
a500d4ff24ee64b0f2e5167ce78dfdfbfb4dcf939ab0c4c48fc581867833d90f
```

保留的原始 llama.cpp `ggml-hip.dll` SHA-256：

```text
1cb7ab047a5ac61989ca07018f793a1be77a84498294f95293ab22aeb9ba1c7f
```

- 固定源码默认仍须干净；`-Wave32Repair` / `--wave32-repair` 只接受精确0002。
- 叠加0003须同时显式选择 `-RepackReserveRepair` / `--repack-reserve-repair`；记录两补丁摘要，拒绝额外 tracked/staged/untracked 引擎／适配器修改，包括被工作区覆盖隐藏的无关暂存内容。
- graphdiag／memorydiag 源码即使使用两个标志也被拒绝，不打进候选引擎。
- 五项原生协议测试通过；每一个 HIP bundle 都检查三架构，导入后756个文件哈希验证通过。
- 诊断及回归源码随仓库和便携包提供，入口见 `engine-patches/README.md`。源码／bundle 检查不能单独证明任意第三方二进制的构建来源，须保留对应本地构建记录。
- 研究阶段完整套件103项 Python＋WPF检查通过；发布打包改动后的最终数量见本版发布说明。
- 公开报告不附个人设置、绝对模型路径、原始对话、设备实例号或恢复日志；详细原始故障证据保留在本地，不打入便携包。

## 7. 真实任务测试建议与尚未验证事项

1. 下载本版完整 ZIP，**解压到新目录**，不要覆盖既有便携版／安装版；模型仍选择用户本地原始 GGUF。
2. 要测试本次修复，请选择 **`strata-glimmer`**，不要误把 llama.cpp 的60+ tok/s当作原生引擎成绩。
3. 先以8192上下文、FP16全局／SWA KV、草稿关闭测试实际任务；再提供匹配 DFlash2 草稿、逐项开启所需配置。测试说明中的设置不是新的管理器默认值。
4. llama.cpp 是独立选择；其 q8＋DFlash2 历史故障仍存在风险。初测可使用已通过的 FP16 KV 对照，但不保证任意任务稳定。
5. 若出现驱动超时、服务挂起或持续异常 GPU 占用，停止测试、保留日志，恢复驱动健康后再继续；不要反复盲目重试。

未验证完整128K实际占用、复杂视觉、多用户并发、所有量化／草稿参数、gfx1031／gfx1032实机、任意长期负载和新版完整 QWEN4 Fast/Strict 实模回归。当前是便携测试候选，不是稳定性承诺。

## English summary

This portable-only prerelease includes two minimal native Glimmer candidates: a CPU-reference-validated Wave32 reduction correction and a Windows discrete-GPU repack guard that retains the existing WDDM reserve on each transient allocation. Native real-model tests pass at about26tok/s without drafting and35–38tok/s with DFlash2; one15-case growth run reaches12976 actual prompt tokens, not full128K. Only RX6800/gfx1030 has been physically tested.

The llama.cpp q8/DFlash2 driver crash is **not root-caused or claimed fixed**. Both original bytes/timestamp in a separate directory and the original directory pass bounded tests with a one-time read-only module snapshot, around63–64tok/s, despite earlier genuine failures. Rebuild/timestamp/path/fusion-disable explanations are not established necessary fixes. Original plugin is retained. No installer is provided; extract to a fresh directory, keep old versions, and treat all results as bounded observations rather than general stability or performance guarantees.
