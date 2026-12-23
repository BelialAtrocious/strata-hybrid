# LoRA 实验功能 / Experimental LoRA support

**自 1.4.0 预发布版引入，1.4.1 正式版保留；LoRA 仍为实验功能，默认关闭。混合专家与 LoRA 同时启用尚未集成测试。**

## 怎么用

1. 运行本目录的 `strata-hybrid.exe`。原来的模型、参数和 NVFP4 后端保持不变。
2. 「启动配置」下方新增 **LoRA 适配器**。选择 PEFT 目录，或选择 `adapter_model.safetensors` / LoRA `.gguf` 文件。
3. 点击「检查 LoRA」可检查文件、目标层、形状和参数。检查只读，不加载 GPU，也不生成模型缓存。
4. 将「启用 LoRA」改为「开启」，强度先用 `1`。点击「启动服务」，首次会自动生成独立缓存，日志可查看进度。
5. 换适配器或强度时先停止服务，再重新启动。关闭 LoRA 或把强度设为 `0` 可回到原模型。

**默认关闭，没有自动选择或启用测试用的适配器。** 原来保存的 `manager.json` 未被迁移或覆盖。强度范围为 `-8` 到 `8`；`1` 已包含训练的 `alpha/rank`（rsLoRA 为 `alpha/sqrt(rank)`），不必手工再乘一次。负强度属于实验用法。

以下两个公开示例已用于实机测试。**发布包不附带适配器权重**，请从文末的原作者页面下载，再选择本机下载目录：

- `Qwen4-35B-A3B-pi-adapted`：40 个 QSA 投影，约 26 MiB。
- `PanDesign-1`：310 个投影，含 QSA、GDN 与共享专家，约 323 MiB。

这些适配器由各自作者发布，并非本项目训练；使用受原作者许可约束，请阅读其模型卡。测试使用的精确版本见 [LORA-VALIDATION.md](./LORA-VALIDATION.md)。测试只证明可以加载、运算并完成简单推理，不代表它们在所有任务上都有质量提升。

## 实际实现与限制

这次实现的是**加载前合并缓存**，不是原生运行时 `y += scale * B @ A @ x`，也不是训练功能。

- 合并目标：`dequantize(当前量化基座) + strength * alpha/rank * B@A`。
- 被修改的量化投影重新编码为 **Q8_0**；原本在 Pack 中为 BF16 的投影保留 BF16，并写入 Pack 的独立副本。
- **存在额外量化/舍入误差**，不等价于在 FP16 原始基座上训练、合并，再重新量化；也不与原生运行时 LoRA 数值完全相同。小 delta 可能因舍入消失。
- Q8_0 相比原来的低比特投影通常占用更多显存，专家缓存的可用空间会相应减少，速度也可能变化。没有承诺无性能损失。
- 不更换 `strata.exe`、ROCm、NVFP4 KV、RDNA2 内核或 MTP 程序。MTP 仍用原草稿模型，由适配后的主模型验证；接受率可能变化。
- 无逐请求选择、热卸载、多个 LoRA 叠加；`lora:false` 等请求字段不是本实验版的切换方式。切换必须重启服务，避免基础模型和适配模型的 KV/检查点混用。
- 目前面向已准备好的 **Qwen4-35B-A3B / qwen4exp** 基座。要求「Native 同时用于 Dense」开启。不是任意模型的通用 LoRA 运行器。

### 支持的目标

| HF/PEFT 目标 | GGUF 目标 |
|---|---|
| `self_attn.q_proj/k_proj/v_proj/o_proj` | `attn_q/attn_k/attn_v/attn_output` |
| `linear_attn.in_proj_qkv/in_proj_z/out_proj` | `attn_qkv/attn_gate/ssm_out` |
| `linear_attn.in_proj_a/in_proj_b` | `ssm_alpha/ssm_beta` |
| `mlp.shared_expert.gate_proj/up_proj/down_proj` | `ffn_gate_shexp/ffn_up_shexp/ffn_down_shexp` |

PEFT 的 GDN value-head 从 HF grouped 排列重排为 GGUF tiled 排列：输出行排列作用于 B，输入列排列作用于 A；不改变 rank 轴。已经转换过的 GGUF LoRA 不再重排。

PEFT 支持 F32/F16/BF16 safetensors、普通 LoRA、rsLoRA、rank/alpha patterns 与分片索引。直接选择 safetensors 文件时，旁边必须存在 `adapter_config.json`；不读取 pickle `.bin`，不加载远程代码。

GGUF 要求 `general.type=adapter`、`adapter.type=lora`、`general.architecture=qwen4exp` 和 `adapter.lora.alpha`，矩阵命名为 `blk.N.<target>.weight.lora_a/lora_b`。不支持的张量会逐项报错，不会只加载其中一部分。

**明确拒绝**：路由专家 LoRA、router、嵌入、lm_head、MTP 层、DoRA、带 bias 的 LoRA、modules_to_save、aLoRA、QALoRA、fan_in_fan_out、层复制、Hadamard-folded 基座、含 extra.bin 的非独立 Pack 等。维度相同不保证训练基座语义匹配，仍需选择为同一基座训练的适配器。

## 缓存和回退

缓存位于 `backend/lora-cache/<指纹>/`，可点击「打开 LoRA 缓存」查看。

- 缓存包含一份 `pack/dense.bin`、必要索引、层投影 `dense.gguf` 和 `manifest.json`，不复制模型专家或 PLE 大表。
- 每个适配器/强度组合约占数 GiB，实际取决于修改的投影。更改代码、适配器、强度、基座/Pack 路径或文件状态会生成新缓存。
- 指纹包含适配器完整 SHA256、实现/工具 SHA256、Pack 索引 SHA256、基座和 Pack dense 的路径、大小及修改时间。**没有每次重算 15 GB 原模型的完整哈希**；手工在保留大小和时间戳的同时修改基座会绕过这部分输入状态检查，不要这样修改模型。
- 已生成缓存中的权重/索引每次使用前都会校验 SHA256。损坏缓存明确拒绝加载，而不是默默回落到基础模型。
- 构建期间使用进程锁和独立 `.partial-*` 目录，完成后才原子发布。不使用硬链接写回源文件。
- 可以在**停止服务和所有准备任务后**删除生成的缓存子目录以释放空间；原模型、原 Pack 和适配器目录不要删除。意外强制终止后可能留有 `.partial-*` 目录，停止相关任务后可删。
- 强度 `0` 不生成缓存、不重新量化，直接使用原始模型路径。禁用 LoRA 时甚至不会导入适配器处理模块。

通常只需关闭 LoRA 后重启服务即可回到基础模型；无需恢复或重建模型。如需回退管理器，请另行解压 v1.3.1 Release，不要覆盖当前目录里的配置、模型或缓存。发布包不含开发者的本地备份。

## 验证

普通测试：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\tests\run.ps1
```

测试覆盖 A/B 合并与 NumPy 参考、BF16 Pack 写入、GDN 5 类重排、PEFT/GGUF 一致、零强度、缓存身份/完整性、文件损坏、DoRA 等拒绝、非有限值、分片路径越界、进程锁、磁盘不足和失败清理。WPF 测试覆盖中英切换、原始路径不被翻译、LoRA 参数保留和配置导入不重复合并。

实机测试需要 GPU 和可用内存，会启动并最终停止独立 loopback 服务；不会更改保存的管理器配置：

```powershell
.\backend\runtime\python.exe .\tests\run_lora_integration.py --output "$env:LOCALAPPDATA\Temp\opencode\lora-test" --adapter .\adapters\PanDesign-1
```

实测摘要及未验证项见 [LORA-VALIDATION.md](./LORA-VALIDATION.md)。不包含长上下文、图片、模型质量基准或多用户压力测试。开发者的原始日志、带本机路径的 JSON、缓存和配置不随版本发布。

## 调研与示例来源

- 上游 LoRA 需求与公开适配器示例：<https://github.com/Niko1221/Strata/issues/8232>
- 原生运行时方案及覆盖范围（未直接合并进本地引擎）：<https://github.com/Niko1221/Strata/pull/9065>
- PEFT QSA A/B 格式参考：<https://github.com/stdray/Strata/blob/6fb022c51c910c9815dfcd37ac2b590e7204b386/tools/peft_lora_to_gguf.py>
- GDN 重排依据：Kickskii/Strata-gfx1031-fork 中 vendored llama.cpp converter 的 `_LinearAttentionVReorderBase`；上游 <https://github.com/ggml-org/llama.cpp/blob/master/conversion/qwen.py>。
- 当前引擎的 NativeDense / Pack 读取机制：<https://github.com/Kickskii/Strata-gfx1031-fork>，保留其及上游 MIT 许可。
- 示例：<https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted>；<https://huggingface.co/aicodeking2/PanDesign-1>。

---

## English summary

Open the new **LoRA adapter** card under **Launch**, choose a PEFT folder (or safetensors/GGUF LoRA), inspect it, enable it, and start the service. Scale 1 uses its training scale; scale 0 uses the untouched base. Stop/restart to change adapters. The original model and saved settings have not been migrated or overwritten.

This is an **approximate load-time merge onto the quantized base**, not native runtime LoRA or training. Adapted quantized matrices become Q8_0; packed BF16 projections remain BF16. Rounding, increased VRAM/cache disk use and speed changes are expected. Supported targets are QSA q/k/v/o, GDN qkv/z/a/b/out and shared-expert gate/up/down for Qwen4-35B-A3B. Unsupported tensors/options fail rather than being ignored. No hot-swap, per-request adapter switching, stacking, routed-expert/head/embedding adapters or DoRA. Cache data lives in `backend/lora-cache`; delete generated cache folders only after stopping the service and preparation tasks.
