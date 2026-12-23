# LoRA validation / 实测摘要

测试日期：2026-12-23。平台：Windows x64、AMD Radeon RX 6800。

## 已通过 / Passed

- 36 项 Python 单元测试；WPF 中英文、监控、LoRA 控件和配置导入测试。
- PEFT `harness-hub/Qwen4-35B-A3B-pi-adapted`：40 个 QSA 投影，3 组推理冒烟测试。
- PEFT `aicodeking2/PanDesign-1`：310 个投影（QSA、GDN、共享专家），3 组推理冒烟测试。
- 将上述 pi 示例转换为 GGUF LoRA 后，3 组 greedy message 输出与 PEFT 路径一致。
- LoRA 强度 0 与不使用适配器的基座：3 组 greedy message 输出一致。
- 两个适配器相对基础模型在 3 组提示上均有输出变化；这不是模型质量提升的证据。
- 原有保存配置未被测试脚本更改；原引擎 EXE 和 HIP 运行时与 v1.3.1 发布包一致。

测试配置：Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS；NVFP4 KV；上下文 8192；常驻 KV 4096；MTP 窗口 2；关闭视觉；确定性模式；temperature 0；seed 1234；每次最多输出 96 tokens。

示例版本：

| Adapter | Hugging Face revision |
|---|---|
| harness-hub/Qwen4-35B-A3B-pi-adapted | `a611deb0aa902252cea5898bdbef556713887fed` |
| aicodeking2/PanDesign-1 | `1b1cfcf98d16908b9d1491321c9f22dd1c430577` |

测试缓存每个约 3.2–3.6 GiB，取决于目标投影；缓存和适配器权重均不随版本分发。

## 未验证 / Not tested

- 长上下文、图片请求、多用户压力和全面模型质量基准。
- 原生运行时 LoRA、请求级热切换、多 LoRA 叠加。
- 路由专家、router、嵌入、输出 head、MTP 目标层和 DoRA：当前明确不支持。
- 96-token 上限截断了部分代码回答；不把这些冒烟测试当作完整任务成功率或性能基准。

This release uses an **approximate load-time merge onto a quantized base**, not native runtime LoRA. Re-quantization introduces rounding; VRAM, disk use and speed can change. See [LORA.md](./LORA.md) for the exact scope. Raw developer logs and machine-local paths are intentionally not distributed.
