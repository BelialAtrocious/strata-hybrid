# strata-hybrid 1.4.1

## Mixed expert quantization

The existing RDNA2 engine now accepts independent gate/up IQ/K quantization types, preserving the original expert encoding. The release contains `gfx1030 / gfx1031 / gfx1032`; only RX 6800 (`gfx1030`) has been tested on hardware. NVFP4 KV, PLE and MTP remain supported. This is compatibility support, not a model-quality or performance improvement. Extract into a new folder and rerun **Tools → One-click setup** for mixed models. See [MIXED-QUANT.md](./MIXED-QUANT.md) for supported formats and limits.

## Experimental LoRA support

The Launch page has a **LoRA adapter** card: choose a PEFT folder, `adapter_model.safetensors` or a LoRA GGUF; inspect it, enable it and start the service. Scale 1 uses the training scale; scale 0 uses the untouched base. Stop/restart when changing it. Off by default and still experimental in this stable release. This is an approximate load-time merge onto the quantized base, with Q8_0 re-quantization, extra VRAM and disk use; it is not runtime hot-swapping. See [LORA.md](./LORA.md) for supported targets, limitations, examples and rollback, and [LORA-VALIDATION.md](./LORA-VALIDATION.md) for validation. Adapter weights and prepared caches are not bundled. Mixed experts combined with LoRA have not been integration-tested.

[简体中文](./使用说明.md)

A standalone Windows desktop manager for Strata on AMD RDNA2 GPUs, including RX 6800 / 6800 XT / 6900 XT / 6700 XT / 6600.

## Quick start

1. Extract the complete release and run `strata-hybrid.exe`. It detects the adjacent `backend` folder automatically.
2. Under **Launch**, select your model folder containing the original Qwen4-35B-A3B GGUF shards. Under **Tools**, click **One-click setup**.
3. Return to **Launch** and click **Start service**. Wait for **Ready**, then connect an OpenAI-compatible client to `http://127.0.0.1:8179/v1`. Use the model ID from `/v1/models`. If your OpenCode installation already has the provider configured, select `strata-kickskii/qwen4-35b-a3b`.

No model weights are included. Setup prepares the native GGUF, Pack, MTP and expert index from your local source files. It leaves the original weights untouched and requires several GB of additional disk space. Select the source model's matching PLE shard and vision projector when using custom prepared paths.

## Language and appearance

- **Auto (system language)** uses the Windows UI language: Chinese UI locales use Simplified Chinese; all others use English. This is independent of keyboard layout, region and number formats.
- Select **简体中文** or **English** at the top to override detection. Changes apply immediately without restarting the service or resetting unsaved fields.
- The choice is saved in `%LOCALAPPDATA%\strata-hybrid\language.txt`. Return to automatic mode to use the Windows UI language again.
- The theme selector offers **System / Light / Dark**, saved in `%LOCALAPPDATA%\strata-hybrid\theme.txt`.
- Model paths, model names and raw engine logs are not translated. Configuration values remain compatible with older releases, including Chinese on/off values.

## One-click setup

Setup checks runtime files, generates a matching rocBLAS tuning table, requests large-page privileges, prepares the model, then saves and checks the configuration. GPU tuning usually takes 1–2 minutes. Large-page authorization requests administrator approval; sign out and back in to activate it. The manager can start without this optional optimization.

## Inference and settings

- KV formats: `nvfp4` (recommended), `q4_0`, `k8v4`, `fp16`, `fp8`. RDNA2 0.1.96 disables INT8 KV under WDDM. YaRN is automatic above 262144 tokens, up to 524288. Model quantization and KV format are separate settings.
- Fast / Strict presets keep your context and VRAM budgets, but apply their kernel settings and NVFP4. Auto leaves kernel selection to the engine.
- Thinking budget `0` uses backend management. Client reasoning settings take priority over the backend default.
- Saving sampling settings while the service is ready affects subsequent requests. Other launch settings require stopping and restarting the service.
- Import accepts manager JSON, the original `launcher_state.json`, or engine JSON. Exported engine configs contain absolute paths; export again after moving the installation.

## Input-token reuse

Version 1.3.0 enables the **existing native engine's prefix checkpoints**. It does not replace the backend with PolyStrata or implement full KVMem paging/recall.

Under **Advanced → Cache, memory and service**:

| Setting | Default | Meaning |
|---|---:|---|
| Input checkpoints | 6 | Retained native checkpoints; `0` disables prefix reuse |
| Checkpoint interval | 4096 tokens | Checkpoint spacing during prefill; `0` disables periodic checkpoints |
| Keep prompt-tail checkpoint | On | Extra checkpoint near the end at an existing chunk boundary |
| Spread history checkpoints | On | Retain a spread of checkpoints for edited history |
| Conversation cache | 0 MiB | Separate RAM budget for parked conversations; `0` disables parking |
| Conversation cache slots | 4 | Maximum parked conversations when their RAM budget is nonzero |

The engine estimates about 118 MB RAM per checkpoint: approximately 708 MB for six, plus metadata. Reduce to 2–3 on memory-constrained machines. Denser checkpoint spacing trades additional saves for less reprocessing; it is not universally faster. Conversation parking uses additional RAM and can skip snapshots that exceed its budget or memory floor. Try 1024–2048 MiB only when you have enough free RAM and regularly alternate between sessions.

**Monitor → Recent requests → Cached** reports actual engine reuse, not an estimate. Only identical token prefixes can be reused. Editing history, changing tools, removing earlier reasoning, or switching sessions can reduce hits. Caches are lost when the service stops. See [CACHE-PORTING.md](./CACHE-PORTING.md) for migration limits.

## Monitoring, tools and tray

The monitor includes:

- **Nine cards:** decode, prefill, time to first token (TTFT), input-token reuse, logical context, draft acceptance, CPU, system RAM and VRAM.
- **Four trends:** decode, prefill, CPU and RAM across the last 60 samples, approximately one per second. Each chart displays its own scale. Idle speed is zero; missing readings are gaps.
- **System/engine details:** GPU load, temperature, power, available RAM, disk throughput, resident expert counts, expert cache size, last expert hit rate and PCIe expert share, actual engine KV format and limits.
- **Cache/service totals:** parked sessions, cache RAM budget, parks/restores/evictions, requests with input reuse, cumulative token counts, weighted speeds and draft acceptance.
- **Request history:** finish status, input/cached/output tokens, prefill/decode speeds, TTFT, draft acceptance and elapsed time.
- The monitor uses the full window width. Other tabs keep the current-service sidebar; the monitor omits its duplicated port, KV, memory and PID summary. Service status and model name remain in the top title bar.

Cards show the current request while busy and the last completed request while idle. Unavailable current-request results stay `—` rather than showing an unrelated previous request. Stopping the service or losing the monitoring connection marks data as stale. New launches clear trends.

TTFT excludes queueing. Prefill speed uses **fresh tokens / backend prefill time**, including management overhead; it is not a pure-forward compute metric. Weighted speeds use total tokens / total time, not an average of request speeds. Logical context includes input and generated tokens, not GPU-resident KV. Input reuse is not the conversation-cache hit rate.

Hardware counters include other applications. Missing sensors show `—`. If the Windows VRAM fallback is used, it is explicitly labeled **highest adapter dedicated usage**, not service-exclusive VRAM. Separate KVMem overhead is not available from this engine and is not fabricated.

Logs can switch between launcher and engine output. Benchmarks require a ready service and write reports under `backend\bin\logs`.

Closing the window minimizes it to the tray. Double-click the tray icon or run the EXE again to restore it. Stop service to release GPU resources. **Exit** terminates the service process tree started by this manager. Avoid running the original launcher on the same port.

## Build and test

Windows 10/11 x64 and the system .NET Framework 4.x compiler are required.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\src\build.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\tests\run.ps1
```

To generate a redistributable archive without weights or machine-local settings:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\src\release.ps1
```

Output: `../dist/strata-hybrid-1.4.1.zip`. The manager uses the MIT license; bundled engines and runtimes retain their own licenses. See `LICENSE` and `THIRD-PARTY.md`.
