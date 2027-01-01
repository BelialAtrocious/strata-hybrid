# strata-hybrid 1.6.0-preview.5

## Mixed expert quantization

The existing RDNA2 engine now accepts independent gate/up IQ/K quantization types, preserving the original expert encoding. The release contains `gfx1030 / gfx1031 / gfx1032`; only RX 6800 (`gfx1030`) has been tested on hardware. NVFP4 KV, PLE and MTP remain supported. This is compatibility support, not a model-quality or performance improvement. Extract into a new folder and rerun **Tools → One-click setup** for mixed models. See [MIXED-QUANT.md](./MIXED-QUANT.md) for supported formats and limits.

## Experimental LoRA support

For Strata-Qwen, choose a PEFT folder, `adapter_model.safetensors` or a LoRA GGUF on the **LoRA adapter** card. Inspect it, enable it and start the service. Scale 1 uses the training scale; scale 0 uses the untouched base. Restart the service when changing it. This experimental option is off by default. It merges the adapter at load time, with Q8_0 re-quantization and extra VRAM and disk use. See [LORA.md](./LORA.md) for supported targets, limitations, examples and rollback, and [LORA-VALIDATION.md](./LORA-VALIDATION.md) for validation. Adapter weights and prepared caches are not bundled. Mixed experts combined with LoRA have not been integration-tested.

[简体中文](./使用说明.md)

A standalone Windows desktop manager for Strata on AMD RDNA2 GPUs, including RX 6800 / 6800 XT / 6900 XT / 6700 XT / 6600.

## Quick start

1. Install the preview or extract the main ZIP and run `strata-hybrid.exe`. Both include Strata-Qwen and llama.cpp. To test the optional native engine, quit the manager and extract the matching `strata-glimmer` ZIP beside `strata-hybrid.exe`, merging the `backend` folder. Reopen the manager. Muse-Glimmer on llama.cpp works without the add-on.
2. Under **Launch**, select the backend. For `llama.cpp` or `strata-glimmer`, choose the original model GGUF. For `strata`, choose the Qwen4-35B-A3B folder containing the original shards, then click **Tools → One-click setup**.
3. Return to **Launch** and click **Start service**. Wait for **Ready**, then connect an OpenAI-compatible client to `http://127.0.0.1:8179/v1`. Use the model ID from `/v1/models`. If OpenCode has a `strata-hybrid` provider, select `strata-hybrid/qwen4-35b-a3b` or `strata-hybrid/muse-glimmer` to match the loaded model. Start a new session when changing models.

No model weights are included. Strata-Qwen setup prepares the native GGUF, Pack, MTP and expert index from your local source files. It leaves the original weights untouched and requires several GB of additional disk space. Select the source model's matching PLE shard and vision projector when using custom prepared paths.

### Qwen4 with an external DFlash2 draft

1. Prepare the Qwen4-35B-A3B base model as above. Stop the service, then select **Launch → Qwen4 speculative decoding → DFlash2**. **MTP** remains the default (`MtpOn=开启` in existing settings). **Off** is also available.
2. Browse to a matching `.pack`. To create one, obtain the original `model.safetensors` and `config.json` from [this revision of RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/e2d573467f835d61d460885e34eb2b0fdd52f187) and keep them in the same folder. Click **Convert safetensors…**, select the weights, and choose a **new** `.pack` filename. The bundled Python converts the draft offline to Q4_0 (about 387 MiB). The manager fills in the path on success.
3. Start with window `6` (range 2–8) and confidence `0.35` (range 0–1). Click **Check config** before starting. The launcher checks the draft and vocabulary by SHA256 and accepts only the [two specified packs](THREE-ENGINES.md). If verification fails, check the revision and make sure both files are original downloads. HTML pages, Git LFS pointers and reformatted JSON will fail the checks.

DFlash2 uses additional memory and has no automatic fallback to MTP. Switching back to MTP restores its own settings (defaults `3` and `0.5`). The external `.pack` is separate from the base model's `pack/` folder and the GGUF drafts for other backends. Neither conversion nor verification downloads any weights. Check exported configs for local paths before sharing them.

### Muse-Glimmer on RX 6800

To reproduce the RX 6800 16 GiB tests with Muse-Glimmer 1.5 30B GSQ-RCO IQ3_XXS, set context `131072`, one slot, `low` effort, thinking budget `0`, temperature `0.25`, top_k `20`, top_p `0.95`. Prompts, tool definitions, history, reasoning and replies share the context window. Text-only requests can use vision off. Enabling vision requires a matching projector. Stop the service before switching backends.

- **llama.cpp:** `q8_0` KV, batch `384`, ubatch `128`, Flash Attention `on`, speculative decoding `none`. Glimmer input embeddings default to `auto`. With enough free VRAM, `ROCm0` puts the IQ3_XXS input table on the first ROCm device as well. This needs about 2.5 GiB of additional VRAM and may interfere with automatic layer placement. Switch back to `auto` if memory is tight.
- **Driver timeouts:** For Muse-Glimmer on HIP with Q8 KV, the launcher blocks DFlash2 and sets `PAL_DISABLE_SDMA=1`, `GPU_MAX_HW_QUEUES=2` and `AMD_SERIALIZE_COPY=3` only for the llama-server child process. Prompt reuse stays enabled. One run stalled on the third request with all three precautions active and drafting disabled. The cause remains unresolved. If the display stalls or HIP reports a failure, stop the service, save the log and avoid repeated retries.
- **Native add-on:** click **Apply suffix preset** for `dot2-1536`, `q8_0` global and sliding-window KV, drafting `off`, **Suffix lookahead** and CPU FFN `auto`. The preset keeps contexts in the 4096–131072 range, caps longer contexts at 131072, preserves `auto` duty and resets fixed duty to `30`. Check the config before starting. Fresh installs still use `standard` prefill and suffix `auto`. Suffix prediction needs no draft weights. Set it to `0` for a comparison with prediction off.
- **Smaller chunks:** set Glimmer slot cache to `0` before choosing `dot2-512`. Keep both KV types `q8_0`, context ≤131072 and CPU FFN `auto` or `0`. Both dot2 options reject external drafting. For portable upgrades, extract both matching archives into a new folder. Keep `engine-patches/` for verification. Look for `device BF16 embeddings` to confirm the compressed table fits in VRAM. The engine can retain the host table if memory is tight. To remove the add-on, switch to another backend and save, quit the manager and remove only `backend/glimmer/` and `backend/glimmer_support.py`. The main uninstaller leaves manually added files in place.
- **Long prompts:** continuous prefill reached a GPU hotspot reading of 110°C on the test card. Check cooling first. With either dot2 profile, the default 30% duty cycle applies above 8,192 uncached text tokens. The tested single-GPU path pauses every two layers, adding about 2.33 seconds of rest per second of computation. Set `100` to disable pauses. Fixed settings do not monitor temperatures. Stop the service if the GPU overheats.
- **Adaptive pacing and prefix reuse:** the matching manager and add-on support `auto` duty on RX 6800 using read-only Afterburner hotspot data from 513 uncached tokens onward. Missing or stale readings select 30% for the rest of the request. With `dot2-1536` and both KV types set to Q8, set Glimmer slot cache to `2048` MiB for in-memory text conversation snapshots and sliding-window checkpoints. Use `0` to disable the extra cache. Restarting clears snapshots. See [build and test details](engine-patches/README.md).
- **OpenCode:** merge the `strata-hybrid` provider from `src/opencode.example.json` into your existing configuration. The optional `src/opencode-strata-hybrid.ts` plugin checks the served model ID and delegates sampling to the backend. Install it at `~/.config/opencode/plugins/strata-hybrid/index.ts`. Keep the port in both files in sync. Select `strata-hybrid/muse-glimmer` in a new session. `low`, `medium`, `high` and `xhigh` set template strengths 8, 32, 256 and 512. Thinking length varies. `none` maps to `low` for Glimmer.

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
