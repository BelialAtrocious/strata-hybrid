# strata-hybrid

面向 AMD RDNA2（RX 6800 / 6800 XT / 6700 XT / 6600 等）的 [Strata](https://github.com/Kickskii/Strata-gfx1031-fork) 独立 Windows 桌面管理器。参考 KVMem Manager 的托盘与监控交互，使用 WPF 单文件 EXE，支持深浅色与跟随系统主题。

## 三步使用

1. 解压 [Releases](../../releases) 中的压缩包，双击 `strata-hybrid.exe`。
2. 在「启动配置」选择**模型目录**（例如 LM Studio 下载的 Qwen4-35B-A3B GSQ-RCO-IQ3_XXS 目录），切换到「工具」页点击**一键配置**。
3. 回到「启动配置」点击**启动服务**，就绪后在 OpenCode 选择 `strata-kickskii/qwen4-35b-a3b`。

一键配置会自动完成：

- 运行库完整性检查；
- 检测显卡并通过上游 `tune_rocblas` 生成当前显卡（如 gfx1030）的 rocBLAS 标定表；
- 申请大页权限（默认开启，需要管理员授权，首次启用后重新登录生效）；
- 原始 GGUF 分片的分割、Pack 打包、MTP 运行时与专家索引生成（已准备的模型直接识别）；
- 写入配置并执行启动前校验。

## 功能

- 启动配置可选 `nvfp4` / `q4_0` / `k8v4` / `int8` / `fp16` / `fp8`，上下文最高 512K。
- 原版 Fast / Strict 预设、RDNA2 内核开关、EXPDEC、PLE、MTP、内存与会话缓存设置。
- 实时监控速度、显存、内存、常驻 KV 与最近请求。
- 配置导入导出（管理器 JSON、原版 `launcher_state.json`、引擎 `run.json`）。
- 模型自动识别、准备 GGUF、设备检测、一致性测试、基准测试、大页工具。
- 主题：跟随系统 / 浅色 / 深色，自动记忆。
- 精确显示社区量化标识，例如 `GSQ-RCO-IQ3_XXS`。

## 许可与上游

管理器自身代码以 MIT 许可发布，见 [LICENSE](./LICENSE)。

后端引擎、ROCm 运行时、视觉读取器、转换工具与文档来自
[Kickskii/Strata-gfx1031-fork](https://github.com/Kickskii/Strata-gfx1031-fork)
及其中引用的上游项目，遵循各自原始许可，详见发布包内 `backend/LICENSE` 与 [THIRD-PARTY.md](./THIRD-PARTY.md)。
本仓库不包含任何模型权重；GGUF 由用户本地提供。

## 从源码构建

需要 Windows 10/11 x64、.NET Framework 4.x（系统自带 `csc.exe`）。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\src\build.ps1
```

`build.ps1` 同步 `launch.py` 并编译 `strata-hybrid.exe`。

生成可直接分发的发布压缩包（排除模型与运行时派生物）：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\src\release.ps1
```

## 目录

| 路径 | 说明 |
|---|---|
| `strata-hybrid/src/Manager.cs` | WPF 入口、表单、状态、托盘、进程树管理 |
| `strata-hybrid/src/Advanced.cs` | 主题、预设、路径、配置导入导出、工具 |
| `strata-hybrid/src/Setup.cs` | 一键配置流程与状态检查 |
| `strata-hybrid/src/launch.py` | 后端启动、参数映射、模型准备 |
| `strata-hybrid/src/build.ps1` | 编译管理器 |
| `strata-hybrid/src/release.py` | 组装发布压缩包 |
| `strata-hybrid/使用说明.md` | 中文详细说明 |
