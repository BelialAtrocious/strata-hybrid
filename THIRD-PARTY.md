# 第三方组件

发布压缩包内 `backend/` 来自 [Kickskii/Strata-gfx1031-fork](https://github.com/Kickskii/Strata-gfx1031-fork) 的 `v0.1.75.2-rdna2` 发布与后续热修，包含：

| 组件 | 来源 | 说明 |
|---|---|---|
| Strata 引擎（`bin/strata*.exe`） | Kickskii/Strata-gfx1031-fork，基于 Niko1221/Strata、jstamagal/Strata-gfx1030、fgroo/NoTensorStrata | 遵循仓库内许可 |
| rocBLAS / ROCm 运行时 | AMD TheRock | 遵循 ROCm 许可 |
| `tune_rocblas.exe`、`StrataLauncher.exe` | Kickskii/Strata-gfx1031-fork | 上游热修 |
| 转换工具与服务器（`terminal/`） | Kickskii/Strata-gfx1031-fork | 遵循仓库内许可 |
| Python 运行时 | Python Software Foundation | PSF License |

完整许可文本见发布包 `backend/LICENSE` 及 `backend/runtime/LICENSE.txt`。

strata-hybrid 管理器自身以 MIT 许可发布，见 `LICENSE`。
