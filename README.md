<img src="assets/icon.svg" width="64" height="64" alt="">

# PlaSim-JAX

本项目基于 NCAR **LAFT** 智能体自动化迁移工作流（[arXiv:2610.12662](https://doi.org/10.48550/arXiv.2610.12662)），将地球大气环流模式 **PlaSim** 从原版 Fortran 迁移为支持 GPU 加速的纯函数式双精度（FP64）JAX 实现 `plasim_jax`。

**项目定位与最终目标**：本项目的最终目标是对 **PlaSim 进行完全移植**。目前已完成**完全脱离 Fortran 运行时依赖的独立 Python/JAX 核心版本**，覆盖：
* 谱动力核心、辐射（含日循环与永久季节开关）、表面通量与垂直扩散、对流与降水、陆面与土壤径流、海冰及混合层海洋等核心物理模块；
* 纯 Python 初始化（`prolog`、Berger 1978 轨道参数与 `.sra` 地表数据读取），内置地球与火星 T21/T31/T42 标准边界数据，支持任意自定义垂直 $\sigma$ 层（含非均匀层）、水行星（Aquaplanet）、火星及潮汐锁定系外行星配置；
* 设备常驻在线月/年平均气候态累计、零额外依赖 CF-1.8 NetCDF 导出及无损断点续算（Restart）。

后续将继续补齐 AMIP/Q-flux 强迫、被动示踪物、SIMBA 动态植被及 LSG 三维海洋耦合等剩余模块，并探索端到端可微性。

---

## 一、移植流程

整体遵循 LAFT 三阶段自动化迁移与验证思路，并补齐纯 Python 初始化与长期气候模拟基础设施：

1. **参考基线构建**：以原版 Fortran 模式在多分辨率、多强迫配置下的冷启动与多年积分结果为基准，建立短期轨迹与长期气候态的双重数值检验标准。
2. **模块拆解与静态分析**：将 PlaSim 拆分为动力核心、辐射、表面通量与垂直扩散、对流与降水、陆面、海冰与海洋、辅助修正等子模块，梳理过程依赖与状态边界。
3. **逐过程迁移与 GPU 验证**：将 Fortran 列优先数组转置为气柱/谱系数最内层连续的 JAX 原生布局，改写为无副作用纯函数与 PyTree 状态，逐过程完成数值一致性校验。
4. **纯 Python 独立初始化与多配置扩展**：完整重写原版 `prolog` 初始化流程与 `.sra` 读取器，彻底消除对 Fortran 初始化快照的依赖；支持多分辨率、日循环、永久季节、自定义垂直层及地球/火星/水行星/潮汐锁定系外行星配置。
5. **全耦合集成、HLO 优化与在线诊断**：组装为设备常驻 `lax.scan` 时间步，通过 XLA HLO 剖析实施预打包勒让德张量（零散射写入）与批量 FFT 融合并固化为正式版，同时在 `lax.scan` 内直接完成月/年平均在线累计、NetCDF 导出与断点续算。

---

## 二、计算效率

以下为单块 **NVIDIA Tesla V100（32 GB）** 在双精度 FP64、纯计算（无文件 I/O、360 天/年）模式下的实测表现：

* **单地球全耦合积分**：分辨率越高，GPU 并行利用率提升越显著。相比原版单核 Fortran（`-O2`），**T21/L10** 提速约 **16×**（约 3.6 ms/步，模拟 100 年约 **68 分钟**），**T31/L10** 提速约 **36×**（约 4.0 ms/步，模拟 100 年约 **97 分钟**），**T42/L10** 提速约 **57×**（约 4.6 ms/步，模拟 100 年约 **2.2 小时**）；轻量 **T21/L5** 约 2.1 ms/步，模拟 100 年约 **40 分钟**。
* **多地球并行集合（`jax.vmap`）**：单卡并行推进多个独立地球成员可充分打满 V100 双精度算力，各分辨率相对原版单核 Fortran 均可实现 **100×–112×** 的聚合吞吐加速（折合单成员每 100 模拟年：T21/L10 约 **11 分钟**、T31/L10 约 **32 分钟**、T42/L10 约 **68 分钟**）。

---

## 三、核心接口

运行前需启用 JAX 双精度模式（设置环境变量 `JAX_ENABLE_X64=1` 或调用 `jax.config.update("jax_enable_x64", True)`），并按 `pip install -e .` 安装本包（仅依赖 `jax` 与 `numpy`）。

### 数据结构

* **`PlasimConfig`**：不可变模型配置，内置 `PlasimConfig.from_resolution(...)`、`PlasimConfig.earth(...)`、`PlasimConfig.mars(...)` 与 `PlasimConfig.exoplanet(..., tidally_locked=...)` 等预设工厂，支持 `ndcycle=1`（日循环）、`nperpetual`（永久季节）、`neqsig=1` 或自定义 `sigh`（非均匀 $\sigma$ 层）。
* **`PlasimConsts`**（JAX PyTree）：纯 Python `prolog` 生成的时不变静态常量。
* **`PlasimState`**（JAX PyTree `NamedTuple`）：时间步间传递的全部预报状态（谱场、地表与云量、5 层土壤与积雪、海冰与混合层海洋）。
* **`ClimatologyResult`**：包含月平均（`monthly`）、年平均（`annual`）与 12 个月季节循环（`climatology`）的 23 项核心三维/二维诊断场，及高斯面积加权统计方法 `global_summary(gwd)`。

### 主要函数

所有正式接口均直接从 `plasim_jax` 导出：

* **初始化**：`init_plasim(resolution="T21", nlev=10, planet="earth", warmup=True, ...) -> (PlasimConsts, PlasimState)`
* **时间推进**：`plasim_step`、`plasim_step_with_diag`、`plasim_run`、`plasim_cold_start_run`
* **在线气候态与 NetCDF**：`plasim_run_mean(state, consts, n_steps)`、`plasim_run_climatology(state, consts, n_years=..., netcdf_path=..., restart_path=...)`、`save_climatology_netcdf`、`global_mean`、`zonal_mean`
* **断点续算**：`save_restart(path, state, consts)`、`load_restart(path) -> (PlasimConsts, PlasimState)`

### 调用示例

```python
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from plasim_jax import (
    init_plasim,
    load_restart,
    plasim_run,
    plasim_run_climatology,
    save_restart,
)

# 1. 纯 Python 独立初始化（地球、日循环、火星、潮汐锁定系外行星）
consts, state0 = init_plasim("T21", nlev=10, warmup=True)
consts_dc, state_dc = init_plasim("T21", nlev=10, ndcycle=1, warmup=True)
consts_mars, state_mars = init_plasim("T21", nlev=10, planet="mars", warmup=True)
consts_tl, state_tl = init_plasim("T21", nlev=10, planet="tidally_locked", gsol0=1200.0, warmup=True)

# 2. 在线累计多年月/年平均气候态，并自动导出 CF-1.8 NetCDF 与断点文件
state_5y, clim = plasim_run_climatology(
    state0, consts, n_years=5, spinup_months=12,
    netcdf_path="earth_t21_5yr.nc",
    restart_path="earth_t21_yr6.npz",
)
print(clim.global_summary(consts.gwd))  # 全球面积加权平均温度、辐射收支、降水、海冰等

# 3. 从断点无损续算（与不中断积分逐比特一致）
consts_r, state_r = load_restart("earth_t21_yr6.npz")
state_next = plasim_run(state_r, consts_r, n_steps=32 * 30)

# 4. 单卡多地球并行集合（jax.vmap）
B = 64
ens0 = jax.tree.map(lambda x: jnp.broadcast_to(x, (B,) + x.shape).copy(), state0)
ens_out = jax.jit(jax.vmap(lambda s: plasim_run(s, consts, n_steps=320)))(ens0)
```
