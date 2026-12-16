<img src="assets/icon.svg" width="64" height="64" alt="">

# PlaSim-JAX

本项目基于 NCAR **LAFT** 智能体自动化迁移工作流（[arXiv:2610.12662](https://doi.org/10.48550/arXiv.2610.12662)），将地球大气环流模式 **PlaSim** 从原版 Fortran 迁移为支持 GPU 加速的纯函数式双精度（FP64）JAX 实现 `plasim_jax`。

**项目定位与最终目标**：本项目已完成 **PlaSim 全套核心及地球系统扩展模块的纯 Python/JAX（FP64）独立移植**，彻底脱离 Fortran 运行时依赖，覆盖：
* **大气、地表与完整海洋/海冰强迫**：谱动力核心、辐射（含日循环与永久季节开关）、表面通量与垂直扩散、对流与降水、陆面与土壤径流，以及完整海洋/海冰模式（混合层、AMIP 给定海温与海冰、Q-flux、牛顿恢复、水平热扩散、多层深海半隐式垂直扩散、积雪/表温及独立永久季节开关）；
* **动态植被、被动示踪物与三维动力海洋**：**SIMBA 动态植被**（诊断 `nveg=1` 与双向交互 `nveg=2`）、**TPCORE FFSL 三维通量型半拉格朗日平流**（网格比湿 `nsela=1, nqspec=0` 及 `jax.vmap` 任意数量 `ntrace` 被动示踪物），以及 **LSG 三维动力海洋与 `cpl` 耦合器**（72×76×22 Arakawa E 网格三维环流与热盐输运，支持 `nlsg=1` 热通量耦合与 `nlsg=2` 直接海温耦合，内置独立打包静态与边界数据）；
* **纯 Python 初始化与气候模拟基础设施**：完整复现 `prolog`、Berger 1978 轨道参数与 `.sra` 地表数据读取，内置地球（含 LSG）与火星 T21/T31/T42 标准数据，支持任意自定义垂直 $\sigma$ 层（含非均匀层）、水行星（Aquaplanet）、火星及潮汐锁定系外行星配置，提供设备常驻在线月/年平均气候态累计、零额外依赖 CF-1.8 NetCDF 导出及全状态无损断点续算（Restart）。

后续将继续探索端到端可微性、参数反演与混合物理-机器学习地球系统建模等方向。

---

## 一、移植流程

整体遵循 LAFT 三阶段自动化迁移与验证思路，并补齐纯 Python 初始化、全地球系统耦合与长期气候模拟基础设施：

1. **参考基线构建**：以原版 Fortran 模式在多分辨率、多强迫及全地球系统（AMIP/多层深海、SIMBA 植被、TPCORE 示踪物、LSG 三维海洋）配置下的冷启动与多年积分结果为基准，建立短期轨迹与长期气候态的双重数值检验标准。
2. **模块拆解与静态分析**：将 PlaSim 拆分为动力核心、辐射、表面通量与垂直扩散、对流与降水、陆面、海洋/海冰、SIMBA 植被、TPCORE 示踪物平流及 LSG 三维海洋与 `cpl` 耦合器等子模块，梳理过程依赖与状态边界。
3. **逐过程迁移与 GPU 验证**：将 Fortran 列优先数组转置为气柱/谱系数最内层连续的 JAX 原生布局，改写为无副作用纯函数与 PyTree 状态（含预打包稀疏/稠密插值与正压求解算子、多示踪物 `vmap` 向量化），逐模块完成双精度数值一致性与无损断点验证。
4. **纯 Python 独立初始化与多配置扩展**：完整重写原版 `prolog` 初始化流程、`.sra` 读取器及 LSG 网格/流函数/耦合矩阵构造，彻底消除对 Fortran 初始化快照的依赖；支持多分辨率、日循环、永久季节、自定义垂直层、全地球系统开关及地球/火星/水行星/潮汐锁定系外行星配置。
5. **全耦合集成、HLO 优化与在线诊断**：组装为设备常驻 `lax.scan` 时间步，通过 XLA HLO 剖析实施预打包勒让德张量（零散射写入）、批量 FFT 融合与 `vmap` 稀疏触发短路优化（LSG 耦合步按 `naomod` 间隔执行），同时在 `lax.scan` 内直接完成月/年平均在线累计、NetCDF 导出与无损断点续算。

---

## 二、计算效率

以下为单块 **NVIDIA Tesla V100（32 GB）** 在双精度 FP64、纯计算（无文件 I/O、360 天/年）模式下的实测表现：

* **单地球混合层海洋积分**：分辨率越高，GPU 并行利用率提升越显著。相比原版单核 Fortran（`-O2`），**T21/L10** 提速约 **16×**（约 3.5 ms/步，模拟 100 年约 **68 分钟**），**T31/L10** 提速约 **36×**（约 4.0 ms/步，模拟 100 年约 **97 分钟**），**T42/L10** 提速约 **57×**（约 4.6 ms/步，模拟 100 年约 **2.2 小时**）；轻量 **T21/L5** 约 2.1 ms/步，模拟 100 年约 **40 分钟**。
* **全耦合地球系统（T21/L10 大气 + LSG 三维动力海洋 + SIMBA 交互植被）**：单地球相对原版单核 Fortran 提速约 **16×**（约 **4.0 ms/步**，模拟 100 年约 **77 分钟**）；单卡 `jax.vmap` 并行 **64 个独立全耦合地球系统** 时聚合吞吐相对单核 Fortran 提速约 **80×**（约 **0.79 ms/步/成员**，折合单成员每 100 模拟年约 **15 分钟**）。
* **多地球并行集合（混合层海洋，`jax.vmap`）**：单卡并行推进多个独立地球成员可充分打满 V100 双精度算力，各分辨率相对原版单核 Fortran 均可实现 **100×–112×** 的聚合吞吐加速（折合单成员每 100 模拟年：T21/L10 约 **11 分钟**、T31/L10 约 **32 分钟**、T42/L10 约 **68 分钟**）。

---

## 三、核心接口

运行前需启用 JAX 双精度模式（设置环境变量 `JAX_ENABLE_X64=1` 或调用 `jax.config.update("jax_enable_x64", True)`），并按 `pip install -e .` 安装本包（仅依赖 `jax` 与 `numpy`）。

### 数据结构

* **`PlasimConfig`**：不可变模型配置，内置 `PlasimConfig.from_resolution(...)`、`PlasimConfig.earth(...)`、`PlasimConfig.earth_lsg(...)`、`PlasimConfig.mars(...)` 与 `PlasimConfig.exoplanet(..., tidally_locked=...)` 等预设工厂，支持 `ndcycle=1`（日循环）、`nperpetual`（永久季节）、`neqsig=1` 或自定义 `sigh`（非均匀 $\sigma$ 层），以及海洋/海冰强迫（`nocean`, `nice`, `nfluko_ocean`, `nfluko_ice`, `nhdiff_ocean`, `nlev_oce`, `dlayer`, `nsnow`, `ntskin`）、动态植被（`nveg=1/2`）、被动示踪物（`nsela=1`, `nqspec=0`, `ntrace`, `ffsl_mfct`, `ffsl_fill`）和 LSG 三维海洋耦合（`nlsg=1/2`, `naomod`）。
* **`PlasimConsts`**（JAX PyTree）：纯 Python `prolog` 生成的时不变静态常量，按配置包含可选扩展常量（`OceanFullConsts`、`VegConsts`、`TpcoreGeom`、`LSGConsts`、`LSGCouplerConsts`）。
* **`PlasimState`**（JAX PyTree `NamedTuple`）：时间步间传递的全部预报状态（谱场、地表与云量、5 层土壤与积雪、海冰与混合层海洋，以及可选的多层深海温度 `oce_deep_t`、`VegState`、`TracerState` 与 `LSGState`，未启用时零额外开销）。
* **`ClimatologyResult`**：包含月平均（`monthly`）、年平均（`annual`）与 12 个月季节循环（`climatology`）的 23 项核心三维/二维诊断场，及高斯面积加权统计方法 `global_summary(gwd)`。

### 主要函数

所有正式接口均直接从 `plasim_jax` 导出：

* **初始化**：`init_plasim(resolution="T21", nlev=10, planet="earth", warmup=True, ...) -> (PlasimConsts, PlasimState)`（也支持传入 `config=PlasimConfig.earth_lsg(...)`）
* **时间推进**：`plasim_step`、`plasim_step_with_diag`、`plasim_run`、`plasim_cold_start_run`
* **在线气候态与 NetCDF**：`plasim_run_mean(state, consts, n_steps)`、`plasim_run_climatology(state, consts, n_years=..., netcdf_path=..., restart_path=...)`、`save_climatology_netcdf`、`global_mean`、`zonal_mean`
* **断点续算**：`save_restart(path, state, consts)`、`load_restart(path) -> (PlasimConsts, PlasimState)`

### 调用示例

```python
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from plasim_jax import (
    PlasimConfig,
    init_plasim,
    load_restart,
    plasim_run,
    plasim_run_climatology,
    save_restart,
)

# 1. 纯 Python 独立初始化（标准地球、全耦合地球系统、被动示踪物、火星、潮汐锁定系外行星）
consts, state0 = init_plasim("T21", nlev=10, warmup=True)
consts_esm, state_esm = init_plasim(config=PlasimConfig.earth_lsg(nveg=2, nlsg=1), warmup=True)
consts_tr, state_tr = init_plasim("T21", nlev=10, nsela=1, nqspec=0, ntrace=4, ffsl_mfct=True, warmup=True)
consts_amip, state_amip = init_plasim("T21", nlev=10, nocean=0, nice=0, warmup=True)
consts_mars, state_mars = init_plasim("T21", nlev=10, planet="mars", warmup=True)
consts_tl, state_tl = init_plasim("T21", nlev=10, planet="tidally_locked", gsol0=1200.0, warmup=True)

# 2. 在线累计多年月/年平均气候态，并自动导出 CF-1.8 NetCDF 与断点文件
state_5y, clim = plasim_run_climatology(
    state0, consts, n_years=5, spinup_months=12,
    netcdf_path="earth_t21_5yr.nc",
    restart_path="earth_t21_yr6.npz",
)
print(clim.global_summary(consts.gwd))  # 全球面积加权平均温度、辐射收支、降水、海冰等

# 3. 从断点无损续算（涵盖全部大气、陆面、植被、示踪物与 LSG 3D 海洋状态，与不中断积分逐比特一致）
consts_r, state_r = load_restart("earth_t21_yr6.npz")
state_next = plasim_run(state_r, consts_r, n_steps=32 * 30)

# 4. 单卡多地球并行集合（jax.vmap，同样原生支持 LSG + SIMBA 全耦合地球系统）
B = 64
ens0 = jax.tree.map(lambda x: jnp.broadcast_to(x, (B,) + x.shape).copy(), state_esm)
ens_out = jax.jit(jax.vmap(lambda s: plasim_run(s, consts_esm, n_steps=320)))(ens0)
```
