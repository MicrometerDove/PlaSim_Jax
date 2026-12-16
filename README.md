<img src="assets/icon.svg" width="64" height="64" alt="">

# PlaSim-JAX

本项目基于 NCAR **LAFT** 智能体自动化迁移工作流（[arXiv:2610.12662](https://doi.org/10.48550/arXiv.2610.12662)），将地球大气环流模式 **PlaSim** 从原版 Fortran 迁移为支持 GPU 加速的纯函数式双精度（FP64）JAX 实现 `plasim_jax`。

**项目定位与最终目标**：本项目的最终目标是对 **PlaSim 进行完全移植**。目前已完成**完全脱离 Fortran 运行时依赖的独立 Python/JAX 核心版本**，内置纯 Python 初始化流程（`prolog`、Berger 轨道参数与 `.sra` 地表边界场读取）与 T21/T31/T42 标准地球边界数据，完整覆盖谱动力核心、辐射、表面通量与垂直扩散、对流与降水、陆面与土壤径流、海冰及混合层海洋等核心模块，并支持任意自定义垂直层数与解析水行星（Aquaplanet）配置。后续将继续补齐 SIMBA 动态植被、LSG 三维海洋耦合及标准气候态输出诊断等可选扩展模块，以实现 PlaSim 的全面迁移。

---

## 一、移植流程

整体遵循 LAFT 三阶段自动化迁移与验证思路，并补齐了纯 Python 初始化以实现完全独立运行：

1. **参考基线构建**：以原版 Fortran 模式在多分辨率下的冷启动与稳态积分轨迹为基准，建立数值等价性与误差边界检验标准。
2. **模块拆解与静态分析**：将 PlaSim 拆分为动力核心、辐射、表面通量与垂直扩散、对流与降水、陆面、海冰与海洋、辅助修正等子模块，梳理过程依赖与只读/可变状态边界。
3. **逐过程迁移与 GPU 验证**：将 Fortran 列优先数组转置为气柱/谱系数最内层连续的 JAX 原生布局，改写为无副作用的纯函数与 PyTree 状态，逐过程完成数值一致性校验。
4. **纯 Python 独立初始化与多分辨率泛化**：完整重写原版 `prolog` 初始化流程（高斯网格与勒让德多项式、垂直 $\sigma$ 坐标与半隐式矩阵、Berger 1978 轨道参数、`.sra` 地表边界数据解析与冷启动 `nkits` 预热），消除对原版 Fortran 初始化快照的依赖，并支持 T21/T31/T42 及自定义层数与水行星配置。
5. **全耦合集成与 HLO 优化**：将全部核心组装为设备常驻的 `lax.scan` 全耦合时间步，通过 XLA HLO 剖析实施预打包勒让德张量（零散射写入）与批量 FFT 融合，并将优化后的实现直接固化为唯一正式版。

---

## 二、计算效率

以下为单块 **NVIDIA Tesla V100（32 GB）** 在双精度 FP64、纯计算（无文件 I/O、360 天/年）模式下的实测表现：

* **单地球全耦合积分**：分辨率越高，GPU 并行利用率提升越显著。相比原版单核 Fortran（`-O2`），**T21/L10** 提速约 **16×**（约 3.6 ms/步，模拟 100 年约 **68 分钟**），**T31/L10** 提速约 **36×**（约 4.0 ms/步，模拟 100 年约 **97 分钟**），**T42/L10** 提速约 **57×**（约 4.6 ms/步，模拟 100 年约 **2.2 小时**）；轻量 **T21/L5** 约 2.1 ms/步，模拟 100 年约 **40 分钟**。
* **多地球并行集合（`jax.vmap`）**：利用 `vmap` 在单卡同时推进多个独立地球成员可充分打满 V100 双精度算力，各分辨率相对原版单核 Fortran 均可实现 **100×–112×** 的聚合吞吐加速（折合单成员每 100 模拟年：T21/L10 约 **11 分钟**、T31/L10 约 **32 分钟**、T42/L10 约 **68 分钟**）。

---

## 三、核心接口

运行前需启用 JAX 双精度模式（设置环境变量 `JAX_ENABLE_X64=1` 或调用 `jax.config.update("jax_enable_x64", True)`），并按 `pip install -e .` 安装本包（依赖 `jax`、`numpy`）。

### 数据结构

* **`PlasimConfig`**：不可变模型配置（分辨率、垂直层数、时间步长、轨道/辐射/对流/扩散开关及水行星选项），通过 `PlasimConfig.from_resolution("T21", nlev=10, ...)` 自动匹配对应分辨率的默认物理调优参数。
* **`PlasimConsts`**（JAX PyTree）：由纯 Python `prolog` 生成的时不变静态常量，包含垂直坐标、半隐式求解矩阵、预打包勒让德变换张量、海陆/冰川/植被掩码及逐月气候反照率等。
* **`PlasimState`**（JAX PyTree `NamedTuple`）：时间步间传递的全部预报状态，包含步数计数 `nstep`、三时间层谱场（散度、温度、涡度、比湿、气压）、地表与云量场、5 层土壤与积雪场、海冰与混合层海洋状态。

### 主要函数

所有正式接口均直接从 `plasim_jax` 导出：

* `init_plasim(resolution="T21", nlev=10, warmup=True, ...) -> (PlasimConsts, PlasimState)`：完全基于内置 `.sra` 地表数据与纯 Python `prolog` 生成初始常量与状态；`naqua=1` 时无需任何地表文件即可启动解析水行星配置。
* `plasim_step(state, consts) -> PlasimState`：JIT 编译的单步全耦合推进。
* `plasim_step_with_diag(state, consts) -> (PlasimState, dict)`：单步推进并返回格点诊断字典（含 `dt`, `dq`, `du`, `dv`, `dp`, `dswfl`, `dlwfl`, `dshfl`, `dlhfl`, `dprc`, `dprl`, `dprs`, `dcc`, `dql`）。
* `plasim_run(state, consts, n_steps) -> PlasimState`：基于 `lax.scan` 的设备常驻多步积分，全程零主机同步。
* `plasim_cold_start_run(state_raw, consts, n_steps) -> PlasimState`：自动执行冷启动 `nkits` 变步长预热并完成指定步数积分。

### 调用示例

```python
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from plasim_jax import init_plasim, plasim_run, plasim_step_with_diag

# 1. 纯 Python 独立冷启动初始化（支持 "T21" / "T31" / "T42"，无需 Fortran）
consts, state0 = init_plasim(resolution="T21", nlev=10, warmup=True)

# 2. 单地球多步积分（例如 320 步 = 10 天）
state_10d = plasim_run(state0, consts, n_steps=320)

# 3. 单步推进并读取格点诊断场
next_state, diag = plasim_step_with_diag(state_10d, consts)
t_surf_mean = float(jnp.mean(diag["dt"][-1]))  # 全球平均地表温度 (K)

# 4. 多地球并行集合模拟（例如单卡并行 64 个成员）
B = 64
ens_state0 = jax.tree.map(lambda x: jnp.broadcast_to(x, (B,) + x.shape).copy(), state0)
run_ens = jax.jit(jax.vmap(lambda s: plasim_run(s, consts, n_steps=320)))
ens_state_10d = run_ens(ens_state0)

# 5. 切换更高分辨率或解析水行星模式
consts_t42, state_t42 = init_plasim(resolution="T42", nlev=10, warmup=True)
consts_aqua, state_aqua = init_plasim(resolution="T63", nlev=10, naqua=1, warmup=True)
```
