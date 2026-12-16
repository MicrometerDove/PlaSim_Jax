"""Device-resident online climatology accumulation for PlaSim-JAX.

Accumulates monthly and annual mean diagnostics directly inside ``lax.scan`` on
the accelerator (zero host synchronization per timestep and O(1) memory with
respect to integration length), with optional CF-1.8 NetCDF export and restart
checkpointing.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Dict, Optional, Tuple, Union
import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

from .state import PlasimConsts, PlasimState
from .step import _plasim_step_impl, plasim_run

jax.config.update("jax_enable_x64", True)

# Canonical 3D and 2D diagnostic field names accumulated online
DIAG_3D_NAMES = ("ta", "hus", "ua", "va", "cl")
DIAG_2D_NAMES = (
    "ts", "ps", "pr", "prc", "prl", "prs",
    "rsnt", "rsns", "rlnt", "rlns", "hfss", "hfls",
    "sic", "sit", "sst", "snd", "alb", "mrso",
)


def _extract_step_diag(state: PlasimState, diag: Dict[str, jax.Array], nlev: int) -> Dict[str, jax.Array]:
    """Extract canonical physical diagnostic fields from one timestep (flat ``nhor`` layout)."""
    return {
        "ta":   diag["dt"][:nlev, :],
        "hus":  diag["dq"][:nlev, :],
        "ua":   diag["du"][:nlev, :],
        "va":   diag["dv"][:nlev, :],
        "cl":   diag["dcc"][:nlev, :],
        "ts":   diag["dt"][nlev, :],
        "ps":   diag["dp"],
        "pr":   (diag["dprc"] + diag["dprl"]) * 1000.0,
        "prc":  diag["dprc"] * 1000.0,
        "prl":  diag["dprl"] * 1000.0,
        "prs":  diag["dprs"] * 1000.0,
        "rsnt": diag["dswfl"][0, :],
        "rsns": diag["dswfl"][nlev, :],
        "rlnt": diag["dlwfl"][0, :],
        "rlns": diag["dlwfl"][nlev, :],
        "hfss": diag["dshfl"],
        "hfls": diag["dlhfl"],
        "sic":  state.dicec,
        "sit":  state.diced,
        "sst":  state.oce_ysst,
        "snd":  state.dsnow,
        "alb":  state.dalb,
        "mrso": state.dwatc,
    }


def _zero_acc(cfg) -> Dict[str, jax.Array]:
    z3 = jnp.zeros((cfg.nlev, cfg.nhor), dtype=jnp.float64)
    z2 = jnp.zeros((cfg.nhor,), dtype=jnp.float64)
    acc = {k: z3 for k in DIAG_3D_NAMES}
    for k in DIAG_2D_NAMES:
        acc[k] = z2
    return acc


@partial(jax.jit, static_argnums=(2,))
def plasim_run_mean(
    state: PlasimState,
    consts: PlasimConsts,
    n_steps: int,
) -> Tuple[PlasimState, Dict[str, jax.Array]]:
    """Run ``n_steps`` on device and return ``(final_state, time_mean_fields)``.

    Accumulates all 23 canonical 3D/2D atmospheric, radiative, hydrological,
    cryospheric, and surface diagnostics inside ``lax.scan`` with zero host sync.
    Returned 3D fields have shape ``(nlev, nlat, nlon)`` and 2D fields ``(nlat, nlon)``.
    """
    cfg = consts.cfg
    init_acc = _zero_acc(cfg)

    def _body(carry, _):
        s, acc = carry
        s_next, diag = _plasim_step_impl(s, consts)
        step_vals = _extract_step_diag(s_next, diag, cfg.nlev)
        new_acc = {k: acc[k] + step_vals[k] for k in acc}
        return (s_next, new_acc), None

    (final_state, total_acc), _ = lax.scan(_body, (state, init_acc), None, length=n_steps)
    inv_n = 1.0 / float(n_steps)
    means: Dict[str, jax.Array] = {}
    for k in DIAG_3D_NAMES:
        means[k] = (total_acc[k] * inv_n).reshape((cfg.nlev, cfg.nlat, cfg.nlon))
    for k in DIAG_2D_NAMES:
        means[k] = (total_acc[k] * inv_n).reshape((cfg.nlat, cfg.nlon))
    return final_state, means


def zonal_mean(field: np.ndarray) -> np.ndarray:
    """Compute zonal mean over the trailing longitude axis ``(..., lat, lon) -> (..., lat)``."""
    return np.mean(np.asarray(field, dtype=np.float64), axis=-1)


def global_mean(field: np.ndarray, gwd: np.ndarray) -> np.ndarray:
    """Area-weighted Gaussian global mean over trailing ``(..., lat, lon) -> (...)``."""
    arr = np.asarray(field, dtype=np.float64)
    w = np.asarray(gwd, dtype=np.float64)
    w = w / np.sum(w)
    zm = np.mean(arr, axis=-1)
    return np.tensordot(zm, w, axes=([-1], [0]))


@dataclass
class ClimatologyResult:
    """Container for monthly means, optional annual means, and 12-month seasonal climatology."""

    time_days: np.ndarray
    monthly: Dict[str, np.ndarray]
    annual: Dict[str, np.ndarray]
    climatology: Dict[str, np.ndarray]

    def global_summary(self, gwd: np.ndarray) -> Dict[str, float]:
        """Compute time- and area-weighted global mean summary of key climate metrics."""
        out: Dict[str, float] = {}
        for k in ("ts", "ps", "pr", "rsnt", "rlnt", "rsns", "rlns", "hfss", "hfls", "sic", "alb"):
            if k in self.monthly:
                val = float(np.mean(global_mean(self.monthly[k], gwd)))
                out[k] = val
        if "rsnt" in out and "rlnt" in out:
            out["toa_net"] = out["rsnt"] + out["rlnt"]
        return out


def plasim_run_climatology(
    state: PlasimState,
    consts: PlasimConsts,
    n_months: int = 12,
    *,
    n_years: Optional[int] = None,
    spinup_months: int = 0,
    annual_mean: bool = True,
    netcdf_path: Optional[Union[str, Path]] = None,
    restart_path: Optional[Union[str, Path]] = None,
    netcdf_dtype: str = "float32",
) -> Tuple[PlasimState, ClimatologyResult]:
    """Run multi-month/multi-year climate simulation with online monthly/annual averaging.

    Args:
      state: Initial :class:`PlasimState`.
      consts: Model :class:`PlasimConsts`.
      n_months: Number of calendar months to accumulate (ignored if ``n_years`` is set).
      n_years: Convenience override; sets ``n_months = 12 * n_years``.
      spinup_months: Optional initial months integrated without diagnostic accumulation.
      annual_mean: Compute 12-month annual means for every complete year.
      netcdf_path: Optional path to export a CF-1.8 NetCDF file upon completion.
      restart_path: Optional path to save a lossless FP64 restart checkpoint upon completion.
      netcdf_dtype: Precision for NetCDF output variables (``"float32"`` or ``"float64"``).

    Returns:
      ``(final_state, ClimatologyResult)``.
    """
    cfg = consts.cfg
    total_months = int(n_years) * 12 if n_years is not None else int(n_months)
    if total_months <= 0:
        raise ValueError(f"n_months must be > 0 (got {total_months})")

    steps_per_month = cfg.n_days_per_month * cfg.ntspd
    cur = state

    if spinup_months > 0:
        cur = plasim_run(cur, consts, int(spinup_months) * steps_per_month)

    start_step = int(cur.nstep)
    all_keys = DIAG_3D_NAMES + DIAG_2D_NAMES
    monthly_buf: Dict[str, list] = {k: [] for k in all_keys}
    time_days = np.empty((total_months,), dtype=np.float64)

    for m in range(total_months):
        cur, means = plasim_run_mean(cur, consts, steps_per_month)
        mid_step = start_step + (m + 0.5) * steps_per_month
        time_days[m] = mid_step / float(cfg.ntspd)
        for k in all_keys:
            monthly_buf[k].append(np.asarray(means[k], dtype=np.float64))

    monthly = {k: np.stack(v, axis=0) for k, v in monthly_buf.items()}

    annual: Dict[str, np.ndarray] = {}
    if annual_mean and total_months >= 12:
        ny = total_months // 12
        for k, arr in monthly.items():
            annual[k] = arr[: ny * 12].reshape((ny, 12) + arr.shape[1:]).mean(axis=1)

    climatology: Dict[str, np.ndarray] = {}
    if total_months >= 12:
        ny = total_months // 12
        for k, arr in monthly.items():
            climatology[k] = arr[: ny * 12].reshape((ny, 12) + arr.shape[1:]).mean(axis=0)

    result = ClimatologyResult(
        time_days=time_days,
        monthly=monthly,
        annual=annual,
        climatology=climatology,
    )

    if netcdf_path is not None:
        from .netcdf_io import save_climatology_netcdf
        save_climatology_netcdf(netcdf_path, result, consts, dtype=netcdf_dtype)

    if restart_path is not None:
        from .restart import save_restart
        save_restart(restart_path, cur, consts)

    return cur, result
