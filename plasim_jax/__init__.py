"""PlaSim-JAX: Standalone GPU-accelerated PlaSim GCM in pure JAX."""
from .config import PlasimConfig, RESOLUTION_NLAT
from .diagnostics import (
    ClimatologyResult,
    global_mean,
    plasim_run_climatology,
    plasim_run_mean,
    zonal_mean,
)
from .init import init_plasim
from .kernels.tpcore import TpcoreGeom
from .lsg_coupler import LSGCouplerConsts
from .lsg_ocean import LSGConsts, LSGState
from .netcdf_io import read_netcdf, save_climatology_netcdf, write_netcdf
from .restart import load_restart, save_restart
from .state import (
    LegendrePack,
    OceanFullConsts,
    PlasimConsts,
    PlasimScalars,
    PlasimState,
    TracerState,
    VegConsts,
    VegState,
    load_consts,
    load_state_from_snapshot,
)
from .step import (
    plasim_cold_start_run,
    plasim_run,
    plasim_step,
    plasim_step_with_diag,
    run_cold_start_warmup,
)

__all__ = [
    "PlasimConfig",
    "RESOLUTION_NLAT",
    "LegendrePack",
    "PlasimScalars",
    "PlasimConsts",
    "PlasimState",
    "OceanFullConsts",
    "VegConsts",
    "VegState",
    "TracerState",
    "TpcoreGeom",
    "LSGConsts",
    "LSGState",
    "LSGCouplerConsts",
    "ClimatologyResult",
    "init_plasim",
    "plasim_step",
    "plasim_step_with_diag",
    "plasim_run",
    "plasim_run_mean",
    "plasim_run_climatology",
    "run_cold_start_warmup",
    "plasim_cold_start_run",
    "global_mean",
    "zonal_mean",
    "save_restart",
    "load_restart",
    "write_netcdf",
    "read_netcdf",
    "save_climatology_netcdf",
    "load_consts",
    "load_state_from_snapshot",
]
