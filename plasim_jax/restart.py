"""Lossless FP64 checkpoint / restart I/O for PlaSim-JAX.

Serializes the complete :class:`PlasimState` (all prognostic spectral, surface,
soil, snow, sea-ice, and mixed-layer ocean arrays) together with the resolved
:class:`PlasimConfig` and optional static boundary arrays into a single portable
``.npz`` checkpoint for bit-for-bit reproducible restarts.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union
import numpy as np
import jax
import jax.numpy as jnp

from .config import PlasimConfig
from .lsg_ocean import LSGState
from .state import PlasimConsts, PlasimState, TracerState, VegState

jax.config.update("jax_enable_x64", True)

_RESTART_FORMAT_VERSION = 1

# Tuple-typed fields on PlasimConfig that JSON round-trips as lists
_TUPLE_FIELDS = {"rcl1", "rcl2", "acl2", "dsoilz", "sigh", "dlayer", "hdiffk", "vdiffkl"}

_SUBSTATE_TYPES = {
    "veg_state": VegState,
    "tracer_state": TracerState,
    "lsg_state": LSGState,
}
_INT_SUBFIELDS = {("lsg_state", "nt"), ("lsg_state", "acc_n")}


def _serialize_config(cfg: PlasimConfig) -> str:
    raw = asdict(cfg)
    return json.dumps(raw, sort_keys=True)


def _deserialize_config(payload: str) -> PlasimConfig:
    raw = json.loads(payload)
    for k in _TUPLE_FIELDS:
        if k in raw and raw[k] is not None:
            raw[k] = tuple(float(x) for x in raw[k])
    return PlasimConfig(**raw)


def save_restart(
    path: Union[str, Path],
    state: PlasimState,
    consts: PlasimConsts,
    *,
    metadata: Optional[Mapping[str, Any]] = None,
    compressed: bool = True,
) -> Path:
    """Save a lossless FP64 restart checkpoint to ``path`` (``.npz``).

    Args:
      path: Destination file path (``.npz`` suffix added automatically if omitted).
      state: Current :class:`PlasimState` (host or GPU device arrays).
      consts: Current :class:`PlasimConsts`.
      metadata: Optional JSON-serializable user metadata dictionary.
      compressed: Use ``np.savez_compressed`` (default ``True``; ~3-5x smaller).

    Returns:
      Resolved :class:`Path` of the saved checkpoint.
    """
    out_path = Path(path)
    if out_path.suffix != ".npz":
        out_path = out_path.with_suffix(".npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arrays: Dict[str, np.ndarray] = {
        "__format_version__": np.asarray(_RESTART_FORMAT_VERSION, dtype=np.int32),
        "__config_json__": np.asarray(_serialize_config(consts.cfg)),
        "__psurf__": np.asarray(float(consts.scalars.psurf), dtype=np.float64),
        "__metadata_json__": np.asarray(json.dumps(dict(metadata or {}), sort_keys=True)),
    }
    for name in PlasimState._fields:
        val = getattr(state, name)
        if val is None:
            continue
        if name in _SUBSTATE_TYPES:
            for sub_name in _SUBSTATE_TYPES[name]._fields:
                arrays[f"state/{name}/{sub_name}"] = np.asarray(getattr(val, sub_name))
        else:
            arrays[f"state/{name}"] = np.asarray(val)

    saver = np.savez_compressed if compressed else np.savez
    saver(out_path, **arrays)
    return out_path


def load_restart(
    path: Union[str, Path],
    *,
    consts: Optional[PlasimConsts] = None,
    data_dir: Optional[Union[str, Path]] = None,
    return_metadata: bool = False,
):
    """Restore ``(consts, state)`` (or ``(consts, state, metadata)``) from a restart ``.npz``.

    Guarantees bit-for-bit identical continuation: advancing ``k`` steps, saving
    a restart, loading it back, and advancing ``m`` steps matches an unbroken
    ``k + m`` integration to ``0.0`` difference.
    """
    from .init import init_plasim

    in_path = Path(path)
    if not in_path.exists() and in_path.with_suffix(".npz").exists():
        in_path = in_path.with_suffix(".npz")

    with np.load(in_path, allow_pickle=False) as z:
        ver = int(z["__format_version__"])
        if ver != _RESTART_FORMAT_VERSION:
            raise ValueError(f"Unsupported restart format version {ver} in {in_path}")
        cfg = _deserialize_config(str(z["__config_json__"].item()))
        meta = json.loads(str(z["__metadata_json__"].item()))

        state_kwargs: Dict[str, Any] = {}
        z_files = set(z.files)
        for name in PlasimState._fields:
            if name in _SUBSTATE_TYPES:
                cls = _SUBSTATE_TYPES[name]
                first_key = f"state/{name}/{cls._fields[0]}"
                if first_key in z_files:
                    sub_kw = {}
                    for sub_name in cls._fields:
                        arr = z[f"state/{name}/{sub_name}"]
                        dtype = jnp.int32 if (name, sub_name) in _INT_SUBFIELDS else jnp.float64
                        sub_kw[sub_name] = jnp.asarray(arr, dtype=dtype)
                    state_kwargs[name] = cls(**sub_kw)
                else:
                    state_kwargs[name] = None
            elif name == "oce_deep_t":
                key = f"state/{name}"
                state_kwargs[name] = jnp.asarray(z[key], dtype=jnp.float64) if key in z_files else None
            else:
                arr = z[f"state/{name}"]
                if name == "nstep":
                    state_kwargs[name] = jnp.asarray(arr, dtype=jnp.int32)
                else:
                    state_kwargs[name] = jnp.asarray(arr, dtype=jnp.float64)

    state = PlasimState(**state_kwargs)
    if consts is None:
        dd = Path(data_dir) if data_dir is not None else None
        consts, _ = init_plasim(config=cfg, data_dir=dd, warmup=False)

    if return_metadata:
        return consts, state, meta
    return consts, state
