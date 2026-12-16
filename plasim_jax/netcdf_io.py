"""Zero-dependency CF-1.8 NetCDF-3 (64-bit offset, CDF-2) writer and reader.

Exports PlaSim-JAX monthly/annual climatology datasets to standard ``.nc`` files
readable by ``xarray``, ``netCDF4``, ``scipy.io.netcdf_file``, ``cdo``, and
``ncdump`` without requiring any additional dependencies beyond ``numpy``.
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union
import numpy as np


# NetCDF-3 Classic / 64-bit Offset constants (Unidata NetCDF File Format Spec)
_MAGIC_CDF2 = b"CDF\x02"
_MAGIC_CDF1 = b"CDF\x01"
_NC_DIMENSION = 0x0000000A
_NC_VARIABLE = 0x0000000B
_NC_ATTRIBUTE = 0x0000000C
_ABSENT = b"\x00\x00\x00\x00\x00\x00\x00\x00"

_NC_BYTE = 1
_NC_CHAR = 2
_NC_SHORT = 3
_NC_INT = 4
_NC_FLOAT = 5
_NC_DOUBLE = 6

_NC_TYPE_TO_DTYPE = {
    _NC_BYTE: np.dtype(">i1"),
    _NC_CHAR: np.dtype("S1"),
    _NC_SHORT: np.dtype(">i2"),
    _NC_INT: np.dtype(">i4"),
    _NC_FLOAT: np.dtype(">f4"),
    _NC_DOUBLE: np.dtype(">f8"),
}

_NP_KIND_TO_NC_TYPE = {
    np.dtype("int8"): (_NC_BYTE, np.dtype(">i1")),
    np.dtype("int16"): (_NC_SHORT, np.dtype(">i2")),
    np.dtype("int32"): (_NC_INT, np.dtype(">i4")),
    np.dtype("int64"): (_NC_INT, np.dtype(">i4")),
    np.dtype("float32"): (_NC_FLOAT, np.dtype(">f4")),
    np.dtype("float64"): (_NC_DOUBLE, np.dtype(">f8")),
}


def _pad4(n: int) -> int:
    return (4 - (n % 4)) % 4


def _pack_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack(">I", len(raw)) + raw + (b"\x00" * _pad4(len(raw)))


def _pack_attr_value(val: Any) -> Tuple[int, int, bytes]:
    if isinstance(val, str):
        raw = val.encode("utf-8")
        return _NC_CHAR, len(raw), raw + (b"\x00" * _pad4(len(raw)))
    if isinstance(val, (bool, np.bool_)):
        arr = np.asarray([int(val)], dtype=">i4")
        return _NC_INT, 1, arr.tobytes()
    if isinstance(val, (int, np.integer)):
        arr = np.asarray([int(val)], dtype=">i4")
        return _NC_INT, 1, arr.tobytes()
    if isinstance(val, (float, np.floating)):
        arr = np.asarray([float(val)], dtype=">f8")
        return _NC_DOUBLE, 1, arr.tobytes()
    arr = np.asarray(val)
    if arr.dtype.kind in ("U", "S"):
        raw = "".join(arr.astype(str).ravel().tolist()).encode("utf-8")
        return _NC_CHAR, len(raw), raw + (b"\x00" * _pad4(len(raw)))
    nc_t, be_dt = _NP_KIND_TO_NC_TYPE.get(arr.dtype, (_NC_DOUBLE, np.dtype(">f8")))
    be = np.ascontiguousarray(arr.ravel(), dtype=be_dt)
    raw = be.tobytes()
    return nc_t, int(be.size), raw + (b"\x00" * _pad4(len(raw)))


def _pack_att_list(attrs: Mapping[str, Any]) -> bytes:
    if not attrs:
        return _ABSENT
    parts = [struct.pack(">II", _NC_ATTRIBUTE, len(attrs))]
    for k, v in attrs.items():
        nc_t, nelems, payload = _pack_attr_value(v)
        parts.append(_pack_string(str(k)))
        parts.append(struct.pack(">II", nc_t, nelems))
        parts.append(payload)
    return b"".join(parts)


def _encode_var_data(arr: np.ndarray) -> Tuple[int, bytes, int]:
    a = np.asarray(arr)
    if a.dtype == np.dtype("bool"):
        a = a.astype(np.int32)
    nc_t, be_dt = _NP_KIND_TO_NC_TYPE.get(a.dtype, (_NC_DOUBLE, np.dtype(">f8")))
    be = np.ascontiguousarray(a, dtype=be_dt)
    raw = be.tobytes()
    pad = _pad4(len(raw))
    vsize = len(raw) + pad
    return nc_t, raw + (b"\x00" * pad), vsize


def write_netcdf(
    path: Union[str, Path],
    dimensions: Mapping[str, int],
    variables: Mapping[str, Tuple[Sequence[str], np.ndarray, Mapping[str, Any]]],
    global_attrs: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Write a NetCDF-3 64-bit-offset (``CDF-2``) file with zero external dependencies.

    Args:
      path: Destination ``.nc`` file path.
      dimensions: Ordered mapping ``{dim_name: length}`` (all fixed-size, > 0).
      variables: Mapping ``{var_name: (dim_names, array, attrs_dict)}``.
      global_attrs: Optional mapping of global NetCDF attributes.

    Returns:
      Resolved :class:`Path` of the written file.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dim_names = list(dimensions.keys())
    dim_id = {name: i for i, name in enumerate(dim_names)}

    # Encode dimension list
    if dim_names:
        dim_parts = [struct.pack(">II", _NC_DIMENSION, len(dim_names))]
        for name in dim_names:
            length = int(dimensions[name])
            if length <= 0:
                raise ValueError(f"Dimension {name!r} must have positive length (got {length})")
            dim_parts.append(_pack_string(name))
            dim_parts.append(struct.pack(">I", length))
        dim_bytes = b"".join(dim_parts)
    else:
        dim_bytes = _ABSENT

    gatt_bytes = _pack_att_list(global_attrs or {})

    # Prepare variables and validate shapes
    var_entries: List[Tuple[str, List[int], Mapping[str, Any], int, bytes, int]] = []
    for vname, (vdims, arr, vattrs) in variables.items():
        a = np.asarray(arr)
        vdim_list = list(vdims)
        expected_shape = tuple(int(dimensions[d]) for d in vdim_list)
        if a.shape != expected_shape:
            raise ValueError(
                f"Variable {vname!r} shape {a.shape} does not match dims {vdim_list} {expected_shape}"
            )
        nc_t, padded_bytes, vsize = _encode_var_data(a)
        vdim_ids = [dim_id[d] for d in vdim_list]
        var_entries.append((vname, vdim_ids, vattrs or {}, nc_t, padded_bytes, vsize))

    def _build_header(begins: Sequence[int]) -> bytes:
        parts = [_MAGIC_CDF2, struct.pack(">I", 0), dim_bytes, gatt_bytes]
        if not var_entries:
            parts.append(_ABSENT)
        else:
            parts.append(struct.pack(">II", _NC_VARIABLE, len(var_entries)))
            for (vname, vdim_ids, vattrs, nc_t, _, vsize), begin in zip(var_entries, begins):
                parts.append(_pack_string(vname))
                parts.append(struct.pack(">I", len(vdim_ids)))
                if vdim_ids:
                    parts.append(struct.pack(f">{len(vdim_ids)}I", *vdim_ids))
                parts.append(_pack_att_list(vattrs))
                vsize_hdr = vsize if vsize < 0xFFFFFFFF else 0xFFFFFFFF
                parts.append(struct.pack(">IIQ", nc_t, vsize_hdr, begin))
        return b"".join(parts)

    # Two-pass header offset computation
    hdr_len = len(_build_header([0] * len(var_entries)))
    begins: List[int] = []
    offset = hdr_len
    for _, _, _, _, _, vsize in var_entries:
        begins.append(offset)
        offset += vsize
    header = _build_header(begins)
    assert len(header) == hdr_len

    with out_path.open("wb") as f:
        f.write(header)
        for _, _, _, _, padded_bytes, _ in var_entries:
            f.write(padded_bytes)

    return out_path


def read_netcdf(
    path: Union[str, Path],
) -> Tuple[Dict[str, int], Dict[str, Any], Dict[str, Tuple[Tuple[str, ...], np.ndarray, Dict[str, Any]]]]:
    """Lightweight reader for NetCDF-3 (``CDF-1`` and ``CDF-2``) files written by :func:`write_netcdf`."""
    buf = Path(path).read_bytes()
    magic = buf[:4]
    if magic not in (_MAGIC_CDF1, _MAGIC_CDF2):
        raise ValueError(f"Unsupported NetCDF magic {magic!r} in {path}")
    is_64 = magic == _MAGIC_CDF2
    pos = 4
    (_numrecs,) = struct.unpack_from(">I", buf, pos)
    pos += 4

    def _read_str() -> str:
        nonlocal pos
        (n,) = struct.unpack_from(">I", buf, pos)
        pos += 4
        s = buf[pos : pos + n].decode("utf-8")
        pos += n + _pad4(n)
        return s

    def _read_atts() -> Dict[str, Any]:
        nonlocal pos
        tag, nelems = struct.unpack_from(">II", buf, pos)
        pos += 8
        if tag == 0:
            return {}
        if tag != _NC_ATTRIBUTE:
            raise ValueError(f"Expected NC_ATTRIBUTE tag, got {tag:#x}")
        out: Dict[str, Any] = {}
        for _ in range(nelems):
            name = _read_str()
            nc_t, nval = struct.unpack_from(">II", buf, pos)
            pos += 8
            dt = _NC_TYPE_TO_DTYPE[nc_t]
            nbytes = nval * dt.itemsize
            raw = buf[pos : pos + nbytes]
            pos += nbytes + _pad4(nbytes)
            if nc_t == _NC_CHAR:
                out[name] = raw.decode("utf-8", errors="replace")
            else:
                arr = np.frombuffer(raw, dtype=dt).astype(dt.newbyteorder("="))
                out[name] = arr.item() if arr.size == 1 else arr
        return out

    # Dimensions
    tag, ndims = struct.unpack_from(">II", buf, pos)
    pos += 8
    dims: Dict[str, int] = {}
    dim_names: List[str] = []
    if tag == _NC_DIMENSION:
        for _ in range(ndims):
            dname = _read_str()
            (dlen,) = struct.unpack_from(">I", buf, pos)
            pos += 4
            dims[dname] = dlen
            dim_names.append(dname)
    elif tag != 0:
        raise ValueError(f"Expected NC_DIMENSION tag, got {tag:#x}")

    global_attrs = _read_atts()

    # Variables
    tag, nvars = struct.unpack_from(">II", buf, pos)
    pos += 8
    variables: Dict[str, Tuple[Tuple[str, ...], np.ndarray, Dict[str, Any]]] = {}
    if tag == _NC_VARIABLE:
        for _ in range(nvars):
            vname = _read_str()
            (nvdims,) = struct.unpack_from(">I", buf, pos)
            pos += 4
            vdim_ids = struct.unpack_from(f">{nvdims}I", buf, pos) if nvdims else ()
            pos += 4 * nvdims
            vdims = tuple(dim_names[i] for i in vdim_ids)
            vattrs = _read_atts()
            if is_64:
                nc_t, _vsize, begin = struct.unpack_from(">IIQ", buf, pos)
                pos += 16
            else:
                nc_t, _vsize, begin = struct.unpack_from(">III", buf, pos)
                pos += 12
            shape = tuple(dims[d] for d in vdims)
            dt = _NC_TYPE_TO_DTYPE[nc_t]
            count = int(np.prod(shape)) if shape else 1
            raw = buf[begin : begin + count * dt.itemsize]
            arr = np.frombuffer(raw, dtype=dt).reshape(shape).astype(dt.newbyteorder("=")).copy()
            variables[vname] = (vdims, arr, vattrs)
    elif tag != 0:
        raise ValueError(f"Expected NC_VARIABLE tag, got {tag:#x}")

    return dims, global_attrs, variables


# CF-1.8 variable metadata for PlaSim-JAX diagnostics
CF_VAR_META: Dict[str, Dict[str, str]] = {
    "ta":   {"standard_name": "air_temperature", "long_name": "Air temperature", "units": "K"},
    "hus":  {"standard_name": "specific_humidity", "long_name": "Specific humidity", "units": "kg kg-1"},
    "ua":   {"standard_name": "eastward_wind", "long_name": "Zonal wind", "units": "m s-1"},
    "va":   {"standard_name": "northward_wind", "long_name": "Meridional wind", "units": "m s-1"},
    "cl":   {"standard_name": "cloud_area_fraction_in_atmosphere_layer", "long_name": "Cloud cover", "units": "1"},
    "ts":   {"standard_name": "surface_temperature", "long_name": "Surface skin temperature", "units": "K"},
    "ps":   {"standard_name": "surface_air_pressure", "long_name": "Surface air pressure", "units": "Pa"},
    "pr":   {"standard_name": "precipitation_flux", "long_name": "Total precipitation flux", "units": "kg m-2 s-1"},
    "prc":  {"standard_name": "convective_precipitation_flux", "long_name": "Convective precipitation flux", "units": "kg m-2 s-1"},
    "prl":  {"standard_name": "stratiform_precipitation_flux", "long_name": "Large-scale precipitation flux", "units": "kg m-2 s-1"},
    "prs":  {"standard_name": "snowfall_flux", "long_name": "Snowfall flux", "units": "kg m-2 s-1"},
    "rsnt": {"standard_name": "toa_net_downward_shortwave_flux", "long_name": "TOA net shortwave flux", "units": "W m-2"},
    "rsns": {"standard_name": "surface_net_downward_shortwave_flux", "long_name": "Surface net shortwave flux", "units": "W m-2"},
    "rlnt": {"standard_name": "toa_net_downward_longwave_flux", "long_name": "TOA net longwave flux", "units": "W m-2"},
    "rlns": {"standard_name": "surface_net_downward_longwave_flux", "long_name": "Surface net longwave flux", "units": "W m-2"},
    "hfss": {"standard_name": "surface_downward_sensible_heat_flux", "long_name": "Surface sensible heat flux", "units": "W m-2"},
    "hfls": {"standard_name": "surface_downward_latent_heat_flux", "long_name": "Surface latent heat flux", "units": "W m-2"},
    "sic":  {"standard_name": "sea_ice_area_fraction", "long_name": "Sea ice compactness", "units": "1"},
    "sit":  {"standard_name": "sea_ice_thickness", "long_name": "Sea ice thickness", "units": "m"},
    "sst":  {"standard_name": "sea_surface_temperature", "long_name": "Mixed-layer ocean temperature", "units": "K"},
    "snd":  {"standard_name": "surface_snow_amount", "long_name": "Snow depth (water equivalent)", "units": "m"},
    "alb":  {"standard_name": "surface_albedo", "long_name": "Surface albedo", "units": "1"},
    "mrso": {"standard_name": "soil_moisture_content", "long_name": "Soil water content", "units": "m"},
}


def save_climatology_netcdf(
    path: Union[str, Path],
    result: Any,
    consts: Any,
    *,
    dtype: str = "float32",
    include_annual: bool = True,
) -> Path:
    """Export a :class:`ClimatologyResult` to a CF-1.8 compliant NetCDF-3 file."""
    cfg = consts.cfg
    out_dt = np.dtype(dtype)
    lat = np.degrees(np.arcsin(np.asarray(consts.sid, dtype=np.float64)))
    lon = np.arange(cfg.nlon, dtype=np.float64) * (360.0 / float(cfg.nlon))
    lev = np.asarray(consts.sigma, dtype=np.float64)
    gwd = np.asarray(consts.gwd, dtype=np.float64)
    dls = np.asarray(consts.dls, dtype=np.float64).reshape((cfg.nlat, cfg.nlon))

    n_months = int(result.time_days.shape[0])
    dims: Dict[str, int] = {
        "time": n_months,
        "lev": cfg.nlev,
        "lat": cfg.nlat,
        "lon": cfg.nlon,
    }
    variables: Dict[str, Tuple[Sequence[str], np.ndarray, Mapping[str, Any]]] = {
        "time": (
            ("time",),
            np.asarray(result.time_days, dtype=np.float64),
            {
                "standard_name": "time",
                "long_name": "Simulation time (mid-month)",
                "units": f"days since 0000-01-01 00:00:00",
                "calendar": f"{cfg.n_days_per_year}_day",
            },
        ),
        "lev": (
            ("lev",),
            lev,
            {
                "standard_name": "atmosphere_sigma_coordinate",
                "long_name": "Full sigma level",
                "units": "1",
                "positive": "down",
            },
        ),
        "lat": (
            ("lat",),
            lat,
            {"standard_name": "latitude", "long_name": "Gaussian latitude", "units": "degrees_north"},
        ),
        "lon": (
            ("lon",),
            lon,
            {"standard_name": "longitude", "long_name": "Longitude", "units": "degrees_east"},
        ),
        "gwd": (
            ("lat",),
            gwd,
            {"long_name": "Gaussian quadrature weights (sum = 2)", "units": "1"},
        ),
        "land_sea_mask": (
            ("lat", "lon"),
            dls.astype(out_dt),
            {"standard_name": "land_binary_mask", "long_name": "Land-sea mask (1=land, 0=sea)", "units": "1"},
        ),
    }

    for k, arr in result.monthly.items():
        meta = dict(CF_VAR_META.get(k, {"long_name": k, "units": "1"}))
        vdims = ("time", "lev", "lat", "lon") if arr.ndim == 4 else ("time", "lat", "lon")
        variables[k] = (vdims, np.asarray(arr, dtype=out_dt), meta)

    if include_annual and result.annual:
        first_ann = next(iter(result.annual.values()))
        n_years = int(first_ann.shape[0])
        dims["year"] = n_years
        variables["year"] = (
            ("year",),
            np.arange(1, n_years + 1, dtype=np.int32),
            {"long_name": "Simulation year index", "units": "1"},
        )
        for k, arr in result.annual.items():
            meta = dict(CF_VAR_META.get(k, {"long_name": k, "units": "1"}))
            meta["long_name"] = f"Annual mean {meta['long_name']}"
            vdims = ("year", "lev", "lat", "lon") if arr.ndim == 4 else ("year", "lat", "lon")
            variables[f"{k}_annual"] = (vdims, np.asarray(arr, dtype=out_dt), meta)

    global_attrs: Dict[str, Any] = {
        "Conventions": "CF-1.8",
        "title": f"PlaSim-JAX {cfg.planet} ({cfg.resolution_name}/L{cfg.nlev}) climatology",
        "source": "PlaSim-JAX",
        "planet": str(cfg.planet),
        "resolution": cfg.resolution_name,
        "nlat": int(cfg.nlat),
        "nlon": int(cfg.nlon),
        "nlev": int(cfg.nlev),
        "ntspd": int(cfg.ntspd),
        "n_days_per_month": int(cfg.n_days_per_month),
        "n_days_per_year": int(cfg.n_days_per_year),
        "co2_ppmv": float(cfg.co2),
        "gsol0": float(cfg.gsol0),
        "ndcycle": int(cfg.ndcycle),
        "nperpetual": int(cfg.nperpetual),
        "naqua": int(cfg.naqua),
        "tidal_lock": int(bool(cfg.tidal_lock)),
    }
    return write_netcdf(path, dims, variables, global_attrs=global_attrs)
