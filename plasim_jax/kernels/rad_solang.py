"""LAFT JAX translation of plasim_rad::rad_solang."""

from __future__ import annotations

import functools
import jax
import jax.numpy as jnp

from .rad_orb_decl import rad_orb_decl

PI_RAD = 3.14159265359000006
TWOPI_RAD = 6.28318530718000012


@functools.partial(
    jax.jit,
    static_argnames=("nhor", "nlon", "nlat", "ncstsol", "ndcycle", "n_days_per_year", "leap_year"),
)
def rad_solang_core(
    nhor, nlon, nlat, ncstsol, ndcycle, n_days_per_year, leap_year,
    zcday, zmins, sid, cola, gmu0, gdist2,
    dawn, solclat, solcdec, eccen, obliqr, lambm0, mvelpp,
):
    """Compute cosine of solar zenith angle across all (nlat, nlon) columns."""
    zdecl, eccf, eccen, obliqr, lambm0, mvelpp = rad_orb_decl(
        zcday, n_days_per_year, leap_year, 0.0, gdist2, eccen, obliqr, lambm0, mvelpp
    )

    zdawn = jnp.sin(dawn * PI_RAD / 180.0)
    ncol = gmu0.shape[0]
    if nlon > 0 and nlat > 0 and ncol == nlat * nlon and sid.shape[0] == nlat and cola.shape[0] == nlat:  # [PY-IF] static shape
        lat_count = nlat
        lon_count = nlon
        sid_v = sid
        cola_v = cola
    else:
        lat_count = 1
        lon_count = ncol
        sid_v = sid[:1]
        cola_v = cola[:1]

    zrlon = TWOPI_RAD / float(lon_count)
    zrtim = TWOPI_RAD / 1440.0
    jlon_arr = jnp.arange(lon_count, dtype=jnp.float64)

    if ncstsol == 0:  # [PY-IF] static switch
        zhangle = zmins * zrtim + jlon_arr[None, :] * zrlon - PI_RAD
        zmuz = jnp.sin(zdecl) * sid_v[:, None] + cola_v[:, None] * jnp.cos(zdecl) * jnp.cos(zhangle)
    else:
        solclatcdec = solclat * solcdec
        solslat = jnp.sqrt(jnp.maximum(1.0 - solclat * solclat, 0.0))
        solsdec = jnp.sqrt(jnp.maximum(1.0 - solcdec * solcdec, 0.0))
        solslatsdec = solslat * solsdec
        if ndcycle == 1:  # [PY-IF] static switch
            zhangle = zmins * zrtim - PI_RAD
            zmuz_s = solslatsdec + solclatcdec * jnp.cos(zhangle)
        else:
            zmuz_s = solslatsdec + solclatcdec / PI_RAD
        zmuz = jnp.broadcast_to(zmuz_s, (lat_count, lon_count))

    gmu0_out = jnp.where(zmuz > zdawn, zmuz, 0.0).reshape((ncol,))
    gdist2_out = eccf
    return gmu0_out, gdist2_out, dawn, solclat, solcdec, eccen, obliqr, lambm0, mvelpp


def rad_solang(
    nhor, nlon, nlat, ncstsol, ndcycle, n_days_per_year, leap_year,
    zcday, zmins, sid, cola, gmu0, gdist2,
    dawn, solclat, solcdec, eccen, obliqr, lambm0, mvelpp,
):
    """LAFT wrapper for rad_solang."""
    return rad_solang_core(
        int(nhor), int(nlon), int(nlat), int(ncstsol), int(ndcycle),
        int(n_days_per_year), int(leap_year),
        jnp.asarray(zcday, dtype=jnp.float64),
        jnp.asarray(zmins, dtype=jnp.float64),
        jnp.asarray(sid, dtype=jnp.float64),
        jnp.asarray(cola, dtype=jnp.float64),
        jnp.asarray(gmu0, dtype=jnp.float64),
        jnp.asarray(gdist2, dtype=jnp.float64),
        jnp.asarray(dawn, dtype=jnp.float64),
        jnp.asarray(solclat, dtype=jnp.float64),
        jnp.asarray(solcdec, dtype=jnp.float64),
        jnp.asarray(eccen, dtype=jnp.float64),
        jnp.asarray(obliqr, dtype=jnp.float64),
        jnp.asarray(lambm0, dtype=jnp.float64),
        jnp.asarray(mvelpp, dtype=jnp.float64),
    )
