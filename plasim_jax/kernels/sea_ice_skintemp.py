from functools import partial
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


@partial(jax.jit, static_argnums=(0,))
def sea_ice_skintemp_core(
    nhor, xheat, xsst, xiced, xsnow, xts, xqmelt, xtsflux,
    tmelt, crhoi, crhosn, cpi, ckapi, ckapsn, xdt, xmind, xmaxd,
):
    """JAX-native prognostic sea-ice skin temperature solver."""
    xdt_safe = jnp.where(jnp.abs(xdt) > 1.0e-30, xdt, 1.0)
    rhosn_safe = jnp.where(jnp.abs(crhosn) > 1.0e-30, crhosn, 330.0)
    zrcpl = xmind * crhoi * cpi
    zcpdt = zrcpl / xdt_safe
    ztso = jnp.minimum(tmelt, xts)
    zhsnow = 1.0e3 / rhosn_safe * xsnow

    thick = xiced >= xmind
    tot_h = zhsnow + xiced
    tot_h_safe = jnp.where(jnp.abs(tot_h) > 1.0e-30, tot_h, 1.0)
    zckap_mean = (ckapsn * zhsnow + ckapi * xiced) / tot_h_safe
    zkapz = zckap_mean / tot_h_safe
    zkapz = jnp.where((xiced >= xmaxd) & (xmaxd >= 0.0), 0.0, zkapz)

    zflx = xheat + zkapz * xsst
    den = zcpdt + zkapz
    den_safe = jnp.where(jnp.abs(den) > 1.0e-30, den, 1.0)
    xts_ice = (zcpdt * ztso + zflx) / den_safe
    over_melt = xts_ice > tmelt
    xqmelt_ice = jnp.where(
        over_melt,
        xheat + zkapz * (xsst - tmelt) - zcpdt * (tmelt - ztso),
        0.0,
    )
    xts_ice = jnp.where(over_melt, tmelt, xts_ice)
    xtsflux_ice = zcpdt * (xts_ice - ztso)

    xts_out = jnp.where(thick, xts_ice, xsst)
    xqmelt_out = jnp.where(thick, xqmelt_ice, jnp.where(xiced > 0.0, xheat, 0.0))
    xtsflux_out = jnp.where(thick, xtsflux_ice, 0.0)

    return (
        xts_out, xqmelt_out, xtsflux_out,
        tmelt, crhoi, crhosn, cpi, ckapi, ckapsn, xdt, xmind, xmaxd,
    )


def sea_ice_skintemp(
    nhor, xheat, xsst, xiced, xsnow, xts, xqmelt, xtsflux,
    tmelt, crhoi, crhosn, cpi, ckapi, ckapsn, xdt, xmind, xmaxd,
):
    return sea_ice_skintemp_core(
        nhor, xheat, xsst, xiced, xsnow, xts, xqmelt, xtsflux,
        tmelt, crhoi, crhosn, cpi, ckapi, ckapsn, xdt, xmind, xmaxd,
    )
