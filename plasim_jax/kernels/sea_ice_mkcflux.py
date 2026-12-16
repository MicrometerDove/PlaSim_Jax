from functools import partial
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


@partial(jax.jit, static_argnums=(0,))
def sea_ice_mkcflux_core(
    nhor, nfluko, nice, xheat, xsst, xts, xiced, xsnow, xfluxc, xcflux, xcfluxf,
    tfreeze, crhosn, ckapi, ckapsn, xmind, xmaxd,
):
    """JAX-native conductive heat flux through sea ice and snow."""
    rhosn_safe = jnp.where(jnp.abs(crhosn) > 1.0e-30, crhosn, 330.0)
    thick = xiced >= xmind
    zhsnow = jnp.where(thick, 1.0e3 / rhosn_safe * xsnow, 0.0)
    tot_h = zhsnow + xiced
    tot_h_safe = jnp.where(jnp.abs(tot_h) > 1.0e-30, tot_h, 1.0)
    zckap = jnp.where(thick, (ckapsn * zhsnow + ckapi * xiced) / tot_h_safe, 0.0)
    zckap = jnp.where((xmaxd >= 0.0) & (xiced >= xmaxd), 0.0, zckap)

    xfluxc_out = jnp.where(thick, zckap * (xts - xsst) / tot_h_safe, 0.0)
    xcflux_out = jnp.where(thick, xfluxc_out, xheat)
    xcfluxf_raw = jnp.where(thick, zckap * (tfreeze - xsst) / tot_h_safe, 0.0)
    xcfluxf_out = jnp.where((nfluko > 0) | (nice == 0), 0.0, xcfluxf_raw)

    return (
        xfluxc_out, xcflux_out, xcfluxf_out,
        tfreeze, crhosn, ckapi, ckapsn, xmind, xmaxd,
    )


def sea_ice_mkcflux(
    nhor, nfluko, nice, xheat, xsst, xts, xiced, xsnow, xfluxc, xcflux, xcfluxf,
    tfreeze, crhosn, ckapi, ckapsn, xmind, xmaxd,
):
    return sea_ice_mkcflux_core(
        nhor, nfluko, nice, xheat, xsst, xts, xiced, xsnow, xfluxc, xcflux, xcfluxf,
        tfreeze, crhosn, ckapi, ckapsn, xmind, xmaxd,
    )
