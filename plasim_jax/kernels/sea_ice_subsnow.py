from functools import partial
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


@partial(jax.jit, static_argnums=(0,))
def sea_ice_subsnow_core(
    nhor, xls, xicec, xiced, xqmelt, xprs, xsnow, xcflux, xsmelt, xsmflx, xscflx, xstoi,
    crhos, crhoi, clfsn, xdt, cicemin,
):
    """JAX-native snow melting on sea ice and snow-to-ice flooding conversion."""
    xdt_safe = jnp.where(jnp.abs(xdt) > 1.0e-30, xdt, 1.0)
    clfsn_safe = jnp.where(jnp.abs(clfsn) > 1.0e-30, clfsn, 3.337e5)
    crhos_safe = jnp.where(jnp.abs(crhos) > 1.0e-30, crhos, 1030.0)

    # a) Snow falling into open water
    m_open = (xicec < cicemin) & (xprs > 0.0)
    xcflux_cur = jnp.where(m_open, xcflux - xprs * 1000.0 * clfsn, xcflux)
    xsmelt_cur = jnp.where(m_open, xprs + xsmelt, xsmelt)
    xsmflx_cur = jnp.where(m_open, xsmflx + xprs * 1000.0 * clfsn, xsmflx)
    xprs_out = jnp.where(m_open, 0.0, xprs)

    # b) Snow melt on ice vs snow into water
    has_ice = xiced > 0.0
    sn_flx = xsnow * 1000.0 * clfsn / xdt_safe
    m_all = has_ice & (xqmelt > sn_flx)
    m_part = has_ice & (~m_all) & (xqmelt > 0.0) & (xsnow > 0.0)

    zqmelt = jnp.where(m_all, xqmelt - sn_flx, jnp.where(m_part, 0.0, xqmelt))
    xsmelt_ice = jnp.where(
        m_all,
        xsmelt_cur + xsnow / xdt_safe,
        jnp.where(m_part, xsmelt_cur + xqmelt / clfsn_safe / 1000.0, xsmelt_cur),
    )
    xsmflx_ice = jnp.where(
        m_all,
        xsmflx_cur + sn_flx,
        jnp.where(m_part, xsmflx_cur + xqmelt, xsmflx_cur),
    )
    xsnow_ice = jnp.where(
        m_all,
        0.0,
        jnp.where(m_part, xsnow - xqmelt * xdt / clfsn_safe / 1000.0, xsnow),
    )
    xcflux_ice = xcflux_cur + zqmelt

    xsmelt_noice = xsmelt_cur + xsnow / xdt_safe
    xcflux_noice = xcflux_cur - sn_flx
    xsmflx_noice = xsmflx_cur + sn_flx
    xsnow_noice = jnp.zeros_like(xsnow)

    xsmelt_cur = jnp.where(has_ice, xsmelt_ice, xsmelt_noice)
    xsmflx_cur = jnp.where(has_ice, xsmflx_ice, xsmflx_noice)
    xsnow_cur = jnp.where(has_ice, xsnow_ice, xsnow_noice)
    xcflux_out = jnp.where(has_ice, xcflux_ice, xcflux_noice)

    # c) Convert submerged snow to sea ice
    m_conv = (xls < 0.5) & (1.0e3 * xsnow_cur > (crhos - crhoi) * xiced)
    zhice = (1.0e3 * xsnow_cur + crhoi * xiced) / crhos_safe
    zdice = zhice - xiced
    zdsnow = -zdice * crhoi / 1.0e3

    xsnow_out = jnp.where(m_conv, xsnow_cur + zdsnow, xsnow_cur)
    xscflx_out = jnp.where(m_conv, zdsnow * 1.0e3 * clfsn / xdt_safe, 0.0)
    xstoi_out = jnp.where(m_conv, zdice * crhoi / 1000.0 / xdt_safe, 0.0)
    xsmelt_out = jnp.where(m_conv, xsmelt_cur - zdsnow / xdt_safe, xsmelt_cur)
    xsmflx_out = jnp.where(m_conv, xsmflx_cur - zdsnow * 1.0e3 * clfsn / xdt_safe, xsmflx_cur)

    return (
        xprs_out, xsnow_out, xcflux_out, xsmelt_out, xsmflx_out, xscflx_out, xstoi_out,
        crhos, crhoi, clfsn, xdt, cicemin,
    )


def sea_ice_subsnow(
    nhor, xls, xicec, xiced, xqmelt, xprs, xsnow, xcflux, xsmelt, xsmflx, xscflx, xstoi,
    crhos, crhoi, clfsn, xdt, cicemin,
):
    return sea_ice_subsnow_core(
        nhor, xls, xicec, xiced, xqmelt, xprs, xsnow, xcflux, xsmelt, xsmflx, xscflx, xstoi,
        crhos, crhoi, clfsn, xdt, cicemin,
    )
