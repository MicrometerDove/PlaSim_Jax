from functools import partial
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


@partial(jax.jit, static_argnums=(0,))
def sea_ice_mkice_and_cap_core(
    nhor, xls, xgw, xsst, xoflux, xscflx, xcfluxf, zicedold,
    xiced, xicecc, xicec, xsnow, xcflux, ximelt, xsmelt, xsmflx, xsndch,
    tfreeze, crhoi, clfi, clfsn, xdt, xmaxd, thicec,
):
    """JAX-native sea-ice thickness/compactness growth, xmaxd energy-conserving cap, and snow melt."""
    zh0 = 0.5
    xdt_safe = jnp.where(jnp.abs(xdt) > 1.0e-30, xdt, 1.0)
    crhoi_safe = jnp.where(jnp.abs(crhoi) > 1.0e-30, crhoi, 920.0)
    zrhoilfdt = crhoi * clfi / xdt_safe
    zrhoilfdt_safe = jnp.where(jnp.abs(zrhoilfdt) > 1.0e-30, zrhoilfdt, 1.0)

    # Add ocean heat flux
    xcflux_cur = jnp.where(xls < 0.5, xcflux + xoflux, xcflux)

    # Make new ice
    m_ice = (xsst <= tfreeze) | (xiced > 0.0)
    ximelt_cur = jnp.where(m_ice, xcflux_cur + xscflx - xcfluxf, ximelt)
    xiced_cur = jnp.where(m_ice, xiced - ximelt_cur / zrhoilfdt_safe, xiced)
    xcflux_cur = jnp.where(m_ice, xcfluxf, xcflux_cur)

    # Correct negative ice thickness
    m_neg = xiced_cur <= 0.0
    xcflux_cur = jnp.where(m_neg, xcflux_cur - xiced_cur * zrhoilfdt, xcflux_cur)
    ximelt_cur = jnp.where(m_neg, ximelt_cur + xiced_cur * zrhoilfdt, ximelt_cur)
    xiced_cur = jnp.where(m_neg, 0.0, xiced_cur)
    xiced_cur = jnp.where(jnp.abs(xiced_cur) < 1.0e-9, 0.0, xiced_cur)

    # Hibler 1979 compactness update (mkicec)
    m_grow = xiced_cur > zicedold
    xicecc_cur = jnp.where(
        m_grow,
        jnp.minimum(xicecc + (1.0 - xicecc) * (xiced_cur - zicedold) / zh0, 1.0),
        xicecc,
    )
    m_shrink = xiced_cur < zicedold
    zold_safe = jnp.where(jnp.abs(zicedold) > 1.0e-30, zicedold, 1.0)
    xicecc_cur = jnp.where(
        m_shrink,
        jnp.maximum(xicecc_cur + xicecc_cur * (xiced_cur - zicedold) / (2.0 * zold_safe), 0.0),
        xicecc_cur,
    )
    xicecc_out = jnp.where(xiced_cur <= 0.0, 0.0, xicecc_cur)
    xicec_cur = xicecc_out

    # Cap thickness at xmaxd + global energy-conserving redistribution (getiflx)
    cap_on = xmaxd >= 0.0
    m_cap = cap_on & (xiced_cur > xmaxd)
    zcflux_cap = jnp.where(m_cap, (xiced_cur - xmaxd) * zrhoilfdt, 0.0)
    xiced_out = jnp.where(m_cap, xmaxd, xiced_cur)
    xcfluxr = zcflux_cap
    ximelt_out = jnp.where(m_cap, ximelt_cur + zcflux_cap, ximelt_cur)
    xsndch_out = jnp.where(
        m_cap,
        xsndch + zcflux_cap * 1000.0 / crhoi_safe / zrhoilfdt_safe / xdt_safe,
        xsndch,
    )

    sea_lt1 = xls < 1.0
    zflx = jnp.where(sea_lt1, jnp.maximum(0.0, xmaxd - xiced_out) * zrhoilfdt, 0.0)
    zsum1 = jnp.sum(jnp.where(sea_lt1, xcfluxr * xgw, 0.0))
    zsum2 = jnp.sum(jnp.where(sea_lt1, zflx * xgw, 0.0))
    do_redist = cap_on & (zsum1 > 0.0) & (zsum2 > 0.0)
    zsum2_safe = jnp.where(jnp.abs(zsum2) > 1.0e-30, zsum2, 1.0)
    zfac = zsum1 / zsum2_safe
    zflx_adj = jnp.where(zfac <= 1.0, zflx * zfac, zflx)
    xcflux_cur = jnp.where(do_redist & sea_lt1, xcflux_cur - zflx_adj, xcflux_cur)

    # Binary ice mask from compactness
    xicec_out = jnp.where(xicec_cur >= thicec, 1.0, 0.0)

    # Melt snow if ice melted below snow
    m_sn = (xiced_out <= 0.0) & (xsnow > 0.0)
    zcflux_sn = jnp.where(m_sn, xsnow * 1000.0 * clfsn / xdt_safe, 0.0)
    xsmelt_out = jnp.where(m_sn, xsmelt + xsnow / xdt_safe, xsmelt)
    xsmflx_out = jnp.where(m_sn, xsmflx + zcflux_sn, xsmflx)
    xcflux_out = jnp.where(m_sn, xcflux_cur - zcflux_sn, xcflux_cur)
    xsnow_out = jnp.where(m_sn, 0.0, xsnow)

    return (
        xiced_out, xicecc_out, xicec_out, xsnow_out, xcflux_out,
        ximelt_out, xsmelt_out, xsmflx_out, xsndch_out,
        tfreeze, crhoi, clfi, clfsn, xdt, xmaxd, thicec,
    )


def sea_ice_mkice_and_cap(
    nhor, xls, xgw, xsst, xoflux, xscflx, xcfluxf, zicedold,
    xiced, xicecc, xicec, xsnow, xcflux, ximelt, xsmelt, xsmflx, xsndch,
    tfreeze, crhoi, clfi, clfsn, xdt, xmaxd, thicec,
):
    return sea_ice_mkice_and_cap_core(
        nhor, xls, xgw, xsst, xoflux, xscflx, xcfluxf, zicedold,
        xiced, xicecc, xicec, xsnow, xcflux, ximelt, xsmelt, xsmflx, xsndch,
        tfreeze, crhoi, clfi, clfsn, xdt, xmaxd, thicec,
    )
