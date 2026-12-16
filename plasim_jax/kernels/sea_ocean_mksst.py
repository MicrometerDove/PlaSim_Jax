from functools import partial
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


@partial(jax.jit, static_argnums=(0,))
def sea_ocean_mksst_core(
    nhor, nocean, nfluko, yls, yiced, yheat, ymld, ysst, yiflux,
    tfreeze, crhos, cps, dtmix,
):
    """JAX-native mixed-layer ocean SST and ice-ocean heat flux solver."""
    denom_cp = crhos * cps
    denom_cp_safe = jnp.where(jnp.abs(denom_cp) > 1.0e-30, denom_cp, 1.0)
    zcpsdt = dtmix / denom_cp_safe
    zcpsdt_safe = jnp.where(jnp.abs(zcpsdt) > 1.0e-30, zcpsdt, 1.0)
    ymld_safe = jnp.where(jnp.abs(ymld) > 1.0e-30, ymld, 50.0)

    ysst_old = ysst
    sea = yls < 1.0
    m_open = sea & (yiced <= 0.0)
    m_ice = sea & (yiced > 0.0)

    zsst = jnp.where(m_open, ysst + yheat * zcpsdt / ymld_safe, ysst)
    yiflux_cur = jnp.where(m_ice, -yheat, 0.0)

    # Exact upstream oceanmod::mkiflux checks pre-update ysst_old < tfreeze
    m_frz = (ysst_old < tfreeze) & sea
    yiflux_cur = jnp.where(m_frz, yiflux_cur + (tfreeze - zsst) * ymld / zcpsdt_safe, yiflux_cur)
    zsst = jnp.where(m_frz, tfreeze, zsst)

    # Coupled without flux correction: clamp SST under ice to tfreeze
    m_clamp = (nocean > 0) & (nfluko == 0) & m_ice
    zflx = (tfreeze - zsst) * ymld / zcpsdt_safe
    zsst_out = jnp.where(m_clamp, zsst + zflx * zcpsdt / ymld_safe, zsst)
    yiflux_out = jnp.where(m_clamp, yiflux_cur + zflx, yiflux_cur)

    return zsst_out, yiflux_out, tfreeze, crhos, cps, dtmix


def sea_ocean_mksst(
    nhor, nocean, nfluko, yls, yiced, yheat, ymld, ysst, yiflux,
    tfreeze, crhos, cps, dtmix,
):
    return sea_ocean_mksst_core(
        nhor, nocean, nfluko, yls, yiced, yheat, ymld, ysst, yiflux,
        tfreeze, crhos, cps, dtmix,
    )
