from functools import partial
import jax
import jax.numpy as jnp
from jax import lax

jax.config.update("jax_enable_x64", True)


@partial(jax.jit, static_argnums=(0, 1))
def land_mktsoil_core(nhor, nlsoil, dls, dglac, pftop, psoilz, pcap, pdiff, dsoilt, deltsec, tmelt):
    """JAX-native (nlsoil, nhor) implicit 5-layer soil heat diffusion solver (Thomas tridiagonal)."""
    nz = min(psoilz.shape[0], pcap.shape[0], pdiff.shape[0], dsoilt.shape[0])
    dtype = dsoilt.dtype
    dt_safe = jnp.where(jnp.abs(deltsec) > 1.0e-30, deltsec, 1.0)
    land = dls > 0.0
    glac = land & (dglac > 0.5)

    if nz < 2:
        t_out = jnp.where(glac[None, :], jnp.minimum(dsoilt, tmelt), dsoilt)
        return t_out, deltsec, tmelt

    pz = psoilz[:nz, :]
    pc = pcap[:nz, :]
    pd = pdiff[:nz, :]
    ts = dsoilt[:nz, :]

    denom_d = pd[1:nz, :] * pz[:nz - 1, :] + pd[:nz - 1, :] * pz[1:nz, :]
    denom_d_safe = jnp.where(jnp.abs(denom_d) > 1.0e-30, denom_d, 1.0)
    zdiff = 2.0 * pd[1:nz, :] * pd[:nz - 1, :] / denom_d_safe  # (nz-1, ncol)
    zcap = pc * pz / dt_safe  # (nz, ncol)

    # Bottom layer elimination (zero flux at bottom)
    d_bot = zcap[nz - 1, :] + zdiff[nz - 2, :]
    d_bot_safe = jnp.where(jnp.abs(d_bot) > 1.0e-30, d_bot, 1.0)
    zebs_bot = 1.0 / d_bot_safe
    ztn_bot = zcap[nz - 1, :] * ts[nz - 1, :] * zebs_bot

    # Middle layer elimination: jlev = nz-2 down to 1
    def elim_step(carry, xs):
        zebs_next, ztn_next = carry
        zcap_j, ts_j, zd_j, zd_m = xs
        den = zcap_j + zd_m + zd_j * (1.0 - zd_j * zebs_next)
        den_safe = jnp.where(jnp.abs(den) > 1.0e-30, den, 1.0)
        zebs_j = 1.0 / den_safe
        ztn_j = zebs_j * (zcap_j * ts_j + zd_j * ztn_next)
        return (zebs_j, ztn_j), (zebs_j, ztn_j)

    mid_xs = (
        zcap[1:nz - 1, :][::-1],
        ts[1:nz - 1, :][::-1],
        zdiff[1:nz - 1, :][::-1],
        zdiff[:nz - 2, :][::-1],
    )
    (zebs_1, ztn_1), (zebs_mid_rev, ztn_mid_rev) = lax.scan(elim_step, (zebs_bot, ztn_bot), mid_xs)
    zebs_mid = zebs_mid_rev[::-1]
    ztn_mid = ztn_mid_rev[::-1]

    # Top layer elimination (jlev = 0)
    d_top = zcap[0, :] + zdiff[0, :] * (1.0 - zdiff[0, :] * zebs_1)
    d_top_safe = jnp.where(jnp.abs(d_top) > 1.0e-30, d_top, 1.0)
    zebs_0 = 1.0 / d_top_safe
    ztn_0 = zebs_0 * (zcap[0, :] * ts[0, :] + zdiff[0, :] * ztn_1 + pftop)

    zebs_below = jnp.concatenate([zebs_mid, zebs_bot[None, :]], axis=0)  # (nz-1, ncol)
    ztn_below_rhs = jnp.concatenate([ztn_mid, ztn_bot[None, :]], axis=0)  # (nz-1, ncol)

    # Back-substitution: jlev = 1 .. nz-1
    def back_step(ztn_prev, xs):
        zebs_j, zd_m, ztn_rhs_j = xs
        ztn_j = ztn_rhs_j + zebs_j * zd_m * ztn_prev
        return ztn_j, ztn_j

    _, ztn_rest = lax.scan(back_step, ztn_0, (zebs_below, zdiff, ztn_below_rhs))
    ztn_all = jnp.concatenate([ztn_0[None, :], ztn_rest], axis=0)

    ts_new = jnp.where(land[None, :], ztn_all, ts)
    ts_new = jnp.where(glac[None, :], jnp.minimum(ts_new, tmelt), ts_new)

    if dsoilt.shape[0] > nz:
        dsoilt_out = jnp.concatenate([ts_new, dsoilt[nz:, :]], axis=0)
    else:
        dsoilt_out = ts_new

    return dsoilt_out.astype(dtype), deltsec, tmelt


def land_mktsoil(nhor, nlsoil, dls, dglac, pftop, psoilz, pcap, pdiff, dsoilt, deltsec, tmelt):
    return land_mktsoil_core(nhor, nlsoil, dls, dglac, pftop, psoilz, pcap, pdiff, dsoilt, deltsec, tmelt)
