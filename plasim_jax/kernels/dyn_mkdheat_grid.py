from functools import partial
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


@partial(jax.jit, static_argnums=(0, 1, 2))
def dyn_mkdheat_grid_core(
    nhor, nlev, nlep, dsigma, rcsq, dp, dq, zu, zv, zun1, zvn1, zun2, zvn2, zdtdt1, zdekin,
    adv, ww, cv, ct, ga, acpd, deltsec2,
):
    """JAX-native gridpoint kinetic energy dissipation heating kernel."""
    nz = min(dsigma.shape[0], dq.shape[0], zu.shape[0], zv.shape[0], zun1.shape[0], zvn1.shape[0], zun2.shape[0], zvn2.shape[0])
    s = cv * jnp.sqrt(jnp.maximum(rcsq, 0.0))
    u0, v0 = s[None, :] * zu[:nz, :], s[None, :] * zv[:nz, :]
    u1, v1 = s[None, :] * zun1[:nz, :], s[None, :] * zvn1[:nz, :]
    u2, v2 = s[None, :] * zun2[:nz, :], s[None, :] * zvn2[:nz, :]

    dt2_s = jnp.where(jnp.abs(deltsec2) > 1.0e-30, deltsec2, 1.0)
    acpd_s = jnp.where(jnp.abs(acpd) > 1.0e-30, acpd, 1003.5)
    ct_s = jnp.where(jnp.abs(ct) > 1.0e-30, ct, 752.0)
    ww_s = jnp.where(jnp.abs(ww) > 1.0e-30, ww, 7.29e-5)
    ga_s = jnp.where(jnp.abs(ga) > 1.0e-30, ga, 9.81)
    cp_fac = 1.0 + adv * dq[:nz, :]
    cp_fac_s = jnp.where(jnp.abs(cp_fac) > 1.0e-30, cp_fac, 1.0)

    t1 = -(u1 * u1 - u0 * u0 + v1 * v1 - v0 * v0) / dt2_s * 0.5 / acpd_s / cp_fac_s / ct_s / ww_s
    ek = (u2 * u2 - u0 * u0 + v2 * v2 - v0 * v0) / dt2_s * dp[None, :] / ga_s * dsigma[:nz, None]

    if zdtdt1.shape[0] > nz:
        t1_out = jnp.concatenate([t1, jnp.zeros_like(zdtdt1[nz:, :])], axis=0)
        ek_out = jnp.concatenate([ek, jnp.zeros_like(zdekin[nz:, :])], axis=0)
    else:
        t1_out, ek_out = t1, ek

    return t1_out.astype(zdtdt1.dtype), ek_out.astype(zdekin.dtype), adv, ww, cv, ct, ga, acpd, deltsec2


def dyn_mkdheat_grid(
    nhor, nlev, nlep, dsigma, rcsq, dp, dq, zu, zv, zun1, zvn1, zun2, zvn2, zdtdt1, zdekin,
    adv, ww, cv, ct, ga, acpd, deltsec2,
):
    return dyn_mkdheat_grid_core(
        nhor, nlev, nlep, dsigma, rcsq, dp, dq, zu, zv, zun1, zvn1, zun2, zvn2, zdtdt1, zdekin,
        adv, ww, cv, ct, ga, acpd, deltsec2,
    )
