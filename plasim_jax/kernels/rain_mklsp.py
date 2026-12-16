"""LAFT JAX translation of plasim_rain::rain_mklsp (large-scale condensation)."""

from __future__ import annotations

import functools
import jax
import jax.numpy as jnp


@functools.partial(jax.jit, static_argnames=("nhor", "nlev", "nlep"))
def rain_mklsp_core(
    nhor, nlev, nlep,
    sigma, dsigma, dp, dt, dq,
    dtdt, dqdt, dprll, dprsll,
    acpd, adv, rdbrv, alv, tmelt, ra1, ra2, ra4, deltsec2,
):
    """Fully parallel large-scale precipitation (2-iteration saturation adjustment)."""
    nz = min(sigma.shape[0], dsigma.shape[0], dt.shape[0], dtdt.shape[0], dprll.shape[0])
    sig = sigma[:nz, None]
    dsig = dsigma[:nz, None]
    p_lev = dp[None, :] * sig
    p_safe = jnp.where(jnp.abs(p_lev) > 1.0e-12, p_lev, 1.0)

    zq = dq[:nz, :] + dqdt[:nz, :] * deltsec2
    zt = dt[:nz, :] + dtdt[:nz, :] * deltsec2
    zlcpe = alv / (acpd * (1.0 + adv * dq[:nz, :]))

    # Saturation specific humidity
    dt1 = zt - ra4
    dt1_s = jnp.where(jnp.abs(dt1) > 1.0e-6, dt1, 1.0)
    zqsat = jnp.minimum(rdbrv * ra1 * jnp.exp(jnp.clip(ra2 * (zt - tmelt) / dt1_s, -500.0, 500.0)) / p_safe, rdbrv)
    zcor = 1.0 / (1.0 - (1.0 / rdbrv - 1.0) * zqsat)
    zqsat = jnp.maximum(zqsat * zcor, 0.0)
    zqsto = zqsat

    supersat = zq > zqsto

    # Iteration 1
    den1 = 1.0 + zlcpe * ra2 * (tmelt - ra4) * zqsat * zcor / (dt1_s * dt1_s)
    dq1 = (zqsto - zq) / jnp.where(jnp.abs(den1) > 1.0e-12, den1, 1.0)
    ztn1 = zt - dq1 * zlcpe
    zqn1 = zq + dq1

    # Iteration 2
    dt2 = ztn1 - ra4
    dt2_s = jnp.where(jnp.abs(dt2) > 1.0e-6, dt2, 1.0)
    zqsat2 = jnp.minimum(rdbrv * ra1 * jnp.exp(jnp.clip(ra2 * (ztn1 - tmelt) / dt2_s, -500.0, 500.0)) / p_safe, rdbrv)
    zcor2 = 1.0 / (1.0 - (1.0 / rdbrv - 1.0) * zqsat2)
    zqsat2 = zqsat2 * zcor2
    den2 = 1.0 + zlcpe * ra2 * (tmelt - ra4) * zqsat2 * zcor2 / (dt2_s * dt2_s)
    dq2 = (zqsat2 - zqn1) / jnp.where(jnp.abs(den2) > 1.0e-12, den2, 1.0)
    ztn2 = ztn1 - dq2 * zlcpe
    zqn2 = zqn1 + dq2

    zdqdt = jnp.where(supersat, (zqn2 - zq) / deltsec2, 0.0)
    zdtdt = jnp.where(supersat, (ztn2 - zt) / deltsec2, 0.0)

    dqdt = dqdt + jnp.concatenate([zdqdt, jnp.zeros_like(dqdt[nz:, :])], axis=0)
    dtdt = dtdt + jnp.concatenate([zdtdt, jnp.zeros_like(dtdt[nz:, :])], axis=0)
    dprll_calc = jnp.where(supersat, -jnp.minimum(zdqdt, 0.0) * dsig, 0.0)
    dprll_out = jnp.concatenate([dprll_calc, jnp.zeros_like(dprll[nz:, :])], axis=0)
    dprsll_out = jnp.zeros_like(dprsll)

    return dtdt, dqdt, dprll_out, dprsll_out, acpd, adv, rdbrv, alv, tmelt, ra1, ra2, ra4, deltsec2


def rain_mklsp(
    nhor, nlev, nlep,
    sigma, dsigma, dp, dt, dq,
    dtdt, dqdt, dprll, dprsll,
    acpd, adv, rdbrv, alv, tmelt, ra1, ra2, ra4, deltsec2,
):
    """LAFT wrapper for rain_mklsp."""
    return rain_mklsp_core(
        int(nhor), int(nlev), int(nlep),
        jnp.asarray(sigma, dtype=jnp.float64),
        jnp.asarray(dsigma, dtype=jnp.float64),
        jnp.asarray(dp, dtype=jnp.float64),
        jnp.asarray(dt, dtype=jnp.float64),
        jnp.asarray(dq, dtype=jnp.float64),
        jnp.asarray(dtdt, dtype=jnp.float64),
        jnp.asarray(dqdt, dtype=jnp.float64),
        jnp.asarray(dprll, dtype=jnp.float64),
        jnp.asarray(dprsll, dtype=jnp.float64),
        jnp.asarray(acpd, dtype=jnp.float64),
        jnp.asarray(adv, dtype=jnp.float64),
        jnp.asarray(rdbrv, dtype=jnp.float64),
        jnp.asarray(alv, dtype=jnp.float64),
        jnp.asarray(tmelt, dtype=jnp.float64),
        jnp.asarray(ra1, dtype=jnp.float64),
        jnp.asarray(ra2, dtype=jnp.float64),
        jnp.asarray(ra4, dtype=jnp.float64),
        jnp.asarray(deltsec2, dtype=jnp.float64),
    )
