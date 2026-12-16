"""LAFT JAX translation of plasim_rad::rad_orb_decl (scalar-jax callee)."""

from __future__ import annotations

import jax.numpy as jnp


def rad_orb_decl(calday, n_days_per_year, leap_year, delta, eccf, eccen, obliqr, lambm0, mvelpp):
    """Berger (1978) solar declination and Earth-Sun distance factor (1/r)^2."""
    ve = 80.5
    pie = 3.141592653589793
    denom_days = jnp.where((n_days_per_year + leap_year) != 0, n_days_per_year + leap_year, 360.0)
    lambm = lambm0 + (calday - ve) * 2.0 * pie / denom_days
    lmm = lambm - mvelpp
    sinl = jnp.sin(lmm)
    lamb = lambm + eccen * (
        2.0 * sinl
        + eccen * (1.25 * jnp.sin(2.0 * lmm) + eccen * ((13.0 / 12.0) * jnp.sin(3.0 * lmm) - 0.25 * sinl))
    )
    invrho = (1.0 + eccen * jnp.cos(lamb - mvelpp)) / (1.0 - eccen * eccen)
    delta_out = jnp.arcsin(jnp.clip(jnp.sin(obliqr) * jnp.sin(lamb), -1.0, 1.0))
    eccf_out = invrho * invrho
    return delta_out, eccf_out, eccen, obliqr, lambm0, mvelpp
