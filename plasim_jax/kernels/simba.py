"""SIMBA dynamic vegetation module (verbatim port of upstream ``simba.f90``).

Implements both one-way diagnostic mode (``nveg=1``) and two-way interactive
coupling (``nveg=2``), updating vegetation biomass (``dcveg``), soil carbon
(``dcsoil``), leaf-area index (``dlai``), soil cover (``dvsoil``), and (when
``nveg=2``) land-surface roughness (``dz0``), bucket capacity (``dwmax``),
relative wetness (``drhs``), surface albedo (``dalb``), and forest cover
(``dforest``).
"""
from __future__ import annotations

from functools import partial
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

# Verbatim compile-time constants from upstream simba.f90:15-46 & inline literals
_VWS_CRIT = 0.25
_Q10 = 2.0
_ZLAIMAX = 9.0
_ZLAIMIN = 0.1
_VALB_MIN = 0.12
_VALB_MAX = 0.30
_VSALB_MIN = 0.20
_VWMAX_MAX = 0.5
_VWMAX_MIN = 0.05
_VZ0_MIN = 0.05
_CVEG_A = 2.9
_CVEG_C = 1.570796326794897  # exact 16-digit literal from simba.f90:36
_CVEG_D = -1.9               # simba.f90:38
_CVEG_F = 3.0                # simba.f90:40
_CVEG_K = 0.5                # simba.f90:41
_CVEG_L = 0.25               # simba.f90:42
_CT_CRIT = 5.0
_CO2_REF = 360.0
_CO2_COMP = 0.0
_CO2_SENS = 0.3
_TWO_OVER_PI = 0.63661977236758  # exact 14-digit literal from simba.f90:287


@partial(jax.jit, static_argnums=(0,))
def veg_simba_step_core(
    nveg: int,
    dls, dglac, dz0climo,
    dagg, dsc, dmr, dgrow,
    dp, dt_sfc, dq_bot, dfd_sfc, devap, dwatc, dsnow,
    dcveg, dcsoil, dlai, dvsoil,
    dz0, dwmax, drhs, dalb, dforest,
    agpp, anpp, agppl, agppw, anogrow, aresh, alitter,
    co2, rlue, co2conv, tau_veg, tau_soil, rnbiocats, ncveg,
    deltsec, tmelt, ra1, ra2, ra4, albsmin, albsmax,
):
    """Exact upstream ``simba.f90::vegstep`` (lines 256-425)."""
    cveg_e = jnp.arctan(_CVEG_D)
    cveg_g = jnp.arctan(-_CVEG_F)
    zbeta = jnp.maximum(0.0, 1.0 + _CO2_SENS * jnp.log((co2 - _CO2_COMP) / (_CO2_REF - _CO2_COMP)))

    active = (dls > 0.0) & (dglac < 0.90)

    zwmax = dwmax
    zglacfree = 1.0 - dglac

    # Saturation vapor pressure and VPD (simba.f90:280-281; literal 0.622!)
    dt_den = dt_sfc - ra4
    dt_den_safe = jnp.where(active & (jnp.abs(dt_den) > 1.0e-12), dt_den, 1.0)
    zsvp = ra1 * jnp.exp(jnp.clip(ra2 * (dt_sfc - tmelt) / dt_den_safe, -700.0, 700.0))
    zvpd = jnp.maximum(0.01, zsvp - dp * dq_bot / 0.622)

    # Structurally limited LAI and vegetation cover (simba.f90:287, 293)
    zlaim = _ZLAIMIN + _TWO_OVER_PI * _ZLAIMAX * jnp.arctan(_CVEG_L * 2.0 * dagg * dcveg)
    zvegm = 1.0 - jnp.exp(-_CVEG_K * zlaim)

    # Water-stressed vegetation cover (simba.f90:298-301)
    zwmax_safe = jnp.where(zwmax > 0.0, zwmax * _VWS_CRIT, 1.0)
    zveg = jnp.where(
        zwmax > 0.0,
        jnp.minimum(1.0, jnp.minimum(zvegm, jnp.maximum(0.0, dwatc / zwmax_safe))),
        0.0,
    )

    # Temperature limitation & GPP (simba.f90:305-320)
    zft = jnp.minimum(1.0, jnp.maximum(0.0, (dt_sfc - tmelt) / _CT_CRIT))
    zgppl = rlue * zbeta * zft * zveg * dfd_sfc
    zgppw = co2conv * dp * zveg * (-devap) / zvpd * (0.3 * co2)
    zgppw = jnp.minimum(1.0, jnp.maximum(0.0, zgppw))
    zgpp = jnp.minimum(zgppl, zgppw)

    # Carbon fluxes (simba.f90:325-340)
    znpp = dgrow * 0.5 * zgpp * zglacfree
    zlitter = dcveg / tau_veg
    zres = (_Q10 ** ((dt_sfc - tmelt - 10.0) / 10.0)) * dcsoil / tau_soil
    znogrow = (1.0 - dgrow) * 0.5 * zgpp

    # Carbon pools (simba.f90:344, 348)
    dt_veg = deltsec * ncveg
    dcveg_c = dcveg + (znpp - zlitter) * dt_veg
    dcsoil_c = dcsoil + (zlitter - zres) * dt_veg

    # Forest and soil cover from updated dcveg (simba.f90:353-361)
    zforest = (jnp.arctan(dcveg_c - _CVEG_A) - cveg_e) / (_CVEG_C - cveg_e)
    zforest = jnp.minimum(1.0, jnp.maximum(0.0, zforest))
    dvsoil_c = (jnp.arctan(dcveg_c - _CVEG_F) - cveg_g) / (_CVEG_C - cveg_g)
    dvsoil_c = jnp.minimum(1.0, jnp.maximum(0.0, dvsoil_c))

    # Optional biome discretization (simba.f90:365-370)
    disc_on = rnbiocats >= 2.0
    denom_cat = jnp.where(disc_on, rnbiocats - 1.0, 1.0)
    zforest = jnp.where(disc_on, jnp.minimum(1.0, jnp.floor(zforest * rnbiocats) / denom_cat), zforest)
    dvsoil_c = jnp.where(disc_on, jnp.minimum(1.0, jnp.floor(dvsoil_c * rnbiocats) / denom_cat), dvsoil_c)

    # Derived land-surface parameters (simba.f90:374-378)
    one_m_zveg = jnp.where(active, jnp.maximum(1.0 - zveg, 1.0e-30), 1.0)
    dlai_c = -jnp.log(one_m_zveg) / _CVEG_K
    zvz0 = dmr * zforest + _VZ0_MIN * (1.0 - zforest)
    zvalb = _VALB_MIN * zveg + _VALB_MAX * (1.0 - zveg)
    zwmax_n = _VWMAX_MAX * dvsoil_c + _VWMAX_MIN * (1.0 - dvsoil_c)
    zvrhs = dsc * jnp.minimum(1.0, jnp.maximum(0.0, dwatc / (zwmax_n * _VWS_CRIT)))

    # Snow modification (simba.f90:382-391)
    has_snow = dsnow > 0.0
    zalbsn = (albsmax - albsmin) * (dt_sfc - 263.16) / (tmelt - 263.16)
    zalbsn = jnp.maximum(albsmin, jnp.minimum(albsmax, albsmax - zalbsn))
    zvalb_sn = zvalb + (zalbsn - zvalb) * dsnow / (dsnow + 0.01)
    zvalb_sn = _VSALB_MIN * zforest + zvalb_sn * (1.0 - zforest)
    zvalb = jnp.where(has_snow, zvalb_sn, zvalb)
    zvrhs = jnp.where(has_snow, 1.0, zvrhs)

    # Apply active mask to vegetation state & accumulators
    dcveg_out = jnp.where(active, dcveg_c, dcveg)
    dcsoil_out = jnp.where(active, dcsoil_c, dcsoil)
    dlai_out = jnp.where(active, dlai_c, dlai)
    dvsoil_out = jnp.where(active, dvsoil_c, dvsoil)

    agpp_out = jnp.where(active, agpp + zgpp, agpp)
    anpp_out = jnp.where(active, anpp + znpp, anpp)
    agppl_out = jnp.where(active, agppl + zgppl, agppl)
    agppw_out = jnp.where(active, agppw + zgppw, agppw)
    anogrow_out = jnp.where(active, anogrow + znogrow, anogrow)
    aresh_out = jnp.where(active, aresh + zres, aresh)
    alitter_out = jnp.where(active, alitter + zlitter, alitter)

    # Interactive write-back when nveg == 2 (simba.f90:395-401)
    if nveg == 2:
        dz0_out = jnp.where(active, jnp.sqrt(zvz0 * zvz0 + dz0climo * dz0climo), dz0)
        dwmax_out = jnp.where(active, zwmax_n, dwmax)
        drhs_out = jnp.where(active, zvrhs, drhs)
        dalb_out = jnp.where(active, zvalb, dalb)
        dforest_out = jnp.where(active, zforest, dforest)
    else:
        dz0_out, dwmax_out, drhs_out, dalb_out, dforest_out = dz0, dwmax, drhs, dalb, dforest

    return (
        dcveg_out, dcsoil_out, dlai_out, dvsoil_out,
        dz0_out, dwmax_out, drhs_out, dalb_out, dforest_out,
        agpp_out, anpp_out, agppl_out, agppw_out, anogrow_out, aresh_out, alitter_out,
    )
