"""Multi-resolution zero-scatter coupled PlaSim-JAX timestep & lax.scan integrator.

Composes all 40 LAFT-validated pure-JAX physics and dynamical-core kernels
bundled in ``plasim_jax.kernels``, with zero-scatter pre-packed triangular
Legendre transforms and batched cuFFT projections. Works seamlessly across any
resolution configured in ``PlasimConfig`` (T21/L10, T31/L10, T42/L10, L5, L20,
aquaplanet, etc.).
"""
from dataclasses import replace
from functools import partial
from typing import Optional, Tuple
import jax
import jax.numpy as jnp
from jax import lax

from .config import PlasimConfig
from .state import LegendrePack, PlasimConsts, PlasimState, TracerState, VegState

from .kernels.dyn_calcgp import dyn_calcgp_core
from .kernels.dyn_spectrala import dyn_spectrala_core
from .kernels.dyn_spectrald_step1 import dyn_spectrald_step1_core
from .kernels.dyn_spectrald_step2 import dyn_spectrald_step2_core
from .kernels.dyn_mkdheat_grid import dyn_mkdheat_grid_core

from .kernels.misc_fixer import misc_fixer_core
from .kernels.flux_surflx import flux_surflx_core
from .kernels.flux_vdiff import flux_vdiff_core
from .kernels.rad_solang import rad_solang_core
from .kernels.rad_mko3 import rad_mko3_core
from .kernels.rad_swr import rad_swr_core
from .kernels.rad_lwr import rad_lwr_core
from .kernels.rad_tendencies import rad_tendencies_core
from .kernels.rain_kuo import rain_kuo_core
from .kernels.rain_mkdca import rain_mkdca_core
from .kernels.rain_mklsp import rain_mklsp_core
from .kernels.rain_mkrain import rain_mkrain_core
from .kernels.rain_mkclouds import rain_mkclouds_core
from .kernels.land_tands import land_tands_core
from .kernels.land_wandr import land_wandr_core
from .kernels.land_mkradv import land_mkradv_core
from .kernels.land_finalize import land_finalize_core
from .kernels.sea_ice_skintemp import sea_ice_skintemp_core
from .kernels.sea_ice_mkcflux import sea_ice_mkcflux_core
from .kernels.sea_ice_subsnow import sea_ice_subsnow_core
from .kernels.sea_ice_mkice_and_cap import sea_ice_mkice_and_cap_core
from .kernels.sea_ocean_mksst import sea_ocean_mksst_core
from .kernels.sea_finalize import sea_finalize_core
from .kernels.ocean_full import (
    ocean_step_full_core,
    sea_ice_mkice_and_cap_full_core,
)
from .kernels.simba import veg_simba_step_core
from .kernels.tpcore import tpcore_step
from .lsg_coupler import lsg_couple_step

jax.config.update("jax_enable_x64", True)


# =============================================================================
# Resolution-general FFT, Calendar & Zero-Scatter Legendre Helpers
# =============================================================================

def _fc2gp_jax(fc: jax.Array, cfg: PlasimConfig) -> jax.Array:
    """Inverse FFT in native JAX layout: ``(nv, nhor)`` or ``(nhor,)`` -> same shape."""
    is_1d = fc.ndim == 1
    arr = fc[None, :] if is_1d else fc
    nv = arr.shape[0]
    f4 = arr.reshape((nv, cfg.nlat, cfg.nlon // 2, 2))
    c = (f4[..., 0] + 1j * f4[..., 1]) * cfg.nlon
    nyq = jnp.zeros((nv, cfg.nlat, 1), dtype=c.dtype)
    gp = jnp.fft.irfft(jnp.concatenate([c, nyq], axis=-1), n=cfg.nlon, axis=-1)
    out = gp.reshape((nv, cfg.nhor))
    return out[0] if is_1d else out


def _gp2fc_jax(gp: jax.Array, cfg: PlasimConfig) -> jax.Array:
    """Forward FFT in native JAX layout: ``(nv, nhor)`` or ``(nhor,)`` -> same shape."""
    is_1d = gp.ndim == 1
    arr = gp[None, :] if is_1d else gp
    nv = arr.shape[0]
    g3 = arr.reshape((nv, cfg.nlat, cfg.nlon))
    c = jnp.fft.rfft(g3, axis=-1)[..., : cfg.nlon // 2] / cfg.nlon
    f4 = jnp.stack([c.real, c.imag], axis=-1)
    out = f4.reshape((nv, cfg.nhor))
    return out[0] if is_1d else out


def _step2cal30_jax(kstep: jax.Array, cfg: PlasimConfig):
    """Exact ``calmod::step2cal30`` + ``ndayofyear`` for simplified calendar."""
    ntspd = cfg.ntspd
    dpy = cfg.n_days_per_year
    dpm = cfg.n_days_per_month
    idall = kstep // ntspd
    doy_0 = idall % dpy
    imon = doy_0 // dpm + 1
    iday = doy_0 % dpm + 1
    ndoy = (doy_0 + 1).astype(jnp.float64)
    istp = kstep % ntspd
    zmins = jnp.floor(istp.astype(jnp.float64) * (cfg.solar_day / (float(ntspd) * 60.0)))
    return imon, iday, ndoy, zmins


def _momint_jax_0b(kstep: jax.Array, cfg: PlasimConfig, perp_day: int):
    """Exact ``calmod::momint(kperp, kstep, ...)`` returning 0-based 14-month indices ``(jm1, jm2, pweight)``."""
    if perp_day > 0:
        doy_0 = (perp_day - 1) % cfg.n_days_per_year
        imon = jnp.int32(doy_0 // cfg.n_days_per_month + 1)
        zday = jnp.asarray(float(doy_0 % cfg.n_days_per_month + 1), dtype=jnp.float64)
    else:
        imon, iday, _, zmins = _step2cal30_jax(kstep, cfg)
        zday = iday.astype(jnp.float64) + (zmins * 60.0) / cfg.solar_day
    zmeda = 0.5 * (cfg.n_days_per_month + 1.0)
    kmonb = jnp.where(zday > zmeda, imon + 1, imon - 1)
    pweight = jnp.abs(zday - zmeda) / (2.0 * zmeda - 1.0)
    return imon, kmonb, pweight


def _momint_jax(kstep: jax.Array, cfg: PlasimConfig):
    """Exact ``calmod::momint`` returning 1-based ``dalbcl`` indices ``(jm1, jm2, pweight)`` for ``land_finalize_core``."""
    jm1, jm2, pweight = _momint_jax_0b(kstep, cfg, cfg.nperpetual)
    return jm1 + 1, jm2 + 1, pweight


def _unpack_sp(sp: jax.Array, lp: LegendrePack, cfg: PlasimConfig) -> jax.Array:
    """Zero-scatter pure masked gather: ``(nv, nesp) -> (nv, ntp1, ntp1, 2)``."""
    nv = sp.shape[0]
    sp_c = sp.reshape((nv, cfg.ncsp, 2))
    gathered = sp_c[:, lp.tri_idx, :]
    return jnp.where(lp.tri_mask[None, :, :, None], gathered, 0.0)


def _sp2fc_opt(q_mn: jax.Array, sp: jax.Array, lp: LegendrePack, cfg: PlasimConfig) -> jax.Array:
    nv = sp.shape[0]
    sp_mn = _unpack_sp(sp, lp, cfg)
    fc_tp = jnp.einsum("lmn,vmnc->vlmc", q_mn, sp_mn)
    pad = jnp.zeros((nv, cfg.nlat, cfg.nlon // 2 - cfg.ntp1, 2), dtype=sp.dtype)
    return jnp.concatenate([fc_tp, pad], axis=2).reshape((nv, cfg.nhor))


def _dv2uv_opt(pd: jax.Array, pz: jax.Array, lp: LegendrePack, plavor: jax.Array, cfg: PlasimConfig):
    nv = pd.shape[0]
    d_mn = _unpack_sp(pd, lp, cfg)
    z_mn = _unpack_sp(pz, lp, cfg)
    plav_mask = (jnp.arange(cfg.ntp1)[:, None] == 0) & (jnp.arange(cfg.ntp1)[None, :] == 1)
    z_mn_r = jnp.where(plav_mask[None, :, :], z_mn[..., 0] - plavor, z_mn[..., 0])
    z_mn_i = z_mn[..., 1]

    pu0 = jnp.einsum("lmn,vmn->vlm", lp.qv_mn, z_mn_r) + jnp.einsum("lmn,vmn->vlm", lp.qu_mn, d_mn[..., 1])
    pu1 = jnp.einsum("lmn,vmn->vlm", lp.qv_mn, z_mn_i) - jnp.einsum("lmn,vmn->vlm", lp.qu_mn, d_mn[..., 0])
    pv0 = jnp.einsum("lmn,vmn->vlm", lp.qu_mn, z_mn_i) - jnp.einsum("lmn,vmn->vlm", lp.qv_mn, d_mn[..., 0])
    pv1 = -jnp.einsum("lmn,vmn->vlm", lp.qu_mn, z_mn_r) - jnp.einsum("lmn,vmn->vlm", lp.qv_mn, d_mn[..., 1])

    pad = jnp.zeros((nv, cfg.nlat, cfg.nlon // 2 - cfg.ntp1, 2), dtype=pd.dtype)
    pu_full = jnp.concatenate([jnp.stack([pu0, pu1], axis=-1), pad], axis=2).reshape((nv, cfg.nhor))
    pv_full = jnp.concatenate([jnp.stack([pv0, pv1], axis=-1), pad], axis=2).reshape((nv, cfg.nhor))
    return pu_full, pv_full


def _ns_pair(fc: jax.Array, cfg: PlasimConfig):
    nv = fc.shape[0]
    nh = cfg.nlat // 2
    f4 = fc.reshape((nv, cfg.nlat, cfg.nlon // 2, 2))[:, :, : cfg.ntp1, :]
    fn = f4[:, :nh, :, :]
    fs = f4[:, cfg.nlat - 1 : cfg.nlat - 1 - nh : -1, :, :]
    return fn + fs, fn - fs


def _fc2sp_opt(fc: jax.Array, lp: LegendrePack, cfg: PlasimConfig) -> jax.Array:
    nv = fc.shape[0]
    fp, fm = _ns_pair(fc, cfg)
    sp_p = jnp.einsum("lmn,vlmc->vmnc", lp.qc_mn, fp)
    sp_m = jnp.einsum("lmn,vlmc->vmnc", lp.qc_mn, fm)
    sp_mn = jnp.where(lp.sym_mn[None, :, :, None], sp_p, sp_m)
    return sp_mn[:, lp.m_idx, lp.n_idx, :].reshape((nv, cfg.nesp))


def _uv2dv_opt(pu: jax.Array, pv: jax.Array, lp: LegendrePack, cfg: PlasimConfig):
    nv = pu.shape[0]
    u_p, u_m = _ns_pair(pu, cfg)
    v_p, v_m = _ns_pair(pv, cfg)
    pz_s0 = jnp.einsum("lmn,vlm->vmn", lp.qe_mn, u_m[..., 0]) - jnp.einsum("lmn,vlm->vmn", lp.qm_mn, v_p[..., 1])
    pz_s1 = jnp.einsum("lmn,vlm->vmn", lp.qe_mn, u_m[..., 1]) + jnp.einsum("lmn,vlm->vmn", lp.qm_mn, v_p[..., 0])
    pd_s0 = -jnp.einsum("lmn,vlm->vmn", lp.qe_mn, v_m[..., 0]) - jnp.einsum("lmn,vlm->vmn", lp.qm_mn, u_p[..., 1])
    pd_s1 = -jnp.einsum("lmn,vlm->vmn", lp.qe_mn, v_m[..., 1]) + jnp.einsum("lmn,vlm->vmn", lp.qm_mn, u_p[..., 0])
    pz_a0 = jnp.einsum("lmn,vlm->vmn", lp.qe_mn, u_p[..., 0]) - jnp.einsum("lmn,vlm->vmn", lp.qm_mn, v_m[..., 1])
    pz_a1 = jnp.einsum("lmn,vlm->vmn", lp.qe_mn, u_p[..., 1]) + jnp.einsum("lmn,vlm->vmn", lp.qm_mn, v_m[..., 0])
    pd_a0 = -jnp.einsum("lmn,vlm->vmn", lp.qe_mn, v_p[..., 0]) - jnp.einsum("lmn,vlm->vmn", lp.qm_mn, u_m[..., 1])
    pd_a1 = -jnp.einsum("lmn,vlm->vmn", lp.qe_mn, v_p[..., 1]) + jnp.einsum("lmn,vlm->vmn", lp.qm_mn, u_m[..., 0])
    pz_mn = jnp.where(lp.sym_mn[None, :, :, None], jnp.stack([pz_s0, pz_s1], axis=-1), jnp.stack([pz_a0, pz_a1], axis=-1))
    pd_mn = jnp.where(lp.sym_mn[None, :, :, None], jnp.stack([pd_s0, pd_s1], axis=-1), jnp.stack([pd_a0, pd_a1], axis=-1))
    return (
        pd_mn[:, lp.m_idx, lp.n_idx, :].reshape((nv, cfg.nesp)),
        pz_mn[:, lp.m_idx, lp.n_idx, :].reshape((nv, cfg.nesp)),
    )


def _qtend_opt(qn: jax.Array, uq: jax.Array, vq: jax.Array, lp: LegendrePack, cfg: PlasimConfig) -> jax.Array:
    nv = qn.shape[0]
    qn_p, qn_m = _ns_pair(qn, cfg)
    uq_p, uq_m = _ns_pair(uq, cfg)
    vq_p, vq_m = _ns_pair(vq, cfg)
    qs0 = jnp.einsum("lmn,vlm->vmn", lp.qe_mn, vq_m[..., 0]) + jnp.einsum("lmn,vlm->vmn", lp.qc_mn, qn_p[..., 0]) + jnp.einsum("lmn,vlm->vmn", lp.qm_mn, uq_p[..., 1])
    qs1 = jnp.einsum("lmn,vlm->vmn", lp.qe_mn, vq_m[..., 1]) + jnp.einsum("lmn,vlm->vmn", lp.qc_mn, qn_p[..., 1]) - jnp.einsum("lmn,vlm->vmn", lp.qm_mn, uq_p[..., 0])
    qa0 = jnp.einsum("lmn,vlm->vmn", lp.qe_mn, vq_p[..., 0]) + jnp.einsum("lmn,vlm->vmn", lp.qc_mn, qn_m[..., 0]) + jnp.einsum("lmn,vlm->vmn", lp.qm_mn, uq_m[..., 1])
    qa1 = jnp.einsum("lmn,vlm->vmn", lp.qe_mn, vq_p[..., 1]) + jnp.einsum("lmn,vlm->vmn", lp.qc_mn, qn_m[..., 1]) - jnp.einsum("lmn,vlm->vmn", lp.qm_mn, uq_m[..., 0])
    q_mn = jnp.where(lp.sym_mn[None, :, :, None], jnp.stack([qs0, qs1], axis=-1), jnp.stack([qa0, qa1], axis=-1))
    return q_mn[:, lp.m_idx, lp.n_idx, :].reshape((nv, cfg.nesp))


def _mktend_opt(tn, fu, fv, ke, ut, vt, lp: LegendrePack, cfg: PlasimConfig):
    nv = tn.shape[0]
    tn_p, tn_m = _ns_pair(tn, cfg)
    fu_p, fu_m = _ns_pair(fu, cfg)
    fv_p, fv_m = _ns_pair(fv, cfg)
    ke_p, ke_m = _ns_pair(ke, cfg)
    ut_p, ut_m = _ns_pair(ut, cfg)
    vt_p, vt_m = _ns_pair(vt, cfg)
    ds0 = jnp.einsum("lmn,vlm->vmn", lp.qq_mn, ke_p[..., 0]) - jnp.einsum("lmn,vlm->vmn", lp.qe_mn, fv_m[..., 0]) - jnp.einsum("lmn,vlm->vmn", lp.qm_mn, fu_p[..., 1])
    ds1 = jnp.einsum("lmn,vlm->vmn", lp.qq_mn, ke_p[..., 1]) - jnp.einsum("lmn,vlm->vmn", lp.qe_mn, fv_m[..., 1]) + jnp.einsum("lmn,vlm->vmn", lp.qm_mn, fu_p[..., 0])
    ts0 = jnp.einsum("lmn,vlm->vmn", lp.qe_mn, vt_m[..., 0]) + jnp.einsum("lmn,vlm->vmn", lp.qc_mn, tn_p[..., 0]) + jnp.einsum("lmn,vlm->vmn", lp.qm_mn, ut_p[..., 1])
    ts1 = jnp.einsum("lmn,vlm->vmn", lp.qe_mn, vt_m[..., 1]) + jnp.einsum("lmn,vlm->vmn", lp.qc_mn, tn_p[..., 1]) - jnp.einsum("lmn,vlm->vmn", lp.qm_mn, ut_p[..., 0])
    zs0 = jnp.einsum("lmn,vlm->vmn", lp.qe_mn, fu_m[..., 0]) - jnp.einsum("lmn,vlm->vmn", lp.qm_mn, fv_p[..., 1])
    zs1 = jnp.einsum("lmn,vlm->vmn", lp.qe_mn, fu_m[..., 1]) + jnp.einsum("lmn,vlm->vmn", lp.qm_mn, fv_p[..., 0])
    da0 = jnp.einsum("lmn,vlm->vmn", lp.qq_mn, ke_m[..., 0]) - jnp.einsum("lmn,vlm->vmn", lp.qe_mn, fv_p[..., 0]) - jnp.einsum("lmn,vlm->vmn", lp.qm_mn, fu_m[..., 1])
    da1 = jnp.einsum("lmn,vlm->vmn", lp.qq_mn, ke_m[..., 1]) - jnp.einsum("lmn,vlm->vmn", lp.qe_mn, fv_p[..., 1]) + jnp.einsum("lmn,vlm->vmn", lp.qm_mn, fu_m[..., 0])
    ta0 = jnp.einsum("lmn,vlm->vmn", lp.qe_mn, vt_p[..., 0]) + jnp.einsum("lmn,vlm->vmn", lp.qc_mn, tn_m[..., 0]) + jnp.einsum("lmn,vlm->vmn", lp.qm_mn, ut_m[..., 1])
    ta1 = jnp.einsum("lmn,vlm->vmn", lp.qe_mn, vt_p[..., 1]) + jnp.einsum("lmn,vlm->vmn", lp.qc_mn, tn_m[..., 1]) - jnp.einsum("lmn,vlm->vmn", lp.qm_mn, ut_m[..., 0])
    za0 = jnp.einsum("lmn,vlm->vmn", lp.qe_mn, fu_p[..., 0]) - jnp.einsum("lmn,vlm->vmn", lp.qm_mn, fv_m[..., 1])
    za1 = jnp.einsum("lmn,vlm->vmn", lp.qe_mn, fu_p[..., 1]) + jnp.einsum("lmn,vlm->vmn", lp.qm_mn, fv_m[..., 0])
    d_mn = jnp.where(lp.sym_mn[None, :, :, None], jnp.stack([ds0, ds1], axis=-1), jnp.stack([da0, da1], axis=-1))
    t_mn = jnp.where(lp.sym_mn[None, :, :, None], jnp.stack([ts0, ts1], axis=-1), jnp.stack([ta0, ta1], axis=-1))
    z_mn = jnp.where(lp.sym_mn[None, :, :, None], jnp.stack([zs0, zs1], axis=-1), jnp.stack([za0, za1], axis=-1))
    return (
        d_mn[:, lp.m_idx, lp.n_idx, :].reshape((nv, cfg.nesp)),
        t_mn[:, lp.m_idx, lp.n_idx, :].reshape((nv, cfg.nesp)),
        z_mn[:, lp.m_idx, lp.n_idx, :].reshape((nv, cfg.nesp)),
    )


# =============================================================================
# Core Multi-Resolution Coupled Timestep
# =============================================================================

def _plasim_step_impl(
    state: PlasimState,
    consts: PlasimConsts,
    nkits_flag: int = 0,
    sea_acc: Optional[Tuple] = None,
):
    """Single coupled PlaSim timestep (gridpointa -> spectrala -> gridpointd -> spectrald)."""
    cfg = consts.cfg
    lp = consts.lp
    C = consts.scalars

    L = cfg.nlev
    LP = cfg.nlep
    LM = cfg.nlem
    NHOR, NLON, NLAT = cfg.nhor, cfg.nlon, cfg.nlat
    NTRU, NESP, NLSOIL = cfg.ntru, cfg.nesp, cfg.nlsoil

    z_lh = jnp.zeros((L, NHOR), dtype=jnp.float64)
    z_ph = jnp.zeros((LP, NHOR), dtype=jnp.float64)
    z_1h = jnp.zeros((1, NHOR), dtype=jnp.float64)
    z_h = jnp.zeros((NHOR,), dtype=jnp.float64)
    z_ls = jnp.zeros((L, NESP), dtype=jnp.float64)
    sr_rcsq = jnp.sqrt(consts.rcsq)

    # 1. GRIDPOINTA — Batched sp2fc (4L+1) + Batched irfft (6L+3)
    gu_f, gv_f = _dv2uv_opt(state.sd, state.sz, lp, C.plavor, cfg)
    sp_batch = jnp.concatenate([state.sd, state.st, state.sz, state.sq, state.sp[None, :]], axis=0)
    fc_batch = _sp2fc_opt(lp.qi_mn, sp_batch, lp, cfg)
    gpj_f = _sp2fc_opt(lp.qj_mn, state.sp[None, :], lp, cfg)
    gp_f = fc_batch[4 * L]
    gp_fc = gp_f.reshape((NLAT, NLON // 2, 2))
    gpmt_f = jnp.stack([-gp_fc[..., 1] * lp.m_vals, gp_fc[..., 0] * lp.m_vals], axis=-1).reshape((1, NHOR))

    gp_all = _fc2gp_jax(jnp.concatenate([gu_f, gv_f, fc_batch, gpj_f, gpmt_f], axis=0), cfg)
    gu, gv = gp_all[0:L], gp_all[L : 2 * L]
    gd, gt, gz, gq = gp_all[2 * L : 3 * L], gp_all[3 * L : 4 * L], gp_all[4 * L : 5 * L], gp_all[5 * L : 6 * L]
    gp, gpj, gpmt = jnp.exp(gp_all[6 * L]), gp_all[6 * L + 1], gp_all[6 * L + 2]

    # Save (t) ps, u, v for TPCORE FFSL tracer advection (plasim.f90:2091-2095)
    if cfg.nsela > 0:
        dp0 = C.psurf * gp
        du0 = C.cv * gu * sr_rcsq[None, :]
        dv0 = C.cv * gv * sr_rcsq[None, :]

    gq_calcgp = gq if cfg.nqspec == 1 else state.tracer_state.dq_atm
    gtn, gqn, guz, gvz, gvpp, gphi, dw, gut, gvt, gke, guq, gvq, *_ = dyn_calcgp_core(
        NHOR, L, LM, cfg.nqspec,
        consts.sigma, consts.sigmah, consts.dsigma, consts.rdsig,
        consts.t0, consts.t01s2, consts.tkp, consts.c_mat, consts.g_mat, consts.rcsq,
        gu, gv, gt, gd, gz, gq_calcgp, gp, gpj, gpmt,
        z_lh, z_lh, z_lh, z_lh, z_h, z_lh, z_lh, z_lh, z_lh, z_lh, z_lh, z_lh,
        C.akap, C.adv, C.rdbrv, C.psurf, C.ww,
    )

    fc_out = _gp2fc_jax(
        jnp.concatenate([gtn, gqn, gut, gvt, guz, gvz, gke, guq, gvq, gvpp[None, :]], axis=0), cfg
    )
    gtn_f, gqn_f, gut_f, gvt_f = fc_out[0:L], fc_out[L : 2 * L], fc_out[2 * L : 3 * L], fc_out[3 * L : 4 * L]
    guz_f, gvz_f, gke_f, guq_f, gvq_f = (
        fc_out[4 * L : 5 * L], fc_out[5 * L : 6 * L], fc_out[6 * L : 7 * L],
        fc_out[7 * L : 8 * L], fc_out[8 * L : 9 * L],
    )
    gvpp_f = fc_out[9 * L : 9 * L + 1]

    spt = _fc2sp_opt(gvpp_f, lp, cfg)[0]
    sdt, stt, szt = _mktend_opt(gtn_f, gvz_f, guz_f, gke_f, gut_f, gvt_f, lp, cfg)
    sqt = _qtend_opt(gqn_f, guq_f, gvq_f, lp, cfg) if cfg.nqspec == 1 else z_ls

    # 2. SPECTRALA
    sdm, stm, szm, sqm, spm, sdp, stp, szp, sqp, spp, sdt, stt, spt, *_ = dyn_spectrala_core(
        NESP, L, NTRU, 1, cfg.nqspec, nkits_flag,
        consts.dsigma, consts.t0, consts.g_mat, consts.tau_mat, consts.bm1, consts.rnindex, consts.sop,
        state.sdm, state.stm, state.szm, state.sqm, state.spm,
        state.sdp, state.stp, state.szp, state.sqp, state.spp,
        sdt, stt, szt, sqt, spt,
        C.delt, C.delt2, C.pnu, C.pnu21,
    )
    sd, st, sz, sq, sp = sdp, stp, szp, sqp, spp

    # 3. GRIDPOINTD — Batched sp2fc (3L+1) + Batched irfft (5L+1)
    gu_df, gv_df = _dv2uv_opt(sd, sz, lp, C.plavor, cfg)
    tqps_f = _sp2fc_opt(lp.qi_mn, jnp.concatenate([st, sq, sqt, sp[None, :]], axis=0), lp, cfg)
    gp_d_all = _fc2gp_jax(jnp.concatenate([gu_df, gv_df, tqps_f], axis=0), cfg)
    gu_d, gv_d = gp_d_all[0:L], gp_d_all[L : 2 * L]
    gt_d, gq_d, dqt_raw, gp_d = gp_d_all[2 * L : 3 * L], gp_d_all[3 * L : 4 * L], gp_d_all[4 * L : 5 * L], gp_d_all[5 * L]

    dp = C.psurf * jnp.exp(gp_d)
    du = jnp.concatenate([C.cv * gu_d * sr_rcsq[None, :], z_1h], axis=0)
    dv = jnp.concatenate([C.cv * gv_d * sr_rcsq[None, :], z_1h], axis=0)
    dt = jnp.concatenate([C.ct * (gt_d + consts.t0[:, None]), state.dt_surf[None, :]], axis=0)
    if cfg.nqspec == 1:
        dq = jnp.concatenate([gq_d * C.psurf / dp[None, :], state.dq_surf[None, :]], axis=0)
    else:
        dq = jnp.concatenate([state.tracer_state.dq_atm, state.dq_surf[None, :]], axis=0)

    # 3.0 TPCORE FFSL 3D tracer & grid-point humidity transport (plasim.f90:2748-2768)
    dqt_tpcore = z_lh
    dtrace_next = state.tracer_state.dtrace if state.tracer_state is not None else None
    if cfg.nsela > 0 and nkits_flag == 0:
        dtrace_in = state.tracer_state.dtrace
        if cfg.nqspec == 0:
            dq_pre_adv = dq[:L, :]
            dtrace_in = dtrace_in.at[0].set(dq_pre_adv.reshape((L, NLAT, NLON))[:, ::-1, :])
        dtrace_next = tpcore_step(
            dtrace_in, dp0, dp, du0, dv0, du[:L, :], dv[:L, :], consts.tpcore_geom,
            iord=cfg.ffsl_iord, jord=cfg.ffsl_jord, kord=cfg.ffsl_kord,
            cnst=cfg.ffsl_cnst, zcross=cfg.ffsl_zcross,
            mfct=cfg.ffsl_mfct, fill=cfg.ffsl_fill,
        )
        if cfg.nqspec == 0:
            dq_adv = dtrace_next[0][:, ::-1, :].reshape((L, NHOR))
            dq = dq.at[:L, :].set(dq_adv)
            dqt_tpcore = (dq_adv - dq_pre_adv) / C.deltsec

    gudt, gvdt, gtdt, gqdt = z_lh, z_lh, z_lh, z_lh
    dudt, dvdt, dtdt, dqdt = z_ph, z_ph, z_ph, z_ph

    # 3a. Humidity fixer
    dq, gqdt, *_ = misc_fixer_core(
        NHOR, L, LP, NLON, NLAT,
        consts.dsigma, consts.misc_zgw, dp, dq, gqdt, C.delt2, C.psurf,
    )

    # 3b. Surface fluxes & vertical diffusion
    (
        dtdt, dqdt, dudt, dvdt,
        dtsa, dtransh, dtransm,
        dtaux, dtauy, dust3,
        dshfl, dshdt, dlhfl, dlhdt, devap, *_
    ) = flux_surflx_core(
        NHOR, L, LP, 2, 1, 1, 1, cfg.ndheat,
        C.deltsec, C.deltsec2, C.akap, C.ga, C.gascon, C.acpd, C.adv, C.rdbrv,
        C.alv, C.als, C.tmelt, C.ra2, C.ra4,
        consts.sigma, consts.dsigma, dp, consts.dls, state.dz0, state.drhs, state.dwatc,
        dt, dq, du, dv, dtdt, dqdt, dudt, dvdt,
        z_h, z_h, z_h, z_h, z_h, z_h, z_h, z_h, z_h, z_h, z_h,
        C.zumin, C.vdiff_b, C.vdiff_c, C.vdiff_d,
    )
    dtdt, dqdt, dudt, dvdt, *_ = flux_vdiff_core(
        NHOR, L, LP, 1, cfg.ndheat,
        C.deltsec2, C.akap, C.ga, C.gascon, C.acpd, C.adv, C.rdbrv,
        consts.sigma, consts.sigmah, consts.dsigma,
        dt, dq, du, dv, dtdt, dqdt, dudt, dvdt,
        C.zumin, C.vdiff_lamm, C.vdiff_b, C.vdiff_c, C.vdiff_d,
    )

    # 3c. Radiation (solar geometry, ozone, SW, LW, heating tendencies)
    _, _, zcday, zmins = _step2cal30_jax(state.nstep, cfg)
    zcday_sol = jnp.asarray(float(cfg.nperpetual), dtype=jnp.float64) if cfg.nperpetual > 0 else zcday
    if cfg.tidal_lock:
        zmins_sol = jnp.asarray(((180.0 - cfg.substellar_lon) % 360.0) * 4.0, dtype=jnp.float64)
    else:
        zmins_sol = zmins
    gmu0, gdist2, *_ = rad_solang_core(
        NHOR, NLON, NLAT, cfg.ncstsol, cfg.ndcycle, cfg.n_days_per_year, 0, zcday_sol, zmins_sol,
        consts.sid, consts.cola, z_h, 1.0,
        C.dawn, C.solclat, C.solcdec, C.eccen, C.obliqr, C.lambm0, C.mvelpp,
    )
    dqo3, *_ = rad_mko3_core(
        NHOR, L, LP, NLON, NLAT, cfg.no3, cfg.n_days_per_year, 0, zcday,
        consts.sid, consts.sigmah, consts.dsigma, dp, dt, z_lh,
        C.ga, C.gascon, C.a0o3, C.a1o3, C.aco3, C.bo3, C.co3, C.toffo3, C.o3scale,
    )
    dalb_rad, dfu, dfd, dswfl, *_ = rad_swr_core(
        NHOR, L, LP, NLON, NLAT, cfg.ndcycle, 1, 1, gdist2,
        consts.rad_rcl1, consts.rad_rcl2, consts.rad_acl2,
        consts.sigma, consts.dsigma, dp, consts.dls, state.dicec, gmu0,
        dt, dq, state.dql, state.dcc, dqo3, state.dalb,
        z_ph, z_ph, z_ph, C.ga, C.gsol0, C.tswr1, C.tswr2, C.tswr3,
    )
    dftu, dftd, dlwfl, *_ = rad_lwr_core(
        NHOR, L, LP, consts.sigma, consts.sigmah, consts.dsigma, dp, consts.dls,
        dt, dq, state.dql, state.dcc, dqo3, consts.dqco2,
        z_ph, z_ph, z_ph, C.ga, C.clgray, C.th2oc, C.tpofmt, C.acllwr,
    )
    dflux, dtdt, dtdtswr, dtdtlwr, *_ = rad_tendencies_core(
        NHOR, L, LP, consts.dsigma, dp, dq, dswfl, dlwfl,
        z_ph, dtdt, z_lh, z_lh, C.ga, C.acpd, C.adv,
    )

    # 3d. Convection, dry adjustment, large-scale condensation & clouds
    dqt = (dqt_raw * C.psurf * C.ww / dp[None, :]) if cfg.nqspec == 1 else dqt_tpcore
    dtdt, dqdt, dudt, dvdt, dprcl, dprscl, ricclev, ricctot, *_ = rain_kuo_core(
        NHOR, L, LP, 1, 1, 3, cfg.nshallow, 0, cfg.ndheat,
        consts.sigma, consts.sigmah, consts.dsigma, dp, dt, dq, du, dv, dqt,
        dtdt, dqdt, dudt, dvdt, z_lh, z_lh, z_lh, z_h,
        C.ga, C.gascon, C.acpd, C.adv, C.akap, C.rdbrv,
        C.alv, C.als, C.tmelt, C.ra1, C.ra2, C.ra4,
        C.deltsec2, C.rhbeta, C.rbeta, C.pdeep, C.pdeepth, C.rkshallow,
    )
    dtdt, dqdt, *_ = rain_mkdca_core(
        NHOR, L, LP, consts.sigma, consts.dsigma, dt, dq, dtdt, dqdt, C.akap, C.deltsec2,
    )
    dtdt, dqdt, dprll, dprsll, *_ = rain_mklsp_core(
        NHOR, L, LP, consts.sigma, consts.dsigma, dp, dt, dq, dtdt, dqdt, z_lh, z_lh,
        C.acpd, C.adv, C.rdbrv, C.alv, C.tmelt, C.ra1, C.ra2, C.ra4, C.deltsec2,
    )
    dtdt, dqdt, dprc, dprl, dprs, *_ = rain_mkrain_core(
        NHOR, L, LP, 1, consts.sigma, consts.dsigma, dp, dt, dq,
        dprcl, dprll, dprscl, dprsll, dtdt, dqdt, z_h, z_h, z_h,
        C.ga, C.acpd, C.adv, C.rdbrv, C.alv, C.als, C.tmelt,
        C.ra1, C.ra2, C.ra4, C.deltsec2, C.gamma_ev,
    )
    dcc, dql, dqvi, *_ = rain_mkclouds_core(
        NHOR, L, LP, consts.sigma, consts.sigmah, consts.dsigma, consts.rain_rcrit,
        dp, dt, dq, dtdt, dqdt, dw, dprc, ricclev, ricctot,
        z_ph, z_ph, z_h,
        C.ga, C.gascon, C.rdbrv, C.tmelt, C.ra1, C.ra2, C.ra4,
        C.deltsec2, C.solar_day, C.clwcrit1, C.clwcrit2, C.clwfac,
    )

    # 3e. Land surface, soil heat/moisture, snow, river routing & SIMBA dynamic vegetation
    dz0_land = state.dz0
    next_veg_state = state.veg_state
    if cfg.naqua == 0:
        cur_dwmax = state.veg_state.dwmax if (cfg.nveg == 2 and state.veg_state is not None) else consts.dwmax
        cur_dforest = state.veg_state.dforest if (cfg.nveg == 2 and state.veg_state is not None) else consts.dforest
        land_dts, land_dsnowz, land_dsnowt, land_dsoilt, dwater, dsmelt, dsndch, *_ = land_tands_core(
            NHOR, LP, NLSOIL, consts.dls, consts.dglac, consts.dsoilz,
            dshfl, dlhfl, dflux, devap, dprl, dprc, dprs, state.land_dtsm,
            state.land_dts, state.land_dsnowz, state.land_dsnowt, state.land_dsoilt,
            z_h, z_h, z_h,
            C.deltsec, C.tmelt, C.als, C.alv, C.dztop, C.dsmax, C.rhosnow,
            C.soildiff, C.sicediff, C.snowdiff, C.soilcap, C.sicecap, C.snowcap,
        )
        dwatc, drunoff, *_ = land_wandr_core(
            NHOR, consts.dls, dwater, cur_dwmax, state.dwatc, z_h, C.deltsec,
        )
        land_driver, drunoff, *_ = land_mkradv_core(
            NHOR, NLON, NLAT, consts.duroff, consts.dvroff, consts.darea, consts.dls,
            state.land_driver, drunoff, C.deltsec,
        )
        jm1_idx, jm2_idx, zgw2 = _momint_jax(state.nstep + 1, cfg)
        (
            dalbclim, land_dtsm, land_dqs, dsnow, dalb, drhs,
            dtsoil, dtd2, dtd3, dtd4, dtd5, dt, dq, *_
        ) = land_finalize_core(
            NHOR, LP, NLSOIL, jm1_idx, jm2_idx, zgw2,
            consts.dls, consts.dglac, cur_dforest, cur_dwmax, dp, consts.dalbcl,
            land_dts, land_dsnowz, dwatc, land_dsoilt,
            z_h, state.land_dtsm, state.land_dqs, state.dsnow, dalb_rad, state.drhs,
            state.dtsoil, state.dtd2, state.dtd3, state.dtd4, state.dtd5, dt, dq,
            C.tmelt, C.rdbrv, C.ra1, C.ra2, C.ra4,
            C.albsmin, C.albsmax, C.albsminf, C.albsmaxf, C.albgmin, C.albgmax, C.drhsfull,
        )
        if cfg.nveg > 0 and state.veg_state is not None:
            vs = state.veg_state
            vc = consts.veg_consts
            (
                dcveg_n, dcsoil_n, dlai_n, dvsoil_n,
                dz0_land, dwmax_n, drhs, dalb, dforest_n,
                agpp_n, anpp_n, agppl_n, agppw_n, anogrow_n, aresh_n, alitter_n,
            ) = veg_simba_step_core(
                cfg.nveg,
                consts.dls, consts.dglac, vc.dz0climo,
                vc.dagg, vc.dsc, vc.dmr, vc.dgrow,
                dp, dt[L, :], dq[L - 1, :], dfd[LP - 1, :], devap, dwatc, dsnow,
                vs.dcveg, vs.dcsoil, vs.dlai, vs.dvsoil,
                dz0_land, cur_dwmax, drhs, dalb, cur_dforest,
                vs.agpp, vs.anpp, vs.agppl, vs.agppw, vs.anogrow, vs.aresh, vs.alitter,
                C.co2, C.rlue, C.co2conv, C.tau_veg_sec, C.tau_soil_sec, C.rnbiocats, C.ncveg,
                C.deltsec, C.tmelt, C.ra1, C.ra2, C.ra4, C.albsmin, C.albsmax,
            )
            if cfg.nveg == 2:
                # Re-apply glacier mask override after vegstep (landmod.f90:448-458)
                glac_m = (consts.dglac > 0.5) & (consts.dls > 0.0)
                dalb_g = jnp.maximum(
                    C.albgmin,
                    jnp.minimum(C.albgmax, C.albgmax - (C.albgmax - C.albgmin) * (land_dts - 263.16) / (C.tmelt - 263.16)),
                )
                dalb = jnp.where(glac_m, dalb_g, dalb)
                drhs = jnp.where(glac_m, 1.0, drhs)
            next_veg_state = VegState(
                dcveg=dcveg_n, dcsoil=dcsoil_n, dlai=dlai_n, dvsoil=dvsoil_n,
                dforest=dforest_n, dwmax=dwmax_n,
                agpp=agpp_n, anpp=anpp_n, agppl=agppl_n, agppw=agppw_n,
                anogrow=anogrow_n, aresh=aresh_n, alitter=alitter_n,
            )
    else:
        land_dts, land_dtsm, land_dqs = state.land_dts, state.land_dtsm, state.land_dqs
        land_dsnowz, land_dsnowt, land_dsoilt = state.land_dsnowz, state.land_dsnowt, state.land_dsoilt
        dwatc, land_driver, dsnow = state.dwatc, state.land_driver, state.dsnow
        dtsoil, dtd2, dtd3, dtd4, dtd5 = state.dtsoil, state.dtd2, state.dtd3, state.dtd4, state.dtd5
        dsmelt, dsndch, drunoff = z_h, z_h, z_h
        dalb, drhs = dalb_rad, state.drhs

    # 3f. Sea-ice thermodynamics, mixed-layer / full slab ocean & LSG 3D dynamic ocean
    next_oce_deep_t = state.oce_deep_t
    next_lsg_state = state.lsg_state
    if cfg.has_ocean is False:
        new_sea_acc = sea_acc
        xts, xsst, xmld = state.ice_xts, state.ice_xsst, state.ice_xmld
        xicec, xiced, xsnow = state.ice_xicec, state.ice_xiced, state.ice_xsnow
        xicecc, xoheat, ysst = state.ice_xicecc, state.ice_xoheat, state.oce_ysst
        sea_dsst, sea_dts, sea_dqs = state.sea_dsst, state.sea_dts, state.sea_dqs
        dmld, dicec, diced = state.dmld, state.dicec, state.diced
        dz0 = dz0_land
    else:
        sea_m = consts.dls < 0.5
        xheat_step = jnp.where(sea_m, dshfl + dswfl[LP - 1, :] + dlwfl[LP - 1, :] + dlhfl, 0.0)
        xprs_step = jnp.where(sea_m, dprs, 0.0)
        xpme_step = jnp.where(sea_m, dprl + dprc + devap, 0.0)
        xroff_step = jnp.where(sea_m, drunoff, 0.0)
        xtaux_step = jnp.where(sea_m, dtaux, 0.0)
        xtauy_step = jnp.where(sea_m, dtauy, 0.0)

        if nkits_flag > 0:
            # During cold-start nkits steps (seamod.f90:183): accumulate sea fluxes, skip ice/ocean step
            if sea_acc is not None:
                acc_h, acc_p, acc_pme, acc_roff, acc_tx, acc_ty, nacc = sea_acc
            else:
                acc_h, acc_p, acc_pme, acc_roff, acc_tx, acc_ty, nacc = z_h, z_h, z_h, z_h, z_h, z_h, 0
            new_sea_acc = (
                acc_h + xheat_step, acc_p + xprs_step,
                acc_pme + xpme_step, acc_roff + xroff_step,
                acc_tx + xtaux_step, acc_ty + xtauy_step,
                nacc + 1,
            )
            xts, xsst, xmld = state.ice_xts, state.ice_xsst, state.ice_xmld
            xicec, xiced, xsnow = state.ice_xicec, state.ice_xiced, state.ice_xsnow
            xicecc, xoheat, ysst = state.ice_xicecc, state.ice_xoheat, state.oce_ysst
            zsnowold = xsnow
            xsmelt, xsndch = z_h, z_h
            # Seamod still updates surface q, albedo, Charnock z0 over sea
            sea_dsst, sea_dts, sea_dqs = state.sea_dsst, state.sea_dts, state.sea_dqs
            dmld, dicec, diced = state.dmld, state.dicec, state.diced
            dt_sea = jnp.where(sea_m, sea_dts, dt[L, :])
            dqs_sea = C.rdbrv * C.ra1 * jnp.exp(C.ra2 * (dt_sea - C.tmelt) / (dt_sea - C.ra4)) / dp
            dqs_sea = dqs_sea / (1.0 - (1.0 / C.rdbrv - 1.0) * dqs_sea)
            sea_dqs = jnp.where(sea_m, dqs_sea, sea_dqs)
            dt = dt.at[L, :].set(dt_sea)
            dq = dq.at[L, :].set(jnp.where(sea_m, dqs_sea, dq[L, :]))
            zz0 = jnp.maximum(
                C.charnock * jnp.sqrt(dtaux * dtaux + dtauy * dtauy) * C.gascon * dt_sea / (C.ga * dp),
                C.dz0sea,
            )
            drhs = jnp.where(sea_m, C.drhssea * (1.0 - dicec) + C.drhsice * dicec, drhs)
            dalb = jnp.where(
                sea_m,
                C.albsea * (1.0 - dicec) + dicec * jnp.minimum(C.albice, 0.5 + 0.025 * (273.0 - sea_dts)),
                dalb,
            )
            dz0 = jnp.where(sea_m, zz0 * (1.0 - dicec) + C.dz0ice * dicec, dz0_land)
        else:
            new_sea_acc = None
            if sea_acc is not None:
                acc_h, acc_p, acc_pme, acc_roff, acc_tx, acc_ty, nacc = sea_acc
                denom = float(nacc + 1)
                xheat = (acc_h + xheat_step) / denom
                xprs = (acc_p + xprs_step) / denom
                xpme = (acc_pme + xpme_step) / denom
                xroff = (acc_roff + xroff_step) / denom
                xtaux = (acc_tx + xtaux_step) / denom
                xtauy = (acc_ty + xtauy_step) / denom
            else:
                xheat = xheat_step
                xprs = xprs_step
                xpme = xpme_step
                xroff = xroff_step
                xtaux = xtaux_step
                xtauy = xtauy_step

            zsnowold = jnp.where(consts.ice_xls < 0.5, state.ice_xsnow, 0.0)
            zicedold = jnp.where(consts.ice_xls < 0.5, state.ice_xiced, 0.0)

            if consts.ocean_full is None:
                # Default 1-layer uncoupled slab fast path (100% bit-for-bit unchanged)
                add_sn = state.ice_xicec >= C.cicemin
                xsnow = jnp.where(add_sn, state.ice_xsnow + xprs * C.xdt, state.ice_xsnow)
                xprs = jnp.where(add_sn, 0.0, xprs)
                xts, xqmelt, xtsflux, *_ = sea_ice_skintemp_core(
                    NHOR, xheat, state.ice_xsst, state.ice_xiced, xsnow, state.ice_xts, z_h, z_h,
                    C.tmelt, C.crhoi, C.crhosn, C.cpi, C.ckapi, C.ckapsn,
                    C.xdt, C.xmind, C.xmaxd,
                )
                xfluxc, xcflux, xcfluxf, *_ = sea_ice_mkcflux_core(
                    NHOR, 0, 1, xheat, state.ice_xsst, xts, state.ice_xiced, xsnow, z_h, z_h, z_h,
                    C.tfreeze, C.crhosn, C.ckapi, C.ckapsn, C.xmind, C.xmaxd,
                )
                xprs, xsnow, xcflux, xsmelt, xsmflx, xscflx, xstoi, *_ = sea_ice_subsnow_core(
                    NHOR, consts.ice_xls, state.ice_xicec, state.ice_xiced, xqmelt, xprs, xsnow, xcflux,
                    z_h, z_h, z_h, z_h,
                    C.crhos, C.crhoi, C.clfsn, C.xdt, C.cicemin,
                )
                xiced, xicecc, xicec, xsnow, xcflux, ximelt, xsmelt, xsmflx, xsndch, *_ = sea_ice_mkice_and_cap_core(
                    NHOR, consts.ice_xls, consts.ice_xgw, state.ice_xsst, state.ice_xoheat, xscflx, xcfluxf, zicedold,
                    state.ice_xiced, state.ice_xicecc, state.ice_xicec, xsnow, xcflux,
                    z_h, xsmelt, xsmflx, z_h,
                    C.tfreeze, C.crhoi, C.clfi, C.clfsn, C.xdt, C.xmaxd, C.thicec,
                )
                yheat = jnp.where(consts.ice_xls < 0.5, xcflux, 0.0)
                ysst, yiflux, *_ = sea_ocean_mksst_core(
                    NHOR, 1, 0, consts.oce_yls, xiced, yheat, state.oce_ymld, state.oce_ysst, z_h,
                    C.tfreeze, C.crhos, C.cps, C.dtmix,
                )
            else:
                # Extended Ocean / Sea-Ice forcing modes & LSG 3D Dynamic Ocean
                of = consts.ocean_full
                jm1_i0, jm2_i0, gw2_i0 = _momint_jax_0b(state.nstep, cfg, cfg.nperpetual_ice)
                xclssto = (1.0 - gw2_i0) * of.xclsst[jm1_i0] + gw2_i0 * of.xclsst[jm2_i0]
                jm1_i, jm2_i, gw2_i = _momint_jax_0b(state.nstep + 1, cfg, cfg.nperpetual_ice)
                xclsst2 = (1.0 - gw2_i) * of.xclsst[jm1_i] + gw2_i * of.xclsst[jm2_i]
                xcliced2 = jnp.maximum((1.0 - gw2_i) * of.xcliced[jm1_i] + gw2_i * of.xcliced[jm2_i], 0.0)
                xclicec2 = jnp.maximum((1.0 - gw2_i) * of.xclicec[jm1_i] + gw2_i * of.xclicec[jm2_i], 0.0)
                xclicec2 = jnp.where(xcliced2 <= 0.0, 0.0, xclicec2)
                xflxice_clim = (1.0 - gw2_i) * of.xflxice[jm1_i] + gw2_i * of.xflxice[jm2_i]

                if cfg.nsnow == 1:
                    add_sn = state.ice_xicec >= C.cicemin
                    xsnow = jnp.where(add_sn, state.ice_xsnow + xprs * C.xdt, state.ice_xsnow)
                    xprs = jnp.where(add_sn, 0.0, xprs)
                else:
                    xsnow = state.ice_xsnow

                if cfg.ntskin == 1:
                    xts, xqmelt, xtsflux, *_ = sea_ice_skintemp_core(
                        NHOR, xheat, state.ice_xsst, state.ice_xiced, xsnow, state.ice_xts, z_h, z_h,
                        C.tmelt, C.crhoi, C.crhosn, C.cpi, C.ckapi, C.ckapsn,
                        C.xdt, C.xmind, C.xmaxd,
                    )
                else:
                    xts = jnp.where(
                        state.ice_xiced + (1.0e3 / C.crhosn) * xsnow >= 0.1,
                        xclsst2,
                        state.ice_xsst,
                    )
                    xqmelt = z_h

                xfluxc, xcflux, xcfluxf, *_ = sea_ice_mkcflux_core(
                    NHOR, cfg.nfluko_ice, cfg.nice, xheat, state.ice_xsst, xts, state.ice_xiced, xsnow,
                    z_h, z_h, z_h, C.tfreeze, C.crhosn, C.ckapi, C.ckapsn, C.xmind, C.xmaxd,
                )
                if cfg.nsnow == 1:
                    xprs, xsnow, xcflux, xsmelt, xsmflx, xscflx, xstoi, *_ = sea_ice_subsnow_core(
                        NHOR, consts.ice_xls, state.ice_xicec, state.ice_xiced, xqmelt, xprs, xsnow, xcflux,
                        z_h, z_h, z_h, z_h,
                        C.crhos, C.crhoi, C.clfsn, C.xdt, C.cicemin,
                    )
                else:
                    xsnow, xsmelt, xsmflx, xscflx = z_h, z_h, z_h, z_h

                (
                    xiced, xicecc, xicec, xsnow, xcflux, ximelt, xsmelt, xsmflx, xsndch, _,
                ) = sea_ice_mkice_and_cap_full_core(
                    NHOR, cfg.nice, cfg.nfluko_ice,
                    consts.ice_xls, consts.ice_xgw, state.ice_xsst, state.ice_xoheat, xscflx, xcfluxf, zicedold,
                    state.ice_xiced, state.ice_xicecc, state.ice_xicec, xsnow, xcflux,
                    z_h, xsmelt, xsmflx, z_h,
                    xclssto, xcliced2, xclicec2, xflxice_clim,
                    C.tfreeze, C.crhoi, C.clfi, C.clfsn, C.xdt, C.xmaxd, C.thicec, C.taunc_ice_sec,
                )

                jm1_oc, jm2_oc, gw2_oc = _momint_jax_0b(state.nstep + 1, cfg, cfg.nperpetual_ocean)
                yclsst2 = (1.0 - gw2_oc) * of.yclsst[jm1_oc] + gw2_oc * of.yclsst[jm2_oc]
                yfsst_clim = (1.0 - gw2_oc) * of.yfsst[jm1_oc] + gw2_oc * of.yfsst[jm2_oc]

                yheat = jnp.where(consts.ice_xls < 0.5, xcflux, 0.0)
                ysst_layers_in = state.oce_deep_t if state.oce_deep_t is not None else state.oce_ysst[None, :]

                if cfg.nlsg > 0 and state.lsg_state is not None:
                    yicesnow = xiced * (C.crhoi / 1000.0) + xsnow
                    imon_cur, _, _, _ = _step2cal30_jax(state.nstep, cfg)
                    month_0b = (imon_cur - jnp.int32(1)) % jnp.int32(12)
                    next_lsg_state, yfldo_raw, zsst_lsg_ovr = lsg_couple_step(
                        state.lsg_state, consts.lsg_consts, consts.lsg_cpl,
                        state.nstep, month_0b,
                        ysst_layers_in[0], xtaux, xtauy, xpme, xroff, yicesnow, yheat,
                    )
                    yfldo = yfldo_raw if cfg.nlsg < 2 else z_h
                else:
                    yfldo = z_h
                    zsst_lsg_ovr = ysst_layers_in[0]

                ysst_layers_out, yiflux, _ = ocean_step_full_core(
                    NLAT, NLON, cfg.nocean, cfg.nfluko_ocean, cfg.nhdiff_ocean,
                    consts.oce_yls, xiced, yheat, yfldo,
                    of.ymld_layers, ysst_layers_in, yclsst2, xcliced2, yfsst_clim,
                    of.hdiffk, of.vdiffk, of.dlam, of.cphi, of.dphi, of.cphih, of.dmue,
                    C.tfreeze, C.crhos, C.crhoi, C.cps, C.clfi, C.dtmix, C.taunc_ocean_sec,
                )
                if cfg.nlsg >= 2:
                    trig_lsg = (state.nstep % jnp.int32(cfg.naomod)) == jnp.int32(cfg.naomod - 1)
                    ysst_top_ovr = jnp.where(trig_lsg & (consts.oce_yls < 1.0), zsst_lsg_ovr, ysst_layers_out[0])
                    ysst_layers_out = ysst_layers_out.at[0].set(ysst_top_ovr)

                ysst = ysst_layers_out[0]
                if state.oce_deep_t is not None:
                    next_oce_deep_t = ysst_layers_out

            xsst, xmld, xoheat = ysst, state.oce_ymld, -yiflux
            (
                sea_dsst, sea_dts, sea_dqs, dmld, dicec, diced, dsnow, dsmelt, dsndch,
                drhs, dalb, dz0, dt, dq, *_
            ) = sea_finalize_core(
                NHOR, LP, consts.dls, dp, dtaux, dtauy,
                xts, xsst, xmld, xicec, xiced, xsnow, xsmelt, xsndch, zsnowold,
                state.sea_dsst, state.sea_dts, state.sea_dqs, state.dmld,
                state.dicec, state.diced, dsnow, dsmelt, dsndch,
                drhs, dalb, dz0_land, dt, dq,
                C.ga, C.gascon, C.rdbrv, C.ra1, C.ra2, C.ra4, C.tmelt,
                C.albsea, C.albice, C.dz0sea, C.dz0ice, C.drhssea, C.drhsice,
                C.charnock, C.xdt,
            )

    # 3g. Diabatic tendencies -> spectral space (batched 4L rfft + 2L fc2sp)
    gudt = dudt[:L, :] / sr_rcsq[None, :] / C.cv / C.ww + gudt
    gvdt = dvdt[:L, :] / sr_rcsq[None, :] / C.cv / C.ww + gvdt
    gtdt = dtdt[:L, :] / C.ct / C.ww + gtdt
    gqdt = dqdt[:L, :] * dp[None, :] / C.ww / C.psurf + gqdt
    diab_f = _gp2fc_jax(jnp.concatenate([gtdt, gqdt, gudt, gvdt], axis=0), cfg)
    tq_sp = _fc2sp_opt(diab_f[0 : 2 * L], lp, cfg)
    stt_d, sqt_d = tq_sp[0:L], tq_sp[L : 2 * L]
    sdt_d, szt_d = _uv2dv_opt(diab_f[2 * L : 3 * L], diab_f[3 * L : 4 * L], lp, cfg)

    # Grid-point moisture forward update at end of gridpointd (plasim.f90:2967)
    if cfg.nqspec == 0:
        dq_atm_next = dq[:L, :] + dqdt[:L, :] * C.deltsec
        dq_for_mkdheat = dq.at[:L, :].set(dq_atm_next)
    else:
        dq_atm_next = state.tracer_state.dq_atm if state.tracer_state is not None else None
        dq_for_mkdheat = dq
    next_tracer_state = (
        TracerState(dq_atm=dq_atm_next, dtrace=dtrace_next)
        if state.tracer_state is not None
        else None
    )

    # 4. SPECTRALD + Batched mkdheat (3L dv2uv + 6L irfft)
    sdp, stp, szp, sqp, spp, sdt_d, stt_d, szt_d, sqt_d, zsdt1, zsdt2, zszt1, zszt2, *_ = dyn_spectrald_step1_core(
        NESP, L, cfg.nqspec, 1 if cfg.dampsp > 0.0 else 0,
        consts.damp, consts.tfrc, consts.tdissd, consts.tdissz, consts.tdisst, consts.tdissq,
        consts.srp, consts.sakpp,
        sdp, stp, szp, sqp, spp, sdt_d, stt_d, szt_d, sqt_d,
        z_ls, z_ls, z_ls, z_ls,
        C.plavor, C.delt2, C.dampsp,
    )
    if cfg.ndheat > 0:
        d3 = jnp.concatenate([sdp, sdp + zsdt1 * C.delt2, sdp + zsdt2 * C.delt2], axis=0)
        z3 = jnp.concatenate([szp, szp + zszt1 * C.delt2, szp + zszt2 * C.delt2], axis=0)
        u3_f, v3_f = _dv2uv_opt(d3, z3, lp, C.plavor, cfg)
        uv6 = _fc2gp_jax(jnp.concatenate([u3_f, v3_f], axis=0), cfg)
        zu, zun1, zun2 = uv6[0:L], uv6[L : 2 * L], uv6[2 * L : 3 * L]
        zv, zvn1, zvn2 = uv6[3 * L : 4 * L], uv6[4 * L : 5 * L], uv6[5 * L : 6 * L]

        zdtdt1, zdekin, *_ = dyn_mkdheat_grid_core(
            NHOR, L, LP, consts.dsigma, consts.rcsq, dp, dq_for_mkdheat,
            zu, zv, zun1, zvn1, zun2, zvn2, z_lh, z_lh,
            C.adv, C.ww, C.cv, C.ct, C.ga, C.acpd, C.deltsec2,
        )
        dh_sp = _fc2sp_opt(_gp2fc_jax(jnp.concatenate([zdtdt1, zdekin], axis=0), cfg), lp, cfg)
        zstt1, zsdef = dh_sp[0:L], dh_sp[L : 2 * L]
        m0_mask = (jnp.arange(NESP) == 0)[None, :]
        zsdef_m0 = jnp.where(m0_mask, zsdef, 0.0)
        zdekin_g = _fc2gp_jax(_sp2fc_opt(lp.qi_mn, zsdef_m0, lp, cfg), cfg)
        zdtdt2 = (
            -zdekin_g * 0.5 / C.acpd / (1.0 + C.adv * dq_for_mkdheat[:L, :])
            / dp[None, :] * C.ga / consts.dsigma[:, None] / C.ct / C.ww
        )
        zstt2 = _fc2sp_opt(_gp2fc_jax(zdtdt2, cfg), lp, cfg)
        stt_d = stt_d + zstt1 + zstt2

    # Initial divergence damping countdown for steep orography (plasim.f90:3406-3411, e.g. Mars)
    if cfg.ndivdamp > 0:
        n_start_step = cfg.ntspd * (
            cfg.n_start_year * cfg.n_days_per_year
            + (cfg.n_start_month - 1) * cfg.n_days_per_month
        )
        if nkits_flag > 0:
            rem = jnp.int32(cfg.ndivdamp - (cfg.nkits - nkits_flag))
        else:
            rem = jnp.int32(cfg.ndivdamp - cfg.nkits) - (state.nstep - jnp.int32(n_start_step))
        zdd = jnp.where(rem > 0, 1.0 / (1.0 + rem.astype(jnp.float64) * 0.02), 1.0)
        sdp_in = (sdp + C.delt2 * sdt_d) * zdd
        sdt_in = z_ls
    else:
        sdp_in = sdp
        sdt_in = sdt_d

    sdm, stm, szm, sqm, spm, sdp, stp, szp, sqp, *_ = dyn_spectrald_step2_core(
        NESP, L, cfg.nqspec, nkits_flag, sdt_in, stt_d, szt_d, sqt_d,
        sdm, stm, szm, sqm, spm, sdp_in, stp, szp, sqp, spp,
        C.delt2, C.pnu,
    )

    next_nstep = state.nstep if nkits_flag > 0 else (state.nstep + jnp.int32(1))
    next_state = PlasimState(
        nstep=next_nstep,
        sd=sdp, st=stp, sz=szp, sq=sqp, sp=spp,
        sdm=sdm, stm=stm, szm=szm, sqm=sqm, spm=spm,
        sdp=sdp, stp=stp, szp=szp, sqp=sqp, spp=spp,
        dt_surf=dt[L, :], dq_surf=dq[L, :],
        dcc=dcc, dql=dql, dalb=dalb, drhs=drhs, dz0=dz0,
        land_dts=land_dts, land_dtsm=land_dtsm, land_dqs=land_dqs,
        land_dsnowz=land_dsnowz, land_dsnowt=land_dsnowt, land_dsoilt=land_dsoilt,
        dwatc=dwatc, land_driver=land_driver, dsnow=dsnow,
        dtsoil=dtsoil, dtd2=dtd2, dtd3=dtd3, dtd4=dtd4, dtd5=dtd5,
        ice_xts=xts, ice_xsst=xsst, ice_xmld=xmld, ice_xicec=xicec,
        ice_xiced=xiced, ice_xsnow=xsnow, ice_xicecc=xicecc, ice_xoheat=xoheat,
        oce_ysst=ysst, oce_ymld=xmld,
        sea_dsst=sea_dsst, sea_dts=sea_dts, sea_dqs=sea_dqs, dmld=dmld,
        dicec=dicec, diced=diced, dsmelt=dsmelt, dsndch=dsndch,
        oce_deep_t=next_oce_deep_t,
        veg_state=next_veg_state,
        tracer_state=next_tracer_state,
        lsg_state=next_lsg_state,
    )
    diag = dict(
        dt=dt, dq=dq_for_mkdheat, du=du, dv=dv, dp=dp,
        dswfl=dswfl, dlwfl=dlwfl, dshfl=dshfl, dlhfl=dlhfl,
        dprc=dprc, dprl=dprl, dprs=dprs, dcc=dcc, dql=dql,
    )
    if nkits_flag > 0:
        return next_state, new_sea_acc
    return next_state, diag


# =============================================================================
# Public JIT-Compiled Integration API
# =============================================================================

@jax.jit
def plasim_step(state: PlasimState, consts: PlasimConsts) -> PlasimState:
    """JIT-compiled single coupled PlaSim timestep."""
    next_state, _ = _plasim_step_impl(state, consts)
    return next_state


@jax.jit
def plasim_step_with_diag(state: PlasimState, consts: PlasimConsts):
    """JIT-compiled single coupled PlaSim timestep returning ``(next_state, diag_dict)``."""
    return _plasim_step_impl(state, consts)


@partial(jax.jit, static_argnums=(2,))
def plasim_run(state: PlasimState, consts: PlasimConsts, n_steps: int) -> PlasimState:
    """Device-resident multi-step coupled PlaSim integration via ``lax.scan`` (0 host sync)."""
    def _body(s, _):
        s_next, _ = _plasim_step_impl(s, consts)
        return s_next, None
    final_state, _ = lax.scan(_body, state, None, length=n_steps)
    return final_state


def run_cold_start_warmup(
    state: PlasimState,
    consts: PlasimConsts,
    include_step0: bool = False,
) -> PlasimState:
    """Execute PlaSim's cold-start ``nkits`` small-timestep startup (plasim.f90::master).

    Steps through ``k = nkits, ..., 1`` with halved/doubled timesteps
    ``delt / 2**k`` and recomputed semi-implicit matrices ``bm1``.

    If ``include_step0=True``, also advances the first full timestep (step 0)
    with exact ``(nkits + 1)``-step sea-flux averaging matching Fortran ``master``.
    """
    from .init import makebm

    cfg = consts.cfg
    if cfg.nkits <= 0:
        return plasim_step(state, consts) if include_step0 else state

    base_delt = float(consts.scalars.delt)
    base_deltsec = float(consts.scalars.deltsec)
    cur = state
    sea_acc = None

    for k in range(cfg.nkits, 0, -1):
        scale = 1.0 / float(1 << k)
        d_k = base_delt * scale
        ds_k = base_deltsec * scale
        bm1_k = jnp.asarray(
            makebm(cfg.nlev, cfg.ntru, d_k, consts.t0, consts.dsigma, consts.g_mat, consts.tau_mat),
            dtype=jnp.float64,
        )
        sc_k = consts.scalars._replace(
            delt=jnp.asarray(d_k, dtype=jnp.float64),
            delt2=jnp.asarray(2.0 * d_k, dtype=jnp.float64),
            deltsec=jnp.asarray(ds_k, dtype=jnp.float64),
            deltsec2=jnp.asarray(2.0 * ds_k, dtype=jnp.float64),
        )
        c_k = replace(consts, bm1=bm1_k, scalars=sc_k)
        cur, sea_acc = _plasim_step_impl(cur, c_k, nkits_flag=k, sea_acc=sea_acc)

    if include_step0:
        cur, _ = _plasim_step_impl(cur, consts, nkits_flag=0, sea_acc=sea_acc)
    return cur


def plasim_cold_start_run(
    state_raw: PlasimState,
    consts: PlasimConsts,
    n_steps: int,
) -> PlasimState:
    """Exact Fortran-equivalent cold-start integration (``nkits`` + step 0 + ``n_steps - 1``)."""
    if n_steps <= 0:
        return state_raw
    s1 = run_cold_start_warmup(state_raw, consts, include_step0=True)
    if n_steps == 1:
        return s1
    return plasim_run(s1, consts, n_steps - 1)
