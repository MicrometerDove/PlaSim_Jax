"""Hamburg Large Scale Geostrophic (LSG) 3D Dynamic Ocean GCM in pure JAX.

Verbatim FP64 port of upstream PlaSim ``lsg/src/lsgmod.f90`` (Arakawa E-grid,
72 x 76 x 22 layers):
  - UNESCO-1983 equation of state (``rhof1``) with upstream pressure scaling.
  - Convective adjustment + pole-to-equator Bottom Boundary Layer (BBL) downslope
    mixing (``dens``).
  - Exact quasi-geostrophic / implicit-free-surface barotropic solver (``matrix`` +
    ``uvtrop2``), using precomputed static ``M_inv @ b`` on GPU (~0.15 ms/solve,
    matching banded Gaussian elimination to ~1e-14).
  - 2-pass 8-iteration damped Jacobi baroclinic solver with vertical density
    predictor-corrector (``geost2``) and continuity (``cont2``).
  - 8-subcycle 3rd-order QUICK predictor-corrector tracer advection with
    horizontal/vertical diffusion, E-grid checkerboard-damped SSH ``mkdzeta``,
    gravity-wave SSH diffusion ``difzet``, and strait smoother (``adv_quick``).
  - Upper-layer mixed-layer prescription and freshwater dilution (``mixg``).

All 3D arrays use ``(ken, jen, ien) = (22, 76, 72)`` (top-to-bottom, North-to-South
with 2-row polar halos at ``j=0,1`` and ``j=74,75``, periodic West-to-East).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
from typing import NamedTuple, Optional, Tuple
import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

jax.config.update("jax_enable_x64", True)

# LSG physical constants (lsgmod.f90::inicoz, lines 3176-3208)
LSG_IEN = 72
LSG_JEN = 76
LSG_KEN = 22
LSG_G = 9.80665
LSG_RHONUL = 1030.0
LSG_CP = 4180.0
LSG_TKELVIN = 273.16
LSG_TFREEZ = -1.91
LSG_SALICC = 0.0
LSG_FRIH = 4.0e5
LSG_ERDRAD = 6371000.0
LSG_ERDROT = 4.0 * math.pi / 86164.0
LSG_BBLTHICK = 300.0
LSG_DU_22 = np.array(
    [25., 75., 125., 175., 225., 275., 350., 450., 550., 650., 750., 850.,
     950., 1100., 1300., 1500., 1800., 2250., 2750., 3500., 4500., 5500., 6500.],
    dtype=np.float64,
)
LSG_DU_11 = np.array(
    [25., 75., 150., 250., 450., 700., 1000., 2000., 3000., 4000., 5000., 7000.],
    dtype=np.float64,
)

# Isolated strait smoother coordinates (1-based Fortran -> 0-based (j, i))
_ISO_POINTS_0B = ((24, 14), (24, 12), (24, 10), (28, 66), (11, 43))


_LSG_AUX_FIELDS = ("ien", "jen", "ken", "kiterm", "naqua")
_LSG_ARR_FIELDS = (
    "dt", "du", "ddu", "dw", "ddw", "dl", "dli", "dphi", "dpin", "ff",
    "depth", "depp", "cofric", "wet", "ddz", "wetvec", "delta", "hred",
    "lsmv", "ibo", "ibbl", "a_th", "a_tv",
    "quick_z1", "quick_z2", "curv_zp", "curv_zn",
    "wet_j", "wet_i", "skal", "m_inv",
)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class LSGConsts:
    """Static LSG geometry, bathymetry, QUICK weights, and barotropic inverse."""
    ien: int
    jen: int
    ken: int
    kiterm: int
    naqua: int
    dt: jax.Array            # scalar LSG timestep [s] (kdcoup * 86400)
    du: jax.Array            # (ken+1,) layer center depths [m]
    ddu: jax.Array           # (ken+1,) layer center spacings [m]
    dw: jax.Array            # (ken,) layer bottom depths [m]
    ddw: jax.Array           # (ken,) nominal layer thicknesses [m]
    dl: jax.Array            # (jen,) zonal grid spacing [m]
    dli: jax.Array           # (jen,) 1 / dl
    dphi: jax.Array          # scalar meridional grid spacing [m]
    dpin: jax.Array          # scalar 1 / dphi
    ff: jax.Array            # (jen,) Coriolis parameter [s^-1]
    depth: jax.Array         # (jen, ien) vector-point bathymetry [m]
    depp: jax.Array          # (jen, ien) scalar-point bathymetry [m]
    cofric: jax.Array        # (jen, ien) horizontal friction coeff [s^-1]
    wet: jax.Array           # (ken, jen, ien) 3D scalar wet mask (0/1)
    ddz: jax.Array           # (ken, jen, ien) 3D scalar partial-cell thickness [m]
    wetvec: jax.Array        # (ken, jen, ien) 3D vector wet mask (0/1)
    delta: jax.Array         # (ken, jen, ien) 3D vector layer thickness [m]
    hred: jax.Array          # (ken, jen, ien) 3D reduced depth [m]
    lsmv: jax.Array          # (jen, ien) bool active vector mask (j=2..jen-3)
    ibo: jax.Array           # (jen, ien) int32 deepest wet scalar level (0=land, 1..ken)
    ibbl: jax.Array          # (jen, ien) int32 BBL direction (0..5)
    a_th: jax.Array          # (ken,) horizontal tracer diffusivity [m^2/s]
    a_tv: jax.Array          # (ken,) vertical tracer diffusivity [m^2/s]
    quick_z1: jax.Array      # (ken, jen, ien)
    quick_z2: jax.Array      # (ken, jen, ien)
    curv_zp: jax.Array       # (3, ken, jen, ien)
    curv_zn: jax.Array       # (3, ken, jen, ien)
    # Barotropic linear solver (M_inv @ b)
    wet_j: jax.Array         # (n_wet,) int32 row indices of lsmv==True
    wet_i: jax.Array         # (n_wet,) int32 col indices of lsmv==True
    skal: jax.Array          # (2*n_wet,) row scaling factors
    m_inv: jax.Array         # (2*n_wet, 2*n_wet) dense inverse of scaled barotropic matrix

    def tree_flatten(self):
        return (
            tuple(getattr(self, f) for f in _LSG_ARR_FIELDS),
            tuple(getattr(self, f) for f in _LSG_AUX_FIELDS),
        )

    @classmethod
    def tree_unflatten(cls, aux, children):
        kw = dict(zip(_LSG_ARR_FIELDS, children))
        kw.update(zip(_LSG_AUX_FIELDS, aux))
        return cls(**kw)


class LSGState(NamedTuple):
    """Prognostic 3D LSG ocean state carried across PlaSim timesteps."""
    nt: jax.Array            # int32 LSG step counter
    t: jax.Array             # (ken, jen, ien) potential temperature [deg C]
    s: jax.Array             # (ken, jen, ien) salinity [psu]
    u: jax.Array             # (ken, jen, ien) baroclinic/barotropic mode u
    v: jax.Array             # (ken, jen, ien) baroclinic/barotropic mode v
    ub: jax.Array            # (jen, ien) barotropic u [m/s]
    vb: jax.Array            # (jen, ien) barotropic v [m/s]
    utotold: jax.Array       # (ken, jen, ien) previous total u [m/s]
    vtotold: jax.Array       # (ken, jen, ien) previous total v [m/s]
    wold: jax.Array          # (ken, jen, ien) previous vertical velocity w [m/s]
    zeta: jax.Array          # (jen, ien) free-surface height + ice equiv [m]
    sice: jax.Array          # (jen, ien) sea-ice liquid-water equiv depth [m]
    # PlaSim-side coupling persistence & naomod-step accumulators
    yfldo: jax.Array         # (nhor,) deep ocean heat flux into PlaSim ML [W/m^2]
    acc_sst: jax.Array       # (nhor,) accumulated PlaSim SST [K]
    acc_taux: jax.Array      # (nhor,) accumulated wind stress x [Pa]
    acc_tauy: jax.Array      # (nhor,) accumulated wind stress y [Pa]
    acc_pme: jax.Array       # (nhor,) accumulated P-E [m/s]
    acc_roff: jax.Array      # (nhor,) accumulated runoff [m/s]
    acc_ice: jax.Array       # (nhor,) accumulated ice+snow H2O eq [m]
    acc_heat: jax.Array      # (nhor,) accumulated heat flux [W/m^2]
    acc_n: jax.Array         # int32 steps accumulated since last LSG step


# =============================================================================
# 1. UNESCO-1983 Equation of State (lsgmod.f90::rhof1)
# =============================================================================

def rhof1(tp, s, p_bar):
    """Exact upstream ``lsgmod.f90::rhof1`` (lines 7802-7951).

    Args:
      tp: potential temperature [deg C]
      s: salinity [psu]
      p_bar: pressure [bar] (scalar or broadcastable array)
    """
    a0, a1, a2, a3, a4, a5 = 999.842594, 6.793952e-2, -9.095290e-3, 1.001685e-4, -1.120083e-6, 6.536332e-9
    b0, b1, b2, b3, b4 = 8.24493e-1, -4.0899e-3, 7.6438e-5, -8.2467e-7, 5.3875e-9
    c0, c1, c2 = -5.72466e-3, 1.0227e-4, -1.6546e-6
    d0 = 4.8314e-4
    e0, e1, e2, e3, e4 = 19652.21, 148.4206, -2.327105, 1.360477e-2, -5.155288e-5
    f0, f1, f2, f3 = 54.6746, -0.603459, 1.09987e-2, -6.1670e-5
    g0, g1, g2 = 7.944e-2, 1.6483e-2, -5.3009e-4
    h0, h1, h2, h3 = 3.239908, 1.43713e-3, 1.16092e-4, -5.77905e-7
    ai0, ai1, ai2 = 2.2838e-3, -1.0981e-5, -1.6078e-6
    aj0 = 1.91075e-4
    ak0, ak1, ak2 = 8.50935e-5, -6.12293e-6, 5.2787e-8
    am0, am1, am2 = -9.9348e-7, 2.0816e-8, 9.1697e-10
    aa1, aa2, aa3, aa4 = 3.6504e-4, 8.3198e-5, -5.4065e-7, 4.0274e-9
    aa5, aa6, aa7, aa8 = 1.7439e-5, -2.9778e-7, 8.9309e-7, -3.1628e-8
    aa9, aa10, aa11, aa12 = 2.1987e-10, 4.1057e-9, -1.6056e-10, 5.0484e-12

    p = p_bar
    t = tp + p * (aa1 + aa2 * tp + p * (aa7 + aa8 * tp + p * aa11))
    t = (
        tp
        + p * (aa1 + (aa2 + (aa3 + aa4 * t) * t) * t)
        + p * (s - 35.0) * (aa5 + aa6 * t)
        + p * p * (aa7 + (aa8 + aa9 * t) * t)
        - aa10 * (s - 35.0) * p * p
        + p * p * p * (aa11 + aa12 * t)
    )
    s_pos = jnp.maximum(s, 0.0)
    s3h = jnp.sqrt(s_pos * s_pos * s_pos)
    rho0 = (
        a0 + t * (a1 + t * (a2 + t * (a3 + t * (a4 + t * a5))))
        + s * (b0 + t * (b1 + t * (b2 + t * (b3 + t * b4))))
        + d0 * s * s
        + s3h * (c0 + t * (c1 + c2 * t))
    )
    sec_k = (
        p * (
            h0 + t * (h1 + t * (h2 + t * h3))
            + s * (ai0 + t * (ai1 + ai2 * t))
            + aj0 * s3h
            + (ak0 + t * (ak1 + t * ak2) + s * (am0 + t * (am1 + t * am2))) * p
        )
        + e0 + t * (e1 + t * (e2 + t * (e3 + t * e4)))
        + s * (f0 + t * (f1 + t * (f2 + t * f3)))
        + s3h * (g0 + t * (g1 + g2 * t))
    )
    valid = (tp != 0.0) & (s != 0.0)
    denom = 1.0 - p / jnp.where(valid & (jnp.abs(sec_k) > 1.0e-30), sec_k, 1.0)
    return jnp.where(valid, rho0 / jnp.where(valid & (jnp.abs(denom) > 1.0e-30), denom, 1.0), 0.0)


def _densin_jax(t, s, wet, du, dw):
    """Exact upstream ``lsgmod.f90::densin`` (lines 2179-2315)."""
    # Note upstream pressure quirk: z_bar = depth * rhonul / g * 1e-3
    p_u = (du[:-1] * LSG_RHONUL / LSG_G * 1.0e-3)[:, None, None]
    p_w = (dw[:-1] * LSG_RHONUL / LSG_G * 1.0e-3)[:, None, None]
    w_m = wet > 0.5
    rh = rhof1(jnp.where(w_m, t, 0.0), jnp.where(w_m, s, 0.0), p_u) / LSG_RHONUL

    th1 = jnp.where(w_m[:-1], t[:-1], 0.0)
    sh1 = jnp.where(w_m[:-1], s[:-1], 0.0)
    th2 = jnp.where(w_m[1:], t[1:], 0.0)
    sh2 = jnp.where(w_m[1:], s[1:], 0.0)
    rh1 = rhof1(th1, sh1, p_w)
    rh2 = rhof1(th2, sh2, p_w)
    rd_raw = jnp.where(w_m[:-1], (rh2 - rh1) / LSG_RHONUL, 0.0)
    rhdif_top = jnp.where(w_m[:-1], jnp.maximum(rd_raw, 1.0e-30), 0.0)
    rhdif = jnp.concatenate([rhdif_top, jnp.zeros_like(rhdif_top[:1])], axis=0)
    return rh, rhdif


# =============================================================================
# 2. Pure-Python Initialization (inigr, inipar, initop, set_quick, matrix)
# =============================================================================

def _compute_lsg_grid_and_topo_np(
    depth_in: np.ndarray,
    fricin_in: Optional[np.ndarray],
    depp_in: Optional[np.ndarray],
    dt_sec: float,
    ken: int = LSG_KEN,
    naqua: int = 0,
):
    """Exact NumPy port of ``inigr``, ``inipar``, ``initop``, and ``set_quick``."""
    ien, jen = LSG_IEN, LSG_JEN
    pi = 2.0 * math.asin(1.0)
    grad = 5.0
    dphi = (2.0 * pi * LSG_ERDRAD / 360.0) * grad
    dpin = 1.0 / dphi
    pifac = (pi / 360.0) * grad

    j_1b = np.arange(1, jen + 1, dtype=np.float64)
    phi = pifac * (jen / 2.0 - j_1b + 0.5)
    ff = LSG_ERDROT * np.sin(phi)
    dl = dphi * np.cos(phi)
    dli = 1.0 / dl

    du = LSG_DU_22.copy() if ken == 22 else LSG_DU_11.copy()
    ddu = np.empty((ken + 1,), dtype=np.float64)
    ddu[:ken] = du[1:] - du[:-1]
    ddu[ken] = ddu[ken - 1]
    dw = du[:ken] + 0.5 * ddu[:ken]
    ddw = np.empty((ken,), dtype=np.float64)
    ddw[0] = dw[0]
    ddw[1:] = dw[1:] - dw[:-1]

    # Bathymetry depth (jen, ien)
    depth = np.asarray(depth_in, dtype=np.float64).copy()
    depth[:3, :] = 0.0
    depth[jen - 3:, :] = 0.0
    for j in range(jen):
        for i in range(ien):
            if depth[j, i] >= 1.5:
                depth[j, i] = min(max(depth[j, i], dw[1] + 1.5), du[ken] - 1.5)
                for k in range(2, ken):
                    if abs(depth[j, i] - du[k]) <= 1.0:
                        depth[j, i] = du[k] + 1.5
            else:
                depth[j, i] = 0.0

    # Strait friction multiplier fricin (initop:3605-3636)
    if fricin_in is not None:
        fricin = np.asarray(fricin_in, dtype=np.float64).copy()
        if naqua == 0 and ien == 72 and ken == 22:
            fricin[12, 43] = fricin[12, 43] * 3.3
            fricin[11, 42] = fricin[12, 43]
            fricin[13, 43] = fricin[12, 43] / 6.0
            fricin[39, 43] = max(100.0, fricin[39, 43])
            fricin[39, 44] = max(100.0, fricin[39, 44])
            fricin[40, 43:46] = 100.0
            fricin[22:27, 8:11] = 1.0
        fricin = np.maximum(fricin, 1.0)
    else:
        fricin = np.ones((jen, ien), dtype=np.float64)
        if naqua == 0:
            fricin[12, 43] = 30.0
            fricin[39, 44] = 300.0
            fricin[40, 44] = 300.0
            fricin[40, 45] = 300.0
        if ken == 22:
            fricin *= 1.1

    cofric = LSG_FRIH * dpin * dli[:, None] * fricin

    # Scalar bathymetry depp (initop:3640-3695)
    if depp_in is not None:
        depp = np.asarray(depp_in, dtype=np.float64).copy()
        for j in range(2, jen - 2):
            for i in range(ien):
                im1 = (i - 1) % ien
                tmp = max(depth[j, i], depth[j, im1], depth[j - 1, im1], depth[j + 1, i])
                if tmp <= 1.5:
                    depp[j, i] = min(depp[j, i], -10.0)
                else:
                    depp[j, i] = max(dw[1] + 1.5, tmp)
        depp[:2, :] = 0.0
        depp[jen - 2:, :] = 0.0
    else:
        depp = np.zeros((jen, ien), dtype=np.float64)
        for j in range(2, jen - 2):
            for i in range(ien):
                im1 = (i - 1) % ien
                nb = (depth[j, i], depth[j, im1], depth[j - 1, im1], depth[j + 1, i])
                mx = max(nb)
                depp[j, i] = mx if mx > 0.0 else min(nb)
    depp = np.maximum(depp, 0.0)
    depth = np.maximum(depth, 0.0)

    # 3D scalar mask wet and partial-cell thickness ddz (initop:3728-3743)
    wet = np.zeros((ken, jen, ien), dtype=np.float64)
    ddz = np.zeros((ken, jen, ien), dtype=np.float64)
    for k in range(ken):
        m = depp > du[k]
        wet[k, m] = 1.0
        partial_m = m & (depp < du[k + 1])
        full_m = m & (~partial_m)
        if k == 0:
            ddz[k, partial_m] = depp[partial_m]
        else:
            ddz[k, partial_m] = depp[partial_m] - dw[k - 1]
        ddz[k, full_m] = ddw[k]

    # 3D vector mask wetvec, thickness delta, reduced depth hred (initop:3747-3827)
    hred = np.zeros((ken, jen, ien), dtype=np.float64)
    delta = np.zeros((ken, jen, ien), dtype=np.float64)
    wetvec = np.zeros((ken, jen, ien), dtype=np.float64)
    hred[0] = depth
    for k in range(ken):
        if k >= 1:
            mh = depth >= du[k]
            hred[k, mh] = (depth[mh] - dw[k - 1]) * dw[k - 1] / depth[mh]
        m = depth >= du[k]
        partial_m = m & (depth < du[k + 1])
        full_m = m & (~partial_m)
        if k == 0:
            delta[k, partial_m] = depth[partial_m]
        else:
            delta[k, partial_m] = depth[partial_m] - dw[k - 1]
        delta[k, full_m] = ddw[k]
        wetvec[k] = np.where(delta[k] > 0.1, 1.0, 0.0)

    lsmv = np.zeros((jen, ien), dtype=bool)
    lsmv[2:jen - 2, :] = depth[2:jen - 2, :] > 0.0

    # BBL topography ibo & ibbl (initop:3946-4058)
    ibo = np.sum(wet > 0.5, axis=0).astype(np.int32)
    hilf = -depp.copy()
    hilf[:2, :] = 1.0e6
    hilf[jen - 2:, :] = 1.0e6
    hilf[depp <= 25.0] = 1.0e6

    izz = ken
    for iiter in range(1, 501):
        izz = izz - int(round(float(iiter) / 250.0))
        ifehl = 0
        hilf2 = hilf.copy()
        for j in range(2, jen - 2):
            for i in range(ien):
                if hilf[j, i] >= 1.0e5:
                    continue
                il = (i - 1) % ien
                ir = (i + 1) % ien
                nbs = (hilf[j - 1, il], hilf[j - 1, i], hilf[j + 1, i], hilf[j + 1, ir])
                tmp = min(nbs)
                tmm = max(nbs)
                if ibo[j, i] < izz and tmp >= hilf[j, i] - 0.001:
                    ifehl += 1
                    if 0.5 * (hilf[j, i] + tmp) + float(ibo[j, i]) + 110.0 < 0.0:
                        hilf2[j, i] = 0.5 * (hilf[j, i] + tmp) + float(ibo[j, i]) + 100.0
                    if tmm > 0.0 and 0.5 * hilf[j, i] + 120.0 < 0.0:
                        hilf2[j, i] = 0.5 * hilf[j, i] + 120.0
        hilf = hilf2
        if ifehl == 0:
            break

    ibbl = np.zeros((jen, ien), dtype=np.int32)
    half_j = jen // 2  # 38 (0-based j >= 38 is Fortran j > jen/2 SH)
    for j in range(2, jen - 2):
        for i in range(ien):
            if hilf[j, i] >= 1.0e5:
                continue
            il = (i - 1) % ien
            ir = (i + 1) % ien
            hmin = 1500.0
            d_dir = 0
            if j >= half_j:  # SH (Fortran j > jen/2)
                if hilf[j - 1, i] < hmin:
                    d_dir, hmin = 2, hilf[j - 1, i]
                if hilf[j - 1, il] < hmin:
                    d_dir, hmin = 3, hilf[j - 1, il]
                if hilf[j + 1, i] < hmin:
                    d_dir, hmin = 4, hilf[j + 1, i]
                if hilf[j + 1, ir] < hmin:
                    d_dir, hmin = 1, hilf[j + 1, ir]
            else:            # NH (Fortran j <= jen/2)
                if hilf[j + 1, ir] < hmin:
                    d_dir, hmin = 2, hilf[j + 1, ir]
                if hilf[j + 1, i] < hmin:
                    d_dir, hmin = 3, hilf[j + 1, i]
                if hilf[j - 1, il] < hmin:
                    d_dir, hmin = 4, hilf[j - 1, il]
                if hilf[j - 1, i] < hmin:
                    d_dir, hmin = 1, hilf[j - 1, i]
            if hilf[j, i] < hmin:
                d_dir = 5
            ibbl[j, i] = d_dir

    # Tracer diffusivities & vertical QUICK weights (set_quick:8031-8190)
    a_th = 500.0 + 500.0 * np.exp(-du[:ken] / 500.0)
    if ken == 22:
        astar, arange, zstar, lam = 1.44e-4, 0.78e-4, 2800.0, 3.60e-3
    else:
        astar, arange, zstar, lam = 1.80e-4, 1.01e-4, 3000.0, 3.40e-3
    a_tv = astar + arange * np.arctan(lam * (dw - zstar))

    dzt = np.where(wet > 0.5, ddz, ddw[:, None, None])
    quick_z1 = np.zeros((ken, jen, ien), dtype=np.float64)
    quick_z2 = np.zeros((ken, jen, ien), dtype=np.float64)
    curv_zp = np.zeros((3, ken, jen, ien), dtype=np.float64)
    curv_zn = np.zeros((3, ken, jen, ien), dtype=np.float64)
    for k in range(ken):
        kp2 = min(k + 2, ken - 1)
        kp1 = min(k + 1, ken - 1)
        km1 = max(k - 1, 0)
        dk, dkp1, dkp2, dkm1 = dzt[k], dzt[kp1], dzt[kp2], dzt[km1]
        quick_z1[k] = 2.0 * dkp1 / (dkp1 + dk)
        quick_z2[k] = 2.0 * dk / (dkp1 + dk)
        curv_zp[0, k] = 2.0 * dk * dkp1 / ((dkm1 + 2.0 * dk + dkp1) * (dk + dkp1))
        curv_zp[1, k] = -2.0 * dk * dkp1 / ((dk + dkp1) * (dkm1 + dk))
        curv_zp[2, k] = 2.0 * dk * dkp1 / ((dkm1 + 2.0 * dk + dkp1) * (dkm1 + dk))
        curv_zn[0, k] = 2.0 * dk * dkp1 / ((dk + 2.0 * dkp1 + dkp2) * (dkp1 + dkp2))
        curv_zn[1, k] = -2.0 * dk * dkp1 / ((dkp1 + dkp2) * (dk + dkp1))
        curv_zn[2, k] = 2.0 * dk * dkp1 / ((dk + 2.0 * dkp1 + dkp2) * (dk + dkp1))

    return dict(
        du=du, ddu=ddu, dw=dw, ddw=ddw, dl=dl, dli=dli, dphi=dphi, dpin=dpin, ff=ff,
        depth=depth, depp=depp, cofric=cofric, wet=wet, ddz=ddz,
        wetvec=wetvec, delta=delta, hred=hred, lsmv=lsmv, ibo=ibo, ibbl=ibbl,
        a_th=a_th, a_tv=a_tv, quick_z1=quick_z1, quick_z2=quick_z2,
        curv_zp=curv_zp, curv_zn=curv_zn,
    )


def _assemble_barotropic_matrix_np(
    geo: dict,
    rhdif_init: np.ndarray,
    dt: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble exact scaled barotropic matrix ``M = diag(skal) @ A`` (``lsgmod.f90::matrix``)."""
    ien, jen = LSG_IEN, LSG_JEN
    depth = geo["depth"]
    delta = geo["delta"]
    cofric = geo["cofric"]
    lsmv = geo["lsmv"]
    dl = geo["dl"]
    dli = geo["dli"]
    dpin = float(geo["dpin"])
    ff = geo["ff"]
    ken = delta.shape[0]

    # Row-major numbering of wet vector points (j=2..jen-3, i=0..ien-1)
    numx = np.zeros((jen, ien), dtype=np.int32)
    wet_j_list = []
    wet_i_list = []
    cnt = 0
    for j in range(2, jen - 2):
        for i in range(ien):
            if lsmv[j, i]:
                cnt += 1
                numx[j, i] = cnt
                wet_j_list.append(j)
                wet_i_list.append(i)

    n_wet = cnt
    n_tot = 2 * n_wet
    M = np.zeros((n_tot, n_tot), dtype=np.float64)
    skal = np.zeros((n_tot,), dtype=np.float64)

    zdpinsq = dpin * dpin
    gt2 = LSG_G * dt * dt

    # Precompute cumulative bottom-up delta sums: S_k[ll] = sum_{k=ll..ken-1} delta[k]
    # Note: in Fortran do k=2,ken; do ll=2,k: delta(c,k)*delta(nbr,ll)*rhdif(ll-1)
    # = sum_{ll=1..ken-1} (sum_{k=ll..ken-1} delta[k]) * delta_nbr[ll] * rhdif[ll-1]
    cum_delta = np.cumsum(delta[::-1], axis=0)[::-1]  # cum_delta[ll] = sum_{k=ll}^{ken-1} delta[k]

    for m_idx in range(n_wet):
        j = wet_j_list[m_idx]
        i = wet_i_list[m_idx]
        im1 = (i - 1) % ien
        ip1 = (i + 1) % ien
        jm2, jm1, jp1, jp2 = j - 2, j - 1, j + 1, j + 2

        n_nn = numx[jm2, im1]
        n_ne = numx[jm1, i]
        n_ee = numx[j, ip1]
        n_se = numx[jp1, ip1]
        n_ss = numx[jp2, ip1]
        n_sw = numx[jp1, i]
        n_ww = numx[j, im1]
        n_nw = numx[jm1, im1]

        ztm = depth[j, i]
        hm = 1.0 / ztm
        zdlisq = dli[j] * dli[j]

        ghnn = dpin * gt2 * depth[jm2, im1]
        ghne = dpin * gt2 * depth[jm1, i]
        ghse = dpin * gt2 * depth[jp1, ip1]
        ghss = dpin * gt2 * depth[jp2, ip1]
        ghsw = dpin * gt2 * depth[jp1, i]
        ghnw = dpin * gt2 * depth[jm1, im1]

        audtne = 0.5 * dt * (cofric[j, i] + cofric[jm1, i])
        audtse = 0.5 * dt * (cofric[j, i] + cofric[jp1, ip1])
        audtsw = 0.5 * dt * (cofric[j, i] + cofric[jp1, i])
        audtnw = 0.5 * dt * (cofric[j, i] + cofric[jm1, im1])

        r_u = 2 * m_idx
        r_v = 2 * m_idx + 1

        # --- Row r_u (ub) ---
        row = {}
        def add(col, val):
            row[col] = row.get(col, 0.0) + val

        add(r_u, ztm * gt2 * zdlisq * 2.0 + audtnw + audtne + audtsw + audtse)
        add(r_v, -ff[j] * dt)
        if n_ne:
            c = 2 * (n_ne - 1)
            add(c, -audtne)
            add(c + 1, -ghne * zdlisq * dl[jm1])
        if n_se:
            c = 2 * (n_se - 1)
            add(c, -audtse)
            add(c + 1, ghse * zdlisq * dl[jp1])
        if n_sw:
            c = 2 * (n_sw - 1)
            add(c, -audtsw)
            add(c + 1, -ghsw * zdlisq * dl[jp1])
        if n_nw:
            c = 2 * (n_nw - 1)
            add(c, -audtnw)
            add(c + 1, ghnw * zdlisq * dl[jm1])
        if n_ee:
            add(2 * (n_ee - 1), -gt2 * depth[j, ip1] * zdlisq)
        if n_ww:
            add(2 * (n_ww - 1), -gt2 * depth[j, im1] * zdlisq)

        zf_u = LSG_G * hm * (dt * dt) * zdlisq
        w_ll = zf_u * cum_delta[1:, j, i]  # (ken-1,)
        gre = rhdif_init[:-1, j, ip1]
        grw = rhdif_init[:-1, j, i]
        add(r_u, float(np.sum(w_ll * delta[1:, j, i] * (gre + grw))))
        if n_ee:
            add(2 * (n_ee - 1), -float(np.sum(w_ll * delta[1:, j, ip1] * gre)))
        if n_ww:
            add(2 * (n_ww - 1), -float(np.sum(w_ll * delta[1:, j, im1] * grw)))
        if n_ne:
            add(2 * (n_ne - 1) + 1, -float(np.sum(w_ll * dpin * dl[jm1] * delta[1:, jm1, i] * gre)))
        if n_se:
            add(2 * (n_se - 1) + 1, float(np.sum(w_ll * dpin * dl[jp1] * delta[1:, jp1, ip1] * gre)))
        if n_sw:
            add(2 * (n_sw - 1) + 1, -float(np.sum(w_ll * dpin * dl[jp1] * delta[1:, jp1, i] * grw)))
        if n_nw:
            add(2 * (n_nw - 1) + 1, float(np.sum(w_ll * dpin * dl[jm1] * delta[1:, jm1, im1] * grw)))

        s_u = 1.0 / max(abs(v) for v in row.values())
        skal[r_u] = s_u
        for col, val in row.items():
            M[r_u, col] = val * s_u

        # --- Row r_v (vb) ---
        row = {}
        add(r_v, ztm * gt2 * zdpinsq * dl[j] * (dli[jm1] + dli[jp1]) + audtnw + audtne + audtsw + audtse)
        add(r_u, ff[j] * dt)
        if n_ne:
            c = 2 * (n_ne - 1)
            add(c + 1, -audtne)
            add(c, -ghne * dli[jm1])
        if n_se:
            c = 2 * (n_se - 1)
            add(c + 1, -audtse)
            add(c, ghse * dli[jp1])
        if n_sw:
            c = 2 * (n_sw - 1)
            add(c + 1, -audtsw)
            add(c, -ghsw * dli[jp1])
        if n_nw:
            c = 2 * (n_nw - 1)
            add(c + 1, -audtnw)
            add(c, ghnw * dli[jm1])
        if n_nn:
            add(2 * (n_nn - 1) + 1, -ghnn * dpin * dl[jm2] * dli[jm1])
        if n_ss:
            add(2 * (n_ss - 1) + 1, -ghss * dpin * dl[jp2] * dli[jp1])

        zf_v = LSG_G * hm * (dt * dt)
        w_ll_v = zf_v * cum_delta[1:, j, i]
        grn = rhdif_init[:-1, jm1, i]
        grs = rhdif_init[:-1, jp1, ip1]
        add(r_v, float(np.sum(w_ll_v * delta[1:, j, i] * zdpinsq * dl[j] * (dli[jm1] * grn + dli[jp1] * grs))))
        if n_nn:
            add(2 * (n_nn - 1) + 1, -float(np.sum(w_ll_v * delta[1:, jm2, im1] * zdpinsq * dl[jm2] * dli[jm1] * grn)))
        if n_ss:
            add(2 * (n_ss - 1) + 1, -float(np.sum(w_ll_v * delta[1:, jp2, ip1] * zdpinsq * dl[jp2] * dli[jp1] * grs)))
        if n_ne:
            add(2 * (n_ne - 1), -float(np.sum(dpin * dli[jm1] * grn * w_ll_v * delta[1:, jm1, i])))
        if n_sw:
            add(2 * (n_sw - 1), -float(np.sum(dpin * dli[jp1] * grs * w_ll_v * delta[1:, jp1, i])))
        if n_nw:
            add(2 * (n_nw - 1), float(np.sum(dpin * dli[jm1] * grn * w_ll_v * delta[1:, jm1, im1])))
        if n_se:
            add(2 * (n_se - 1), float(np.sum(dpin * dli[jp1] * grs * w_ll_v * delta[1:, jp1, ip1])))

        s_v = 1.0 / max(abs(v) for v in row.values())
        skal[r_v] = s_v
        for col, val in row.items():
            M[r_v, col] = val * s_v

    return M, skal, np.asarray(wet_j_list, dtype=np.int32), np.asarray(wet_i_list, dtype=np.int32)


def init_lsg_ocean(
    depth_in: np.ndarray,
    fricin_in: Optional[np.ndarray],
    depp_in: Optional[np.ndarray],
    t_init: np.ndarray,
    s_init: np.ndarray,
    u_init: np.ndarray,
    v_init: np.ndarray,
    ub_init: np.ndarray,
    vb_init: np.ndarray,
    utotold_init: np.ndarray,
    vtotold_init: np.ndarray,
    wold_init: np.ndarray,
    zeta_init: np.ndarray,
    sice_init: np.ndarray,
    nhor_atm: int,
    dt_sec: float = 10.0 * 86400.0,
    kiterm: int = 8,
    naqua: int = 0,
) -> Tuple[LSGConsts, LSGState]:
    """Initialize LSG 3D ocean constants (including precomputed ``M_inv``) and state."""
    ken = int(t_init.shape[0])
    geo = _compute_lsg_grid_and_topo_np(depth_in, fricin_in, depp_in, dt_sec, ken=ken, naqua=naqua)

    # Initial density stratification rhdif (densin) used once to build barotropic matrix
    _, rhdif_j = _densin_jax(
        jnp.asarray(t_init, dtype=jnp.float64),
        jnp.asarray(s_init, dtype=jnp.float64),
        jnp.asarray(geo["wet"], dtype=jnp.float64),
        jnp.asarray(geo["du"], dtype=jnp.float64),
        jnp.asarray(geo["dw"], dtype=jnp.float64),
    )
    rhdif_init = np.asarray(rhdif_j, dtype=np.float64)

    M_np, skal_np, wet_j, wet_i = _assemble_barotropic_matrix_np(geo, rhdif_init, dt_sec)
    # Invert on active JAX device (V100 ~0.15s; CPU ~2s)
    m_inv = jnp.linalg.inv(jnp.asarray(M_np, dtype=jnp.float64))

    _j = lambda a: jnp.asarray(a, dtype=jnp.float64)
    consts = LSGConsts(
        ien=LSG_IEN, jen=LSG_JEN, ken=ken, kiterm=int(kiterm), naqua=int(naqua),
        dt=_j(dt_sec),
        du=_j(geo["du"]), ddu=_j(geo["ddu"]), dw=_j(geo["dw"]), ddw=_j(geo["ddw"]),
        dl=_j(geo["dl"]), dli=_j(geo["dli"]), dphi=_j(geo["dphi"]), dpin=_j(geo["dpin"]),
        ff=_j(geo["ff"]), depth=_j(geo["depth"]), depp=_j(geo["depp"]), cofric=_j(geo["cofric"]),
        wet=_j(geo["wet"]), ddz=_j(geo["ddz"]), wetvec=_j(geo["wetvec"]),
        delta=_j(geo["delta"]), hred=_j(geo["hred"]),
        lsmv=jnp.asarray(geo["lsmv"], dtype=jnp.bool_),
        ibo=jnp.asarray(geo["ibo"], dtype=jnp.int32),
        ibbl=jnp.asarray(geo["ibbl"], dtype=jnp.int32),
        a_th=_j(geo["a_th"]), a_tv=_j(geo["a_tv"]),
        quick_z1=_j(geo["quick_z1"]), quick_z2=_j(geo["quick_z2"]),
        curv_zp=_j(geo["curv_zp"]), curv_zn=_j(geo["curv_zn"]),
        wet_j=jnp.asarray(wet_j, dtype=jnp.int32),
        wet_i=jnp.asarray(wet_i, dtype=jnp.int32),
        skal=_j(skal_np),
        m_inv=m_inv,
    )
    z_atm = jnp.zeros((nhor_atm,), dtype=jnp.float64)
    state = LSGState(
        nt=jnp.int32(0),
        t=_j(t_init), s=_j(s_init), u=_j(u_init), v=_j(v_init),
        ub=_j(ub_init), vb=_j(vb_init),
        utotold=_j(utotold_init), vtotold=_j(vtotold_init), wold=_j(wold_init),
        zeta=_j(zeta_init), sice=_j(sice_init),
        yfldo=z_atm,
        acc_sst=z_atm, acc_taux=z_atm, acc_tauy=z_atm,
        acc_pme=z_atm, acc_roff=z_atm, acc_ice=z_atm, acc_heat=z_atm,
        acc_n=jnp.int32(0),
    )
    return consts, state


# =============================================================================
# 3. Runtime LSG Ocean Step (mixg, dens, press, uvtrop2, geost2, cont2, adv_quick)
# =============================================================================

def _lsg_mixg(t, s, zeta, sice, tbound, fluwat, c: LSGConsts):
    """Exact upstream ``lsgmod.f90::mixg`` (lines 5592-5773)."""
    jen = c.jen
    act = (c.wet[0] > 0.5) & (jnp.arange(jen)[:, None] >= 2) & (jnp.arange(jen)[:, None] <= jen - 3)
    zdold = c.ddz[0] + zeta - sice
    zeta_new = jnp.where(act, jnp.clip(zeta + c.dt * fluwat, -c.du[0], c.du[0]), zeta)
    zdnew = c.ddz[0] + zeta_new - sice
    zdnew_safe = jnp.where(act & (jnp.abs(zdnew) > 1.0e-30), zdnew, 1.0)

    pos_z = zeta_new >= 0.0
    t0_pos = (zeta_new * t[0] + c.ddz[0] * tbound) / jnp.where(act & pos_z, c.ddz[0] + zeta_new, 1.0)
    ddz1_safe = jnp.where(act & (~pos_z) & (c.ddz[1] > 0.0), c.ddz[1], 1.0)
    t1_neg = ((c.ddz[1] + zeta_new) * t[1] - zeta_new * tbound) / ddz1_safe

    t0_out = jnp.where(act, jnp.where(pos_z, t0_pos, tbound), t[0])
    t1_out = jnp.where(act & (~pos_z), t1_neg, t[1])
    s0_out = jnp.where(act, s[0] * zdold / zdnew_safe, s[0])

    t_out = t.at[0].set(t0_out).at[1].set(t1_out)
    s_out = s.at[0].set(s0_out)
    return t_out, s_out, zeta_new


def _lsg_dens(t, s, zeta, sice, c: LSGConsts):
    """Exact upstream ``lsgmod.f90::dens`` (convective adjustment + pole-to-equator BBL)."""
    ken, jen, ien = c.ken, c.jen, c.ien
    w0 = c.wet[0] > 0.5
    sice_c = jnp.where(w0, jnp.minimum(sice, c.dw[0] - 2.0), sice)
    zeta_c = jnp.where(w0, jnp.maximum(zeta, sice_c - c.dw[0] + 1.0) - sice_c, zeta)

    # 1. Single top-down vertical convective adjustment sweep (k=1..ken-1)
    def _conv_layer(carry, k):
        t_cur, s_cur = carry
        z_bar = c.dw[k - 1] * LSG_RHONUL / LSG_G * 1.0e-3
        wm1 = c.wet[k - 1] > 0.5
        wm2 = c.wet[k] > 0.5
        rh1 = rhof1(jnp.where(wm1, t_cur[k - 1], 0.0), jnp.where(wm1, s_cur[k - 1], 0.0), z_bar)
        rh2 = rhof1(jnp.where(wm2, t_cur[k], 0.0), jnp.where(wm2, s_cur[k], 0.0), z_bar)
        unst = wm2 & (rh2 < rh1)

        tu, tl = t_cur[k - 1], t_cur[k]
        su, sl = s_cur[k - 1], s_cur[k]
        thicku = c.ddz[k - 1] + jnp.where(k == 1, zeta_c, 0.0)
        ddzk = c.ddz[k]
        ddzk_safe = jnp.where(unst & (ddzk > 0.0), ddzk, 1.0)
        thu_safe = jnp.where(unst & (thicku > 0.0), thicku, 1.0)
        gt = ddzk > thicku

        tu_new = jnp.where(gt, tl, tu + (tl - tu) * ddzk / thu_safe)
        su_new = jnp.where(gt, sl, su + (sl - su) * ddzk / thu_safe)
        tl_new = jnp.where(gt, tl + (tu - tl) * thicku / ddzk_safe, tu)
        sl_new = jnp.where(gt, sl + (su - sl) * thicku / ddzk_safe, su)

        t_cur = t_cur.at[k - 1].set(jnp.where(unst, tu_new, tu)).at[k].set(jnp.where(unst, tl_new, tl))
        s_cur = s_cur.at[k - 1].set(jnp.where(unst, su_new, su)).at[k].set(jnp.where(unst, sl_new, sl))
        return (t_cur, s_cur), None

    (t, s), _ = lax.scan(_conv_layer, (t, s), jnp.arange(1, ken, dtype=jnp.int32))

    # 2. BBL downslope convective adjustment (lsgmod.f90:1907-2068)
    j_idx = jnp.arange(jen, dtype=jnp.int32)[:, None]
    i_idx = jnp.arange(ien, dtype=jnp.int32)[None, :]
    ibo_k = jnp.maximum(c.ibo - 1, 0)
    has_bot = (c.ibo > 0) & (j_idx >= 2) & (j_idx <= jen - 3)
    tbott = jnp.where(has_bot, t[ibo_k, j_idx, i_idx], 0.0)
    sbott = jnp.where(has_bot, s[ibo_k, j_idx, i_idx], 0.0)
    rhobo = rhof1(tbott, sbott, 0.0)

    # Identify downslope targets (ii, jj) for each active cell
    il = (i_idx - 1) % ien
    ir = (i_idx + 1) % ien
    jm1 = jnp.maximum(j_idx - 1, 0)
    jp1 = jnp.minimum(j_idx + 1, jen - 1)
    sh = j_idx >= (jen // 2)  # 0-based j >= 38 == Fortran j > jen/2

    # Neighbor coordinates for directions 1, 2, 3, 4 (SH vs NH)
    t_j = jnp.where(
        sh,
        jnp.where((c.ibbl == 1) | (c.ibbl == 4), jp1, jnp.where((c.ibbl == 2) | (c.ibbl == 3), jm1, j_idx)),
        jnp.where((c.ibbl == 1) | (c.ibbl == 4), jm1, jnp.where((c.ibbl == 2) | (c.ibbl == 3), jp1, j_idx)),
    )
    t_i = jnp.where(
        sh,
        jnp.where(c.ibbl == 1, ir, jnp.where(c.ibbl == 3, il, i_idx)),
        jnp.where(c.ibbl == 2, ir, jnp.where(c.ibbl == 4, il, i_idx)),
    )
    valid_bbl = (
        (j_idx >= 2) & (j_idx <= jen - 3)
        & (c.ibo >= 2)
        & (c.ibbl >= 1) & (c.ibbl <= 4)
        & (c.wet[0] > 0.5)
        & (rhobo > rhobo[t_j, t_i])
    )
    zminn = LSG_BBLTHICK * c.dl[jen // 2 - 1]  # Fortran dl(jen/2) -> 0-based jen//2 - 1

    def _bbl_row_pair(carry, jlat):
        t_cur, s_cur = carry
        # Process NH row j = jlat then SH row j = jen - 1 - jlat (in-place over i = 0..ien-1)
        def _do_row(ts_pair, j_row):
            def _do_cell(ts_c, i_col):
                tc, sc = ts_c
                do_it = valid_bbl[j_row, i_col]
                k_src = jnp.maximum(c.ibo[j_row, i_col] - 1, 0)
                jj = t_j[j_row, i_col]
                ii = t_i[j_row, i_col]
                k_dst = jnp.maximum(c.ibo[jj, ii] - 1, 0)

                thicku = c.ddz[k_dst, jj, ii] * c.dl[jj]
                thicku2 = jnp.minimum(zminn, thicku)
                thicku1 = thicku - thicku2
                tun, sun = tc[k_dst, jj, ii], sc[k_dst, jj, ii]

                thicko = c.ddz[k_src, j_row, i_col] * c.dl[j_row]
                thicko2 = jnp.minimum(zminn, thicko)
                thicko1 = thicko - thicko2
                tob, sob = tc[k_src, j_row, i_col], sc[k_src, j_row, i_col]

                gt = thicko2 > thicku2
                tho2_s = jnp.where(do_it & (thicko2 > 0.0), thicko2, 1.0)
                thu2_s = jnp.where(do_it & (thicku2 > 0.0), thicku2, 1.0)
                thu_s = jnp.where(do_it & (thicku > 0.0), thicku, 1.0)
                tho_s = jnp.where(do_it & (thicko > 0.0), thicko, 1.0)

                t_dst_sw = jnp.where(gt, tob, tun + (tob - tun) * thicko2 / thu2_s)
                s_dst_sw = jnp.where(gt, sob, sun + (sob - sun) * thicko2 / thu2_s)
                t_src_sw = jnp.where(gt, tob + (tun - tob) * thicku2 / tho2_s, tun)
                s_src_sw = jnp.where(gt, sob + (sun - sob) * thicku2 / tho2_s, sun)

                t_dst_new = (tun * thicku1 + thicku2 * t_dst_sw) / thu_s
                s_dst_new = (sun * thicku1 + thicku2 * s_dst_sw) / thu_s
                t_src_new = (tob * thicko1 + thicko2 * t_src_sw) / tho_s
                s_src_new = (sob * thicko1 + thicko2 * s_src_sw) / tho_s

                tc = tc.at[k_dst, jj, ii].set(jnp.where(do_it, t_dst_new, tun))
                sc = sc.at[k_dst, jj, ii].set(jnp.where(do_it, s_dst_new, sun))
                tc = tc.at[k_src, j_row, i_col].set(jnp.where(do_it, t_src_new, tob))
                sc = sc.at[k_src, j_row, i_col].set(jnp.where(do_it, s_src_new, sob))
                return (tc, sc), None

            ts_out, _ = lax.scan(_do_cell, ts_pair, jnp.arange(ien, dtype=jnp.int32))
            return ts_out

        ts_mid = _do_row((t_cur, s_cur), jlat)
        ts_fin = _do_row(ts_mid, jen - 1 - jlat)
        return ts_fin, None

    (t, s), _ = lax.scan(_bbl_row_pair, (t, s), jnp.arange(2, jen // 2, dtype=jnp.int32))

    # 3. Recombine zeta+sice and compute updated rh & rhdif (lsgmod.f90:2072-2166)
    zeta_out = jnp.where(w0, zeta_c + sice_c, zeta)
    p_u = (c.du[:-1] * LSG_RHONUL / LSG_G * 1.0e-3)[:, None, None]
    p_w = (c.dw[:-1] * LSG_RHONUL / LSG_G * 1.0e-3)[:, None, None]
    wm = c.wet > 0.5
    rh = rhof1(jnp.where(wm, t, 0.0), jnp.where(wm, s, 0.0), p_u) / LSG_RHONUL
    rh1 = rhof1(jnp.where(wm[:-1], t[:-1], 0.0), jnp.where(wm[:-1], s[:-1], 0.0), p_w)
    rh2 = rhof1(jnp.where(wm[1:], t[1:], 0.0), jnp.where(wm[1:], s[1:], 0.0), p_w)
    rd = jnp.where(wm[:-1], jnp.maximum((rh2 - rh1) / LSG_RHONUL, 1.0e-6), 0.0)
    rhdif = jnp.concatenate([rd, jnp.zeros_like(rd[:1])], axis=0)
    return t, s, zeta_out, sice_c, rh, rhdif


def _lsg_press(rh, c: LSGConsts):
    """Exact upstream ``lsgmod.f90::press`` (lines 6847-6895)."""
    p0 = LSG_G * c.du[0] * rh[0]
    inc = 0.5 * LSG_G * c.ddu[:-2, None, None] * (rh[1:] + rh[:-1])
    return jnp.concatenate([p0[None], p0[None] + jnp.cumsum(inc, axis=0)], axis=0)


def _lsg_cont2(utot, vtot, c: LSGConsts):
    """Exact upstream ``lsgmod.f90::cont2`` (lines 1636-1693)."""
    jen = c.jen
    u_m = jnp.roll(utot, 1, axis=-1)
    d_m = jnp.roll(c.delta, 1, axis=-1)
    # Active interior j = 2..jen-3
    j_sl = slice(2, jen - 2)
    hordiv = (
        u_m[1:, j_sl, :] * d_m[1:, j_sl, :] * c.dphi
        - utot[1:, j_sl, :] * c.delta[1:, j_sl, :] * c.dphi
        + vtot[1:, 3:jen - 1, :] * c.delta[1:, 3:jen - 1, :] * c.dl[None, 3:jen - 1, None]
        - u_m_v(vtot[1:, 1:jen - 3, :]) * u_m_v(c.delta[1:, 1:jen - 3, :]) * c.dl[None, 1:jen - 3, None]
    )
    inc = (hordiv / (c.dl[None, j_sl, None] * c.dphi)) * c.wet[1:, j_sl, :]
    # Bottom-up cumulative sum: w[k-1] = w[k] + inc[k] (0-based inc[k-1])
    w_int_up = jnp.cumsum(inc[::-1], axis=0)[::-1]  # (ken-1, jen-4, ien)
    w = jnp.zeros_like(utot)
    return w.at[:-1, j_sl, :].set(w_int_up)


def u_m_v(x):
    return jnp.roll(x, 1, axis=-1)


def _lsg_uvtrop2(taux, tauy, zeta, p, c: LSGConsts):
    """Exact upstream ``lsgmod.f90::uvtrop2`` via precomputed ``M_inv @ b``."""
    zeta_e = jnp.roll(zeta, -1, axis=-1)
    p_e = jnp.roll(p, -1, axis=-1)
    j_idx, i_idx = c.wet_j, c.wet_i
    ip1_idx = (i_idx + 1) % c.ien

    zdli = c.dli[j_idx]
    dep = c.depth[j_idx, i_idx]
    del_k = c.delta[:, j_idx, i_idx]  # (ken, n_wet)

    zx = (
        taux[j_idx, i_idx]
        + LSG_G * zdli * dep * (zeta[j_idx, i_idx] - zeta_e[j_idx, i_idx])
        - jnp.sum(zdli[None, :] * (p_e[:, j_idx, i_idx] - p[:, j_idx, i_idx]) * del_k, axis=0)
    )
    zy = (
        tauy[j_idx, i_idx]
        + LSG_G * c.dpin * dep * (zeta[j_idx + 1, ip1_idx] - zeta[j_idx - 1, i_idx])
        - jnp.sum(c.dpin * (p[:, j_idx - 1, i_idx] - p[:, j_idx + 1, ip1_idx]) * del_k, axis=0)
    )

    n_wet = j_idx.shape[0]
    b = jnp.empty((2 * n_wet,), dtype=jnp.float64)
    b = b.at[0::2].set(zx / dep * c.skal[0::2] * c.dt)
    b = b.at[1::2].set(zy / dep * c.skal[1::2] * c.dt)

    x = c.m_inv @ b
    ub = jnp.zeros((c.jen, c.ien), dtype=jnp.float64).at[j_idx, i_idx].set(x[0::2])
    vb = jnp.zeros((c.jen, c.ien), dtype=jnp.float64).at[j_idx, i_idx].set(x[1::2])
    return ub, vb


def _geost2_compose(u_modes, v_modes, ub, vb, c: LSGConsts):
    """Exact mode composition (``lsgmod.f90::geost2`` sections 4.1-4.3)."""
    ken = c.ken
    del_m = c.delta > 0.5
    # hoa[k] = sum_{m=0..k-1} delta[m] where delta[k] > 0.5 (for k=1..ken-1)
    # Note Fortran updates hoa(i) += delta(i, k-1) ONLY when delta(i, k) > 0.5
    hoa_inc = jnp.where(del_m[1:], c.delta[:-1], 0.0)
    hoa = jnp.cumsum(hoa_inc, axis=0)  # (ken-1, jen, ien) for k=1..ken-1
    # Guard against 0 division (only used where delta[k] > 0.5)
    hoa_safe = jnp.where(hoa > 0.5, hoa, 1.0)
    rem_h = c.depth[None, :, :] - hoa
    rem_safe = jnp.where(rem_h > 0.5, rem_h, 1.0)

    # Contribution from layers below (kk < k): -u_modes[k] / hoa[k-1]
    u_neg = jnp.where(del_m[1:], u_modes[1:] / hoa_safe, 0.0)
    v_neg = jnp.where(del_m[1:], v_modes[1:] / hoa_safe, 0.0)
    # Contribution from layers above (kk >= k): +u_modes[k] / (depth - hoa[k-1])
    u_pos = jnp.where(del_m[1:], u_modes[1:] / rem_safe, 0.0)
    v_pos = jnp.where(del_m[1:], v_modes[1:] / rem_safe, 0.0)

    # For layer kk (0..ken-1):
    #   below sum = sum_{k=kk+1}^{ken-1} (-u_neg[k-1]) = suffix sum
    #   above sum = sum_{k=1}^{kk} (+u_pos[k-1]) = prefix sum
    z_top = jnp.zeros_like(u_modes[:1])
    u_below = jnp.concatenate([jnp.cumsum(u_neg[::-1], axis=0)[::-1], z_top], axis=0)
    v_below = jnp.concatenate([jnp.cumsum(v_neg[::-1], axis=0)[::-1], z_top], axis=0)
    u_above = jnp.concatenate([z_top, jnp.cumsum(u_pos, axis=0)], axis=0)
    v_above = jnp.concatenate([z_top, jnp.cumsum(v_pos, axis=0)], axis=0)

    utot = jnp.where(del_m, u_above - u_below, 0.0)
    vtot = jnp.where(del_m, v_above - v_below, 0.0)

    # Remove residual depth average and add barotropic (ub, vb)
    tratra = jnp.sum(c.delta, axis=0)
    tr_safe = jnp.where(tratra > 0.5, tratra, 1.0)
    sumu = jnp.where(tratra > 0.5, jnp.sum(utot * c.delta, axis=0) / tr_safe, 0.0)
    sumv = jnp.where(tratra > 0.5, jnp.sum(vtot * c.delta, axis=0) / tr_safe, 0.0)
    utot = jnp.where(del_m, utot - sumu[None] + ub[None], 0.0)
    vtot = jnp.where(del_m, vtot - sumv[None] + vb[None], 0.0)
    return utot, vtot


def _geost2_jacobi(u_modes, v_modes, t1_old, s1_old, p, gew, taux, tauy, c: LSGConsts, mode2_only: bool):
    """8-iteration damped Jacobi solver for baroclinic modes ``k = 1..ken-1``."""
    jen = c.jen
    dti = 1.0 / c.dt
    dlh = c.dl[:, None]
    dlih = c.dli[:, None]
    ffh = c.ff[:, None]
    cofr = c.cofric
    cofr_l = jnp.roll(cofr, 1, axis=-1)
    cofr_r = jnp.roll(cofr, -1, axis=-1)

    j_sl = slice(2, jen - 2)
    # Precompute static friction terms on interior j=2..jen-3
    cf_c = cofr[j_sl]
    cf_n = cofr[1:jen - 3]
    cf_s = cofr[3:jen - 1]
    cf_nw = cofr_l[1:jen - 3]
    cf_se = cofr_r[3:jen - 1]
    f_nw = 0.5 * (cf_c + cf_nw)
    f_n = 0.5 * (cf_c + cf_n)
    f_s = 0.5 * (cf_c + cf_s)
    f_se = 0.5 * (cf_c + cf_se)
    f_diag = 0.5 * (4.0 * cf_c + cf_n + cf_s + cf_nw + cf_se)

    # Slice modes to iterate: k=1 (mode 2) or k=1..ken-1 (all baroclinic modes)
    if mode2_only:
        u_sub = u_modes[1:2]
        v_sub = v_modes[1:2]
        t1_sub = t1_old[1:2]
        s1_sub = s1_old[1:2]
        pd = p[1:2] - p[0:1]
        gew_sub = gew[0:1]
        hr_sub = c.hred[1:2, j_sl, :]
        tko = jnp.ones((1, 1, 1), dtype=jnp.float64)
    else:
        u_sub = u_modes[1:]
        v_sub = v_modes[1:]
        t1_sub = t1_old[1:]
        s1_sub = s1_old[1:]
        pd = p[1:] - p[:-1]
        gew_sub = gew[:-1]
        hr_sub = c.hred[1:, j_sl, :]
        tko = jnp.zeros((c.ken - 1, 1, 1), dtype=jnp.float64).at[0].set(1.0)

    prd = jnp.roll(pd, -1, axis=-1)
    gewr = jnp.roll(gew_sub, -1, axis=-1)
    act = hr_sub > 0.5

    dli_c = dlih[None, j_sl, :]
    dli_n = dlih[None, 1:jen - 3, :]
    dli_s = dlih[None, 3:jen - 1, :]
    dl_c = dlh[None, j_sl, :]
    dl_n = dlh[None, 1:jen - 3, :]
    dl_s = dlh[None, 3:jen - 1, :]
    dl_nn = dlh[None, 0:jen - 4, :]
    dl_ss = dlh[None, 4:jen, :]
    ff_c = ffh[None, j_sl, :]

    a11 = f_diag[None] + c.dt * dli_c * dli_c * hr_sub * (gewr[:, j_sl, :] + gew_sub[:, j_sl, :]) + dti
    a22 = (
        f_diag[None]
        + c.dt * (c.dpin * c.dpin) * dl_c
        * (dli_n * gew_sub[:, 1:jen - 3, :] + dli_s * gewr[:, 3:jen - 1, :]) * hr_sub
        + dti
    )
    det_inv = 1.0 / (a11 * a22 + ff_c * ff_c)

    # Static forcing parts of rex, rey
    rex_static = (
        dli_c * hr_sub * (pd[:, j_sl, :] - prd[:, j_sl, :])
        - tko * taux[None, j_sl, :]
        + dti * t1_sub[:, j_sl, :]
    )
    rey_static = (
        hr_sub * c.dpin * (prd[:, 3:jen - 1, :] - pd[:, 1:jen - 3, :])
        - tko * tauy[None, j_sl, :]
        + dti * s1_sub[:, j_sl, :]
    )

    def _iter_step(_, uv):
        uc, vc = uv
        ul = jnp.roll(uc, 1, axis=-1)
        ur = jnp.roll(uc, -1, axis=-1)
        vl = jnp.roll(vc, 1, axis=-1)
        vr = jnp.roll(vc, -1, axis=-1)

        rex = (
            rex_static
            + c.dt * dli_c * hr_sub * (
                gewr[:, j_sl, :] * dli_c * (ur[:, j_sl, :] + c.dpin * (dl_n * vc[:, 1:jen - 3, :] - dl_s * vr[:, 3:jen - 1, :]))
                + gew_sub[:, j_sl, :] * dli_c * (ul[:, j_sl, :] + c.dpin * (dl_s * vc[:, 3:jen - 1, :] - dl_n * vl[:, 1:jen - 3, :]))
            )
            + f_nw[None] * ul[:, 1:jen - 3, :]
            + f_n[None] * uc[:, 1:jen - 3, :]
            + f_s[None] * uc[:, 3:jen - 1, :]
            + f_se[None] * ur[:, 3:jen - 1, :]
        )
        rey = (
            rey_static
            + c.dt * c.dpin * hr_sub * (
                gew_sub[:, 1:jen - 3, :] * dli_n * (uc[:, 1:jen - 3, :] - ul[:, 1:jen - 3, :] + c.dpin * dl_nn * vl[:, 0:jen - 4, :])
                + gewr[:, 3:jen - 1, :] * dli_s * (uc[:, 3:jen - 1, :] - ur[:, 3:jen - 1, :] + c.dpin * dl_ss * vr[:, 4:jen, :])
            )
            + f_nw[None] * vl[:, 1:jen - 3, :]
            + f_n[None] * vc[:, 1:jen - 3, :]
            + f_s[None] * vc[:, 3:jen - 1, :]
            + f_se[None] * vr[:, 3:jen - 1, :]
        )
        u_new = 0.5 * ((a22 * rex + ff_c * rey) * det_inv + uc[:, j_sl, :])
        v_new = 0.5 * ((a11 * rey - ff_c * rex) * det_inv + vc[:, j_sl, :])
        uc_out = uc.at[:, j_sl, :].set(jnp.where(act, u_new, uc[:, j_sl, :]))
        vc_out = vc.at[:, j_sl, :].set(jnp.where(act, v_new, vc[:, j_sl, :]))
        return uc_out, vc_out

    u_fin, v_fin = lax.fori_loop(0, 8, _iter_step, (u_sub, v_sub))
    if mode2_only:
        return u_modes.at[1:2].set(u_fin), v_modes.at[1:2].set(v_fin)
    return u_modes.at[1:].set(u_fin), v_modes.at[1:].set(v_fin)


def _lsg_geost2(u, v, ub, vb, rh, rhdif, p, taux, tauy, c: LSGConsts):
    """Exact upstream ``lsgmod.f90::geost2`` (lines 2465-3132)."""
    ken, jen = c.ken, c.jen
    rhalt = rh
    t1_old = u
    s1_old = v
    u = u.at[0].set(ub)
    v = v.at[0].set(vb)

    # Stratification weight factors gew[k] for k=0..ken-2 (lsgmod.f90:2606-2626)
    g_rd = LSG_G * rhdif[:-1]  # (ken-1, jen, ien)
    w_kp1 = c.wet[1:] > 0.5
    # Upper sum: sum_{kk<=k} wet[k+1]*g*rhdif[kk]*dw[kk]/dw[k]
    t_up_num = jnp.cumsum(g_rd * c.dw[:-1, None, None], axis=0)
    gew_up = jnp.where(w_kp1, t_up_num / c.dw[:-1, None, None], 0.0)
    # Lower sum: sum_{kk>k, dw[kk]<depp} g*rhdif[kk]*wet[kk+1]*(depp-dw[kk])/(depp-dw[k])
    m_lo = c.dw[:-1, None, None] < c.depp[None, :, :]
    lo_term = jnp.where(m_lo, g_rd * c.wet[1:] * (c.depp[None] - c.dw[:-1, None, None]), 0.0)
    lo_suf = jnp.concatenate([jnp.cumsum(lo_term[1:][::-1], axis=0)[::-1], jnp.zeros_like(lo_term[:1])], axis=0)
    denom_lo = c.depp[None] - c.dw[:-1, None, None]
    gew_lo = jnp.where(m_lo & (jnp.abs(denom_lo) > 1.0e-12), lo_suf / jnp.where(m_lo & (jnp.abs(denom_lo) > 1.0e-12), denom_lo, 1.0), 0.0)
    gew_top = jnp.maximum(gew_up + gew_lo, 0.05)
    gew = jnp.concatenate([gew_top, jnp.zeros_like(gew_top[:1])], axis=0)

    # Pass 1: mode k=2 only (0-based k=1)
    u, v = _geost2_jacobi(u, v, t1_old, s1_old, p, gew, taux, tauy, c, mode2_only=True)
    utot, vtot = _geost2_compose(u, v, ub, vb, c)

    # 1-step vertical density advection predictor-corrector (lsgmod.f90:2852-2910)
    w_pre = _lsg_cont2(utot, vtot, c)
    rh_adv = rhalt
    rhdif_c = jnp.where(
        jnp.concatenate([c.wet[1:] < 0.5, jnp.ones_like(c.wet[:1], dtype=jnp.bool_)], axis=0),
        0.0,
        rhdif,
    )
    j_sl = slice(2, jen - 2)
    eps = 1.0e-20
    # k=0 (surface)
    drh_0 = 0.5 / (c.ddz[0, j_sl] + eps) * rhdif_c[0, j_sl] * jnp.minimum(
        c.ddz[0, j_sl], c.dt * (w_pre[0, j_sl] + jnp.abs(w_pre[0, j_sl]))
    )
    # k=1..ken-2 (interior)
    drh_mid = jnp.where(
        c.wet[1:-1, j_sl] >= 0.5,
        0.5 / (c.ddz[1:-1, j_sl] + eps) * (
            rhdif_c[1:-1, j_sl] * jnp.minimum(c.ddz[1:-1, j_sl], c.dt * (w_pre[1:-1, j_sl] + jnp.abs(w_pre[1:-1, j_sl])))
            + rhdif_c[:-2, j_sl] * jnp.maximum(-c.ddz[1:-1, j_sl], c.dt * (w_pre[:-2, j_sl] - jnp.abs(w_pre[:-2, j_sl])))
        ),
        0.0,
    )
    # k=ken-1 (bottom)
    drh_bot = jnp.where(
        c.wet[ken - 1, j_sl] >= 0.5,
        0.5 / (c.ddz[ken - 1, j_sl] + eps) * rhdif_c[ken - 2, j_sl] * jnp.maximum(
            -c.ddz[ken - 1, j_sl], c.dt * (w_pre[ken - 2, j_sl] - jnp.abs(w_pre[ken - 2, j_sl]))
        ),
        0.0,
    )
    drh = jnp.concatenate([drh_0[None], drh_mid, drh_bot[None]], axis=0)
    rh_adv = rh_adv.at[:, j_sl, :].add(drh)
    p_new = _lsg_press(rh_adv, c)

    # Pass 2: all baroclinic modes k=1..ken-1
    u, v = _geost2_jacobi(u, v, t1_old, s1_old, p_new, gew, taux, tauy, c, mode2_only=False)
    utot, vtot = _geost2_compose(u, v, ub, vb, c)
    return u, v, utot, vtot, rh_adv, p_new


def _lsg_mkdzeta(pu, pv, pw, pzeta, pdt, c: LSGConsts):
    """Exact upstream ``lsgmod.f90::mkdzeta`` (kswitch=1, lines 9258-9294)."""
    jen = c.jen
    j_sl = slice(2, jen - 2)
    pu_l = jnp.roll(pu[0, j_sl, :], 1, axis=-1)
    dl_l = jnp.roll(c.delta[0, j_sl, :], 1, axis=-1)
    pv_n = jnp.roll(pv[0, 1:jen - 3, :], 1, axis=-1)
    dn_l = jnp.roll(c.delta[0, 1:jen - 3, :], 1, axis=-1)

    div_top = (
        pw[0, j_sl, :]
        + c.dli[j_sl, None] * (
            pu_l * dl_l - pu[0, j_sl, :] * c.delta[0, j_sl, :]
            + c.dpin * (
                pv[0, 3:jen - 1, :] * c.delta[0, 3:jen - 1, :] * c.dl[3:jen - 1, None]
                - pv_n * dn_l * c.dl[1:jen - 3, None]
            )
        )
    )
    zzeta = jnp.zeros_like(pzeta).at[j_sl, :].set(pzeta[j_sl, :] + pdt * div_top)

    # Separate odd/even row mean damping (/120) suppresses E-grid checkerboard
    wetdlh = c.wet[0] * c.dl[:, None]
    areo = jnp.sum(wetdlh[2:jen - 3:2, :])
    aree = jnp.sum(wetdlh[3:jen - 2:2, :])
    zetamo = jnp.sum(wetdlh[2:jen - 3:2, :] * zzeta[2:jen - 3:2, :]) / areo / 120.0
    zetame = jnp.sum(wetdlh[3:jen - 2:2, :] * zzeta[3:jen - 2:2, :]) / aree / 120.0
    zzeta = zzeta.at[2:jen - 3:2, :].set(c.wet[0, 2:jen - 3:2, :] * (zzeta[2:jen - 3:2, :] - zetamo))
    zzeta = zzeta.at[3:jen - 2:2, :].set(c.wet[0, 3:jen - 2:2, :] * (zzeta[3:jen - 2:2, :] - zetame))

    dwe = c.dw[0] / 4.0
    return jnp.clip((zzeta - pzeta) / pdt, -dwe, dwe)


def _lsg_adv_quick(t, s, zeta, sice, utot, vtot, w, utotold, vtotold, wold, c: LSGConsts):
    """Exact upstream ``lsgmod.f90::adv_quick`` (lines 614-1634)."""
    ken, jen, ien = c.ken, c.jen, c.ien
    w0 = c.wet[0] > 0.5
    sice_c = jnp.where(w0, jnp.minimum(sice, c.dw[0] - 2.0), sice)
    zeta_c = jnp.where(w0, jnp.maximum(zeta, sice_c - c.dw[0] + 1.0) - sice_c, zeta)

    eps = 1.0e-20
    dts = c.dt / float(c.kiterm)
    dth = 0.5 * dts
    dlh = c.dl[:, None]
    j_sl = slice(2, jen - 2)

    dus = (utot - utotold) / float(c.kiterm)
    dvs = (vtot - vtotold) / float(c.kiterm)
    dws = (w - wold) / float(c.kiterm)

    # Precompute clamped j-indices for meridional stencils
    j_arr = jnp.arange(jen, dtype=jnp.int32)
    jm1_c = jnp.maximum(j_arr - 1, 0)
    jm2_c = jnp.maximum(j_arr - 2, 0)
    jm4_c = jnp.maximum(j_arr - 4, 0)
    jp2_c = jnp.minimum(j_arr + 2, jen - 1)

    weto = jnp.concatenate([jnp.zeros_like(c.wet[:1]), c.wet[:-1]], axis=0)
    wetu = jnp.concatenate([c.wet[1:], jnp.zeros_like(c.wet[:1])], axis=0)
    ko_idx = jnp.maximum(jnp.arange(ken) - 1, 0)
    ku_idx = jnp.minimum(jnp.arange(ken) + 1, ken - 1)
    atv_up_fac = (2.0 * c.a_tv[ko_idx] * dts * 2.0 / (c.ddu[ko_idx] + c.ddu[:ken]))[:, None, None]
    atv_dn_fac = (2.0 * c.a_tv * dts * 2.0 / (c.ddu[:ken] + c.ddu[ku_idx]))[:, None, None]

    def _subcycle(carry, kiter_0b):
        t_cur, s_cur, z_cur = carry
        kf = (kiter_0b + 1).astype(jnp.float64)
        f1 = (2.0 * kf - 1.0) * 0.5
        utot1 = utotold + f1 * dus
        vtot1 = vtotold + f1 * dvs
        w1 = wold + f1 * dws
        utot2 = utotold + kf * dus
        vtot2 = vtotold + kf * dvs
        w2 = wold + kf * dws

        # --- PREDICTOR (dth, 2nd-order centered, advection only) ---
        tK = t_cur + LSG_TKELVIN
        tK_e = jnp.roll(tK, -1, axis=-1)
        s_e = jnp.roll(s_cur, -1, axis=-1)
        w_e = jnp.roll(c.wet, -1, axis=-1)
        tot_e = dth * utot1 * c.dphi * c.delta
        adv_te_t = tot_e * (tK + tK_e)
        adv_te_s = tot_e * (s_cur + s_e) * c.wet * w_e

        # North face: v(im1, jm1), T(im1, jm2)
        v1_nw = jnp.roll(vtot1[:, jm1_c, :], 1, axis=-1)
        dl_n = c.dl[jm1_c][None, :, None]
        del_nw = jnp.roll(c.delta[:, jm1_c, :], 1, axis=-1)
        tot_n = dth * v1_nw * dl_n * del_nw
        tK_n = jnp.roll(tK[:, jm2_c, :], 1, axis=-1)
        s_n = jnp.roll(s_cur[:, jm2_c, :], 1, axis=-1)
        w_n = jnp.roll(c.wet[:, jm2_c, :], 1, axis=-1)
        adv_tn_t = tot_n * (tK + tK_n)
        adv_tn_s = tot_n * (s_cur + s_n) * c.wet * w_n

        # Bottom face (k=0..ken-2); verbatim upstream line 922-923 formula
        tot_b = w1[:-1] * c.dphi * dlh[None, :, :] * dth
        adv_tb_t_in = tot_b * (c.quick_z1[:-1] * tK[:-1] + c.quick_z2[:-1] * t_cur[1:] + LSG_TKELVIN)
        adv_tb_s_in = tot_b * (c.quick_z1[:-1] * s_cur[:-1] + c.quick_z2[:-1] * s_cur[1:])
        z_bot = jnp.zeros_like(adv_tb_t_in[:1])
        adv_tb_t = jnp.concatenate([adv_tb_t_in, z_bot], axis=0)
        adv_tb_s = jnp.concatenate([adv_tb_s_in, z_bot], axis=0)
        adv_tb_t_up = jnp.concatenate([z_bot, adv_tb_t_in], axis=0)
        adv_tb_s_up = jnp.concatenate([z_bot, adv_tb_s_in], axis=0)

        dzdt1 = _lsg_mkdzeta(utot1, vtot1, w1, z_cur, dth, c)
        zeta1 = z_cur + dth * dzdt1

        vol1 = c.ddz.at[0].add(zeta1) * dlh[None, :, :] * c.dphi
        vol1_s = jnp.maximum(vol1, eps)
        div_t1 = (
            (adv_te_t - jnp.roll(adv_te_t, 1, axis=-1))
            + (adv_tn_t - jnp.roll(adv_tn_t[:, jp2_c, :], -1, axis=-1))
            + (weto * adv_tb_t_up - wetu * adv_tb_t)
        )
        div_s1 = (
            (adv_te_s - jnp.roll(adv_te_s, 1, axis=-1))
            + (adv_tn_s - jnp.roll(adv_tn_s[:, jp2_c, :], -1, axis=-1))
            + (weto * adv_tb_s_up - wetu * adv_tb_s)
        )
        volt2 = 2.0 * tK * vol1 - div_t1
        volt2 = volt2.at[0].add(-2.0 * dth * tK[0] * dzdt1 * dlh * c.dphi)
        # Note upstream line 1009 typo modifies volt2 instead of vols2 (so vols2 has no dzdt1 term)
        vols2 = 2.0 * s_cur * vol1 - div_s1

        act3 = (c.wet >= 0.5) & (j_arr[None, :, None] >= 2) & (j_arr[None, :, None] <= jen - 3)
        t1 = jnp.where(act3, 0.5 * volt2 * c.wet / vol1_s, 0.0)
        s1 = jnp.where(act3, 0.5 * vols2 * c.wet / vol1_s, 0.0)

        # --- CORRECTOR (dts, 3rd-order QUICK on t1/s1 + diffusion on t_cur/s_cur) ---
        # East face
        tot_e2 = dts * utot2 * c.dphi * c.delta * c.wet * w_e
        w_w = jnp.roll(c.wet, 1, axis=-1)
        w_ee = jnp.roll(c.wet, -2, axis=-1)
        upos = 0.5 * (tot_e2 + jnp.abs(tot_e2)) * w_w * c.wet * w_e
        uneg = 0.5 * (tot_e2 - jnp.abs(tot_e2)) * w_ee * w_e * c.wet

        t1_e = jnp.roll(t1, -1, axis=-1)
        t1_w = jnp.roll(t1, 1, axis=-1)
        t1_ee = jnp.roll(t1, -2, axis=-1)
        s1_e = jnp.roll(s1, -1, axis=-1)
        s1_w = jnp.roll(s1, 1, axis=-1)
        s1_ee = jnp.roll(s1, -2, axis=-1)

        adv_te_t2 = (
            tot_e2 * (t1 + t1_e)
            - upos * (0.25 * t1_e - 0.5 * t1 + 0.25 * t1_w)
            - uneg * (0.25 * t1_ee - 0.5 * t1_e + 0.25 * t1)
        )
        adv_te_s2 = (
            tot_e2 * (s1 + s1_e)
            - upos * (0.25 * s1_e - 0.5 * s1 + 0.25 * s1_w)
            - uneg * (0.25 * s1_ee - 0.5 * s1_e + 0.25 * s1)
        )

        # North face
        v2_nw = jnp.roll(vtot2[:, jm1_c, :], 1, axis=-1)
        tot_n2 = dts * v2_nw * dl_n * del_nw * c.wet * w_n
        w_s = jnp.roll(c.wet[:, jp2_c, :], -1, axis=-1)
        w_nn = jnp.roll(c.wet[:, jm4_c, :], 2, axis=-1)
        vpos = 0.5 * (tot_n2 + jnp.abs(tot_n2)) * w_s * c.wet * w_n
        vneg = 0.5 * (tot_n2 - jnp.abs(tot_n2)) * w_nn * w_n * c.wet

        t1_n = jnp.roll(t1[:, jm2_c, :], 1, axis=-1)
        t1_s = jnp.roll(t1[:, jp2_c, :], -1, axis=-1)
        t1_nn = jnp.roll(t1[:, jm4_c, :], 2, axis=-1)
        s1_n = jnp.roll(s1[:, jm2_c, :], 1, axis=-1)
        s1_s = jnp.roll(s1[:, jp2_c, :], -1, axis=-1)
        s1_nn = jnp.roll(s1[:, jm4_c, :], 2, axis=-1)

        adv_tn_t2 = (
            tot_n2 * (t1 + t1_n)
            - vpos * (0.25 * t1_n - 0.5 * t1 + 0.25 * t1_s)
            - vneg * (0.25 * t1_nn - 0.5 * t1_n + 0.25 * t1)
        )
        adv_tn_s2 = (
            tot_n2 * (s1 + s1_n)
            - vpos * (0.25 * s1_n - 0.5 * s1 + 0.25 * s1_s)
            - vneg * (0.25 * s1_nn - 0.5 * s1_n + 0.25 * s1)
        )

        # Bottom face (k=0..ken-2)
        tot_b2 = w2[:-1] * c.dphi * dlh[None, :, :] * dts
        # wpos uses k+2 (valid for k=0..ken-3, 0 at k=ken-2)
        w_kp2 = jnp.concatenate([c.wet[2:], jnp.zeros_like(c.wet[:1])], axis=0)
        t1_kp2 = jnp.concatenate([t1[2:], jnp.zeros_like(t1[:1])], axis=0)
        s1_kp2 = jnp.concatenate([s1[2:], jnp.zeros_like(s1[:1])], axis=0)
        # wneg uses k-1 (valid for k=1..ken-2, 0 at k=0)
        w_km1 = jnp.concatenate([jnp.zeros_like(c.wet[:1]), c.wet[:-2]], axis=0)
        t1_km1 = jnp.concatenate([jnp.zeros_like(t1[:1]), t1[:-2]], axis=0)
        s1_km1 = jnp.concatenate([jnp.zeros_like(s1[:1]), s1[:-2]], axis=0)

        wpos = 0.5 * (tot_b2 + jnp.abs(tot_b2)) * w_kp2 * c.wet[1:] * c.wet[:-1]
        wneg = 0.5 * (tot_b2 - jnp.abs(tot_b2)) * w_km1 * c.wet[:-1] * c.wet[1:]
        adv_tb_t2_in = (
            tot_b2 * (c.quick_z1[:-1] * t1[:-1] + c.quick_z2[:-1] * t1[1:])
            - wneg * (c.curv_zp[0, :-1] * t1[1:] + c.curv_zp[1, :-1] * t1[:-1] + c.curv_zp[2, :-1] * t1_km1)
            - wpos * (c.curv_zn[0, :-1] * t1_kp2 + c.curv_zn[1, :-1] * t1[1:] + c.curv_zn[2, :-1] * t1[:-1])
        )
        adv_tb_s2_in = (
            tot_b2 * (c.quick_z1[:-1] * s1[:-1] + c.quick_z2[:-1] * s1[1:])
            - wneg * (c.curv_zp[0, :-1] * s1[1:] + c.curv_zp[1, :-1] * s1[:-1] + c.curv_zp[2, :-1] * s1_km1)
            - wpos * (c.curv_zn[0, :-1] * s1_kp2 + c.curv_zn[1, :-1] * s1[1:] + c.curv_zn[2, :-1] * s1[:-1])
        )
        adv_tb_t2 = jnp.concatenate([adv_tb_t2_in, z_bot], axis=0)
        adv_tb_s2 = jnp.concatenate([adv_tb_s2_in, z_bot], axis=0)
        adv_tb_t2_up = jnp.concatenate([z_bot, adv_tb_t2_in], axis=0)
        adv_tb_s2_up = jnp.concatenate([z_bot, adv_tb_s2_in], axis=0)

        # Update zeta using utot1, vtot1, w1 (verbatim lsgmod.f90:1246-1247!)
        dzdt2 = _lsg_mkdzeta(utot1, vtot1, w1, z_cur, dts, c)
        z_new = z_cur + dts * dzdt2 * c.wet[0]

        # Diffusion on start-of-subcycle t_cur, s_cur (lsgmod.f90:1237-1410)
        vol2 = c.ddz.at[0].add(z_new) * dlh[None, :, :] * c.dphi
        vol2_s = jnp.maximum(vol2, eps)
        difh = (c.a_th * dts)[:, None, None]

        # 4 diagonal neighbors on interior j=2..jen-3: nw=(im1,j-1), ne=(i,j-1), se=(ip1,j+1), sw=(i,j+1)
        def _hdiff_terms(field):
            f_c = field[:, j_sl, :]
            f_nw = jnp.roll(field[:, 1:jen - 3, :], 1, axis=-1)
            f_ne = field[:, 1:jen - 3, :]
            f_se = jnp.roll(field[:, 3:jen - 1, :], -1, axis=-1)
            f_sw = field[:, 3:jen - 1, :]

            w_nw = jnp.roll(c.wet[:, 1:jen - 3, :], 1, axis=-1)
            w_ne = c.wet[:, 1:jen - 3, :]
            w_se = jnp.roll(c.wet[:, 3:jen - 1, :], -1, axis=-1)
            w_sw = c.wet[:, 3:jen - 1, :]

            d_nw = jnp.roll(c.delta[:, 1:jen - 3, :], 1, axis=-1)
            d_w = jnp.roll(c.delta[:, j_sl, :], 1, axis=-1)
            d_c = c.delta[:, j_sl, :]
            d_s = c.delta[:, 3:jen - 1, :]

            # Add zeta on top layer k=0 only
            z_add_nw = (jnp.roll(z_new[1:jen - 3, :], 1, axis=-1) + z_new[j_sl, :])[None]
            z_add_ne = (z_new[1:jen - 3, :] + z_new[j_sl, :])[None]
            z_add_se = (jnp.roll(z_new[3:jen - 1, :], -1, axis=-1) + z_new[j_sl, :])[None]
            z_add_sw = (z_new[3:jen - 1, :] + z_new[j_sl, :])[None]

            h_nw = (d_nw + d_w).at[:1].add(z_add_nw) * 0.5
            h_ne = (d_nw + d_c).at[:1].add(z_add_ne) * 0.5
            h_se = (d_s + d_c).at[:1].add(z_add_se) * 0.5
            h_sw = (d_s + d_w).at[:1].add(z_add_sw) * 0.5

            hd = (
                4.0 * difh * w_nw * (f_nw - f_c) * h_nw
                + 4.0 * difh * w_ne * (f_ne - f_c) * h_ne
                + 4.0 * difh * w_se * (f_se - f_c) * h_se
                + 4.0 * difh * w_sw * (f_sw - f_c) * h_sw
            )
            vd = (
                atv_up_fac * weto[:, j_sl, :] * c.dphi * dlh[None, j_sl, :] * (field[ko_idx][:, j_sl, :] - f_c)
                + atv_dn_fac * wetu[:, j_sl, :] * c.dphi * dlh[None, j_sl, :] * (field[ku_idx][:, j_sl, :] - f_c)
            )
            return hd + vd

        div_t2 = (
            (adv_te_t2[:, j_sl, :] - jnp.roll(adv_te_t2[:, j_sl, :], 1, axis=-1))
            + (adv_tn_t2[:, j_sl, :] - jnp.roll(adv_tn_t2[:, 4:jen, :], -1, axis=-1))
            + (weto[:, j_sl, :] * adv_tb_t2_up[:, j_sl, :] - wetu[:, j_sl, :] * adv_tb_t2[:, j_sl, :])
        )
        div_s2 = (
            (adv_te_s2[:, j_sl, :] - jnp.roll(adv_te_s2[:, j_sl, :], 1, axis=-1))
            + (adv_tn_s2[:, j_sl, :] - jnp.roll(adv_tn_s2[:, 4:jen, :], -1, axis=-1))
            + (weto[:, j_sl, :] * adv_tb_s2_up[:, j_sl, :] - wetu[:, j_sl, :] * adv_tb_s2[:, j_sl, :])
        )

        volt_c = 2.0 * (t_cur[:, j_sl, :] + LSG_TKELVIN) * vol2[:, j_sl, :] - div_t2 + _hdiff_terms(t_cur)
        volt_c = volt_c.at[0].add(-2.0 * dts * (t_cur[0, j_sl, :] + LSG_TKELVIN) * dzdt2[j_sl, :] * dlh[j_sl, :] * c.dphi)
        vols_c = 2.0 * s_cur[:, j_sl, :] * vol2[:, j_sl, :] - div_s2 + _hdiff_terms(s_cur)
        vols_c = vols_c.at[0].add(-2.0 * dts * s_cur[0, j_sl, :] * dzdt2[j_sl, :] * dlh[j_sl, :] * c.dphi)

        wm_int = c.wet[:, j_sl, :] >= 0.5
        t_next_k = t_cur.at[:, j_sl, :].set(
            jnp.where(wm_int, 0.5 * volt_c * c.wet[:, j_sl, :] / vol2_s[:, j_sl, :], t_cur[:, j_sl, :])
        )
        t_next = (t_next_k - LSG_TKELVIN) * c.wet
        s_next = s_cur.at[:, j_sl, :].set(
            jnp.where(wm_int, 0.5 * vols_c * c.wet[:, j_sl, :] / vol2_s[:, j_sl, :], s_cur[:, j_sl, :])
        )
        return (t_next, s_next, z_new), None

    (t, s, zeta_c), _ = lax.scan(_subcycle, (t, s, zeta_c), jnp.arange(c.kiterm, dtype=jnp.int32))

    # Recombine sea ice and water (lsgmod.f90:1426)
    zeta_out = zeta_c + sice_c

    # 4.1 Gravity-wave SSH diffusion + donor-cell surface T/S exchange (lsgmod.f90:1446-1517)
    difh_z = 1000.0 * c.dt
    ze2 = zeta_out
    z_c = ze2[j_sl, :]
    z_nw = jnp.roll(ze2[1:jen - 3, :], 1, axis=-1)
    z_ne = ze2[1:jen - 3, :]
    z_sw = ze2[3:jen - 1, :]
    z_se = jnp.roll(ze2[3:jen - 1, :], -1, axis=-1)

    w_nw = jnp.roll(c.wet[0, 1:jen - 3, :], 1, axis=-1)
    w_ne = c.wet[0, 1:jen - 3, :]
    w_sw = c.wet[0, 3:jen - 1, :]
    w_se = jnp.roll(c.wet[0, 3:jen - 1, :], -1, axis=-1)

    d_nw, d_ne, d_sw, d_se = z_nw - z_c, z_ne - z_c, z_sw - z_c, z_se - z_c
    area_int = dlh[j_sl, :] * c.dphi
    volz2 = 2.0 * z_c * area_int + 2.0 * difh_z * (w_nw * d_nw + w_ne * d_ne + w_se * d_se + w_sw * d_sw)
    w0_int = c.wet[0, j_sl, :] >= 0.5
    zeta_diff = zeta_out.at[j_sl, :].set(jnp.where(w0_int, 0.5 * volz2 / area_int, z_c))

    volum = area_int * (c.ddz[0, j_sl, :] + zeta_diff[j_sl, :])
    volol = area_int * (c.ddz[0, j_sl, :] + z_c)
    volum_s = jnp.where(w0_int & (jnp.abs(volum) > 1.0e-30), volum, 1.0)
    gewnw = 0.5 * (jnp.abs(d_nw) + d_nw) * w_nw * difh_z
    gewne = 0.5 * (jnp.abs(d_ne) + d_ne) * w_ne * difh_z
    gewsw = 0.5 * (jnp.abs(d_sw) + d_sw) * w_sw * difh_z
    gewse = 0.5 * (jnp.abs(d_se) + d_se) * w_se * difh_z
    gewmm = (
        0.5 * (jnp.abs(d_nw) - d_nw) * w_nw
        + 0.5 * (jnp.abs(d_ne) - d_ne) * w_ne
        + 0.5 * (jnp.abs(d_sw) - d_sw) * w_sw
        + 0.5 * (jnp.abs(d_se) - d_se) * w_se
    ) * difh_z

    def _donor_exchange(f2d):
        fc = f2d[j_sl, :]
        fnw = jnp.roll(f2d[1:jen - 3, :], 1, axis=-1)
        fne = f2d[1:jen - 3, :]
        fsw = f2d[3:jen - 1, :]
        fse = jnp.roll(f2d[3:jen - 1, :], -1, axis=-1)
        fnew = (volol * fc + gewse * fse + gewnw * fnw + gewne * fne + gewsw * fsw - gewmm * fc) / volum_s
        return f2d.at[j_sl, :].set(jnp.where(w0_int, fnew, fc))

    t = t.at[0].set(_donor_exchange(t[0]))
    s = s.at[0].set(_donor_exchange(s[0]))
    zeta_out = zeta_diff

    # 4.2 Isolated strait smoother (naqua == 0, 5 hardcoded points, lsgmod.f90:1527-1611)
    if c.naqua == 0:
        difh_k = (2000.0 * c.dt / c.ddw) * c.dw  # (ken,)
        for jj, ii in _ISO_POINTS_0B:
            il = (ii - 1) % ien
            ir = (ii + 1) % ien
            w_c = c.wet[:, jj, ii] >= 0.5
            w_nw_k = c.wet[:, jj - 1, il]
            w_ne_k = c.wet[:, jj - 1, ii]
            w_sw_k = c.wet[:, jj + 1, ii]
            w_se_k = c.wet[:, jj + 1, ir]

            ttranw = jnp.where(w_c, difh_k * w_nw_k * (t[:, jj - 1, il] - t[:, jj, ii]), 0.0)
            ttrane = jnp.where(w_c, difh_k * w_ne_k * (t[:, jj - 1, ii] - t[:, jj, ii]), 0.0)
            ttrasw = jnp.where(w_c, difh_k * w_sw_k * (t[:, jj + 1, ii] - t[:, jj, ii]), 0.0)
            ttrase = jnp.where(w_c, difh_k * w_se_k * (t[:, jj + 1, ir] - t[:, jj, ii]), 0.0)

            stranw = jnp.where(w_c, difh_k * w_nw_k * (s[:, jj - 1, il] - s[:, jj, ii]), 0.0)
            strane = jnp.where(w_c, difh_k * w_ne_k * (s[:, jj - 1, ii] - s[:, jj, ii]), 0.0)
            strasw = jnp.where(w_c, difh_k * w_sw_k * (s[:, jj + 1, ii] - s[:, jj, ii]), 0.0)
            strase = jnp.where(w_c, difh_k * w_se_k * (s[:, jj + 1, ir] - s[:, jj, ii]), 0.0)

            def _col_vol(jy, ix):
                v = c.ddz[:, jy, ix].at[0].add(zeta_out[jy, ix]) * c.dl[jy] * c.dphi
                return jnp.where(jnp.abs(v) > 1.0e-30, v, 1.0)

            vc = _col_vol(jj, ii)
            t = t.at[:, jj, ii].set(jnp.where(w_c, (vc * t[:, jj, ii] + ttranw + ttrane + ttrasw + ttrase) / vc, t[:, jj, ii]))
            s = s.at[:, jj, ii].set(jnp.where(w_c, (vc * s[:, jj, ii] + stranw + strane + strasw + strase) / vc, s[:, jj, ii]))

            for (ny, nx, tr_t, tr_s, wn) in (
                (jj - 1, il, ttranw, stranw, w_nw_k > 0.5),
                (jj - 1, ii, ttrane, strane, w_ne_k > 0.5),
                (jj + 1, ii, ttrasw, strasw, w_sw_k > 0.5),
                (jj + 1, ir, ttrase, strase, w_se_k > 0.5),
            ):
                vn = _col_vol(ny, nx)
                m_upd = w_c & wn
                t = t.at[:, ny, nx].set(jnp.where(m_upd, (t[:, ny, nx] * vn - tr_t) / vn, t[:, ny, nx]))
                s = s.at[:, ny, nx].set(jnp.where(m_upd, (s[:, ny, nx] * vn - tr_s) / vn, s[:, ny, nx]))

    return t, s, zeta_out, sice_c


@partial(jax.jit, static_argnames=("ncoupling",))
def lsg_ocean_step_core(
    state: LSGState,
    consts: LSGConsts,
    tbound_c,
    taux_pa,
    tauy_pa,
    fluwat,
    sice_in,
    hfl_in,
    ncoupling: int = 1,
):
    """Execute one LSG 3D ocean timestep (``lsgmod.f90::lsgstep`` + ``step``).

    Args:
      tbound_c: ``(76, 72)`` surface temperature forcing [deg C] (used when ``ncoupling < 2``).
      taux_pa, tauy_pa: ``(76, 72)`` wind stress [Pa] on LSG vector grid.
      fluwat: ``(76, 72)`` freshwater flux (P-E + runoff) [m/s] on LSG scalar grid.
      sice_in: ``(76, 72)`` sea-ice liquid water equivalent depth [m] on LSG scalar grid.
      hfl_in: ``(76, 72)`` surface heat flux [W/m^2] (used when ``ncoupling >= 2``).
      ncoupling: ``1`` (flux-coupled ML) or ``2`` (direct heat-flux / SST mode).

    Returns:
      ``(new_lsg_state, fluhea_or_sst_c)`` where the second output is ``fluhea`` [W/m^2]
      when ``ncoupling < 2`` or top-layer ``t[0]`` [deg C] when ``ncoupling >= 2``.
    """
    c = consts
    w0 = c.wet[0]
    if ncoupling >= 2:
        tbound = state.t[0] + w0 * hfl_in * c.dt / (c.dw[0] * LSG_RHONUL * LSG_CP)
    else:
        tbound = tbound_c

    taux = taux_pa / LSG_RHONUL
    tauy = tauy_pa / LSG_RHONUL

    # Sea-ice salt conservation (readbou:7224-7229)
    sice_new = w0 * sice_in
    den_ice = c.dw[0] + state.zeta - sice_new
    den_ice_s = jnp.where((w0 > 0.5) & (jnp.abs(den_ice) > 1.0e-30), den_ice, 1.0)
    s0_ice = w0 * (
        state.s[0] * (c.dw[0] + state.zeta - state.sice)
        - LSG_SALICC * (sice_new - state.sice)
    ) / den_ice_s
    s = state.s.at[0].set(s0_ice)

    # 1. Upper-layer boundary forcing & freshwater dilution (mixg)
    t, s, zeta = _lsg_mixg(state.t, s, state.zeta, sice_new, tbound, fluwat, c)

    # 2. Convective adjustment + BBL + EOS density (dens)
    t, s, zeta, sice_c, rh, rhdif = _lsg_dens(t, s, zeta, sice_new, c)

    # 3. Dynamics (diva2: press -> uvtrop2 -> geost2 -> uvtrop2 -> projection -> cont2)
    p = _lsg_press(rh, c)
    ub, vb = _lsg_uvtrop2(taux, tauy, zeta, p, c)
    u, v, utot, vtot, rh, p = _lsg_geost2(state.u, state.v, ub, vb, rh, rhdif, p, taux, tauy, c)
    ub, vb = _lsg_uvtrop2(taux, tauy, zeta, p, c)

    # Project baroclinic+barotropic velocity to match 2nd (ub, vb) (diva2:2399-2408)
    dep_s = jnp.where(c.lsmv, c.depth, 1.0)
    zu = jnp.where(c.lsmv, ub - jnp.sum(utot * c.delta, axis=0) / dep_s, 0.0)
    zv = jnp.where(c.lsmv, vb - jnp.sum(vtot * c.delta, axis=0) / dep_s, 0.0)
    utot = jnp.where(c.lsmv[None], (utot + zu[None]) * c.wetvec, utot)
    vtot = jnp.where(c.lsmv[None], (vtot + zv[None]) * c.wetvec, vtot)
    w = _lsg_cont2(utot, vtot, c)

    # 4. Tracer advection-diffusion (adv_quick)
    t, s, zeta, sice_c = _lsg_adv_quick(
        t, s, zeta, sice_c, utot, vtot, w,
        state.utotold, state.vtotold, state.wold, c,
    )

    # 5. Deep-ocean heat flux to PlaSim ML (lsgstep:4798-4830)
    cc = (LSG_RHONUL * LSG_CP) / c.dt
    e_pos = (t[0] + LSG_TKELVIN) * (c.ddz[0] - sice_c)
    e_neg = (t[0] + LSG_TKELVIN) * (c.ddz[0] + zeta - sice_c) - (t[1] + LSG_TKELVIN) * zeta * c.wet[1]
    e_col = jnp.where(zeta >= 0.0, e_pos, e_neg)
    fluhea = cc * (e_col - (tbound + LSG_TKELVIN) * (c.ddz[0] - sice_c) * w0)
    j_arr = jnp.arange(c.jen)[:, None]
    fluhea = jnp.where((j_arr >= 2) & (j_arr <= c.jen - 3), fluhea, 0.0)

    new_state = state._replace(
        nt=state.nt + jnp.int32(1),
        t=t, s=s, u=u, v=v, ub=ub, vb=vb,
        utotold=utot, vtotold=vtot, wold=w,
        zeta=zeta, sice=sice_c,
    )
    out_field = fluhea if ncoupling < 2 else t[0]
    return new_state, out_field
