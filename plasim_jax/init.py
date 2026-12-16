"""Standalone pure-Python PlaSim initialization (prolog + cold-start nkits warmup).

Computes all static arrays (Gauss-Legendre grid, Legendre polynomials, vertical
sigma levels, semi-implicit solver matrices, hyperdiffusion operators, spectral
orography, river routing velocities) and cold-start prognostic fields directly
from PlaSim's standard ``.sra`` surface boundary files — with ZERO Fortran
runtime dependency, for any horizontal truncation (T21, T31, T42, ...) and
vertical level count (L5, L10, L20, ...).
"""
import math
from dataclasses import replace
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import jax
import jax.numpy as jnp

from .config import (
    PlasimConfig,
    PLASIM_PI,
    PLASIM_TWOPI,
    PLASIM_EZ,
    PLASIM_RV,
    PLASIM_ACPV,
)
from .data_io import resolve_data_dir, read_surface_field
from .orbit import orb_params
from .state import (
    OceanFullConsts,
    PlasimConsts,
    PlasimScalars,
    PlasimState,
    TracerState,
    VegConsts,
    VegState,
    build_legendre_pack,
    make_scalars,
)

jax.config.update("jax_enable_x64", True)


# =============================================================================
# 1. Gauss-Legendre latitudes & weights (gaussmod.f90::inigau)
# =============================================================================

def _ql(k: int, p: float) -> float:
    z0 = math.acos(p)
    z1 = 1.0
    z2 = 0.0
    z3 = 0.0
    for j in range(k, -1, -2):
        z3 = z1 * math.cos(z0 * j)
        z2 = z2 + z3
        z4 = (k - j + 1) * (k + j) * 0.5
        z1 = z1 * z4 / (z4 + (j - 1)) if (z4 + (j - 1)) != 0.0 else z1
    if k % 2 == 0:
        z2 = z2 - 0.5 * z3
    z0_n = math.sqrt(2.0)
    for j in range(1, k + 1):
        z0_n = z0_n * math.sqrt(1.0 - 0.25 / (j * j))
    return z0_n * z2


def _qld(k: int, p: float) -> float:
    z = p * _ql(k, p) - math.sqrt((2.0 * k + 1.0) / (2.0 * k - 1.0)) * _ql(k - 1, p)
    return (p * p - 1.0) / (k * z)


def inigau(klat: int) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Gaussian abscissas ``sid = sin(lat)`` and weights ``gwd``."""
    pi_gau = 3.14159265358979
    zeps = 1.0e-16
    pz0 = np.zeros(klat, dtype=np.float64)
    pzw = np.zeros(klat, dtype=np.float64)
    z0 = pi_gau / (2 * klat + 1)
    z1 = 1.0 / (klat * klat * 8)
    z4 = 2.0 / (klat * klat)

    for jlat in range(1, klat // 2 + 1):
        z2 = z0 * (2 * jlat - 0.5)
        z2 = math.cos(z2 + z1 / math.tan(z2))
        for _ in range(50):
            z3 = _ql(klat, z2) * _qld(klat, z2)
            z2 = z2 - z3
            if abs(z3) < zeps:
                break
        z5 = _ql(klat - 1, z2) / math.sqrt(klat - 0.5)
        pz0[jlat - 1] = z2
        pzw[jlat - 1] = z4 * (1.0 - z2 * z2) / (z5 * z5)
        pz0[klat - jlat] = -z2
        pzw[klat - jlat] = pzw[jlat - 1]
    return pz0, pzw


# =============================================================================
# 2. Associated Legendre polynomials (legmod.f90::legini)
# =============================================================================

def legini(
    nlat: int, ntru: int, sid: np.ndarray, gwd: np.ndarray
) -> Tuple[np.ndarray, ...]:
    """Compute all 8 PlaSim Legendre transform matrices in JAX layout ``(nlat, ncsp)``."""
    ncsp = (ntru + 1) * (ntru + 2) // 2
    qi = np.zeros((nlat, ncsp), dtype=np.float64)
    qj = np.zeros((nlat, ncsp), dtype=np.float64)
    qc = np.zeros((nlat, ncsp), dtype=np.float64)
    qe = np.zeros((nlat, ncsp), dtype=np.float64)
    qm = np.zeros((nlat, ncsp), dtype=np.float64)
    qq = np.zeros((nlat, ncsp), dtype=np.float64)
    qu = np.zeros((nlat, ncsp), dtype=np.float64)
    qv = np.zeros((nlat, ncsp), dtype=np.float64)

    for jlat in range(nlat):
        zgwd = float(gwd[jlat])
        zsin = float(sid[jlat])
        zcsq = 1.0 - zsin * zsin
        zgwdcsq = zgwd / zcsq

        zpli = np.zeros(ncsp, dtype=np.float64)
        zpld = np.zeros(ncsp, dtype=np.float64)

        f1m = math.sqrt(1.5)
        zpli[0] = math.sqrt(0.5)
        zpli[1] = f1m * zsin
        zpld[0] = 0.0
        lm = 1  # 0-based index of last written entry (Fortran lm=2 -> idx 1)

        for m in range(0, ntru + 1):
            if m > 0:
                lm += 1
                f2m = -f1m * math.sqrt(zcsq / (m + m))
                f1m = f2m * math.sqrt(m + m + 3.0)
                zpli[lm] = f2m
                if lm < ncsp - 1:
                    lm += 1
                    zpli[lm] = f1m * zsin
                    zpld[lm - 1] = -m * f2m * zsin

            amsq = float(m * m)
            for n in range(m + 2, ntru + 1):
                lm += 1
                nm1 = float(n - 1)
                z1 = math.sqrt((nm1 * nm1 - amsq) / (4.0 * nm1 * nm1 - 1.0))
                z2 = zsin * zpli[lm - 1] - z1 * zpli[lm - 2]
                zpli[lm] = z2 * math.sqrt((4.0 * n * n - 1.0) / (n * n - amsq))
                zpld[lm - 1] = (1 - n) * z2 + n * z1 * zpli[lm - 2]

            if lm < ncsp - 1:
                z3 = math.sqrt((ntru * ntru - amsq) / (4.0 * ntru * ntru - 1.0))
                zpld[lm] = -ntru * zsin * zpli[lm] + (2 * ntru + 1) * zpli[lm - 1] * z3
            else:
                zpld[lm] = -ntru * zsin * zpli[lm]

        idx = 0
        for m in range(0, ntru + 1):
            for n in range(m, ntru + 1):
                znn1 = (1.0 / (n * (n + 1))) if n > 0 else 0.0
                p = zpli[idx]
                q = zpld[idx]
                qi[jlat, idx] = p
                qj[jlat, idx] = q
                qc[jlat, idx] = p * zgwd
                qu[jlat, idx] = p * znn1 * m
                qv[jlat, idx] = q * znn1
                qe[jlat, idx] = q * zgwdcsq
                qq[jlat, idx] = p * zgwdcsq * n * (n + 1) * 0.5
                qm[jlat, idx] = p * zgwdcsq * m
                idx += 1

    return qi, qj, qc, qe, qm, qq, qu, qv


# =============================================================================
# 3. Vertical levels, hyperdiffusion & semi-implicit matrices
# =============================================================================

def initpm(cfg: PlasimConfig):
    """Vertical sigma grid, hyperdiffusion operators & wavenumber index (plasim.f90::initpm)."""
    nlev, ntru, nesp = cfg.nlev, cfg.ntru, cfg.nesp
    ww = PLASIM_TWOPI / cfg.sidereal_day
    cv = cfg.plarad * ww
    ct = cv * cv / cfg.gascon

    jlevs = np.arange(1, nlev + 1, dtype=np.float64)
    zsk = jlevs / float(nlev)
    if cfg.neqsig == -1 and cfg.sigh is not None:
        sigmah = np.asarray(cfg.sigh, dtype=np.float64)
    elif cfg.neqsig == 1:
        sigmah = zsk.copy()
    else:
        sigmah = 0.75 * zsk + 1.75 * (zsk ** 3) - 1.5 * (zsk ** 4)

    dsigma = np.empty(nlev, dtype=np.float64)
    dsigma[0] = sigmah[0]
    dsigma[1:] = sigmah[1:] - sigmah[:-1]
    rdsig = 0.5 / dsigma

    sigma = np.empty(nlev, dtype=np.float64)
    sigma[0] = 0.5 * sigmah[0]
    sigma[1:] = 0.5 * (sigmah[:-1] + sigmah[1:])

    damp = np.zeros(nlev, dtype=np.float64)
    tfrc = np.zeros(nlev, dtype=np.float64)
    if cfg.nhordif != 0 and nlev == 10:
        tfrc[0] = cfg.solar_day / (PLASIM_TWOPI * (20.0 * cfg.solar_day))
        tfrc[1] = cfg.solar_day / (PLASIM_TWOPI * (100.0 * cfg.solar_day))

    def _diss(days: float) -> np.ndarray:
        if cfg.nhordif != 0 and days > 0.0:
            val = cfg.solar_day / (PLASIM_TWOPI * (days * cfg.solar_day))
        else:
            val = 0.0
        return np.full(nlev, val, dtype=np.float64)

    tdissd = _diss(cfg.tdissd_days)
    tdissz = _diss(cfg.tdissz_days)
    tdisst = _diss(cfg.tdisst_days)
    tdissq = _diss(cfg.tdissq_days)

    jdel = int(cfg.ndel)
    nhdiff = int(cfg.nhdiff)
    zakk = 1.0 / (float(ntru - nhdiff) ** jdel)
    sak_row = np.zeros(nesp, dtype=np.float64)
    rnindex = np.zeros(nesp, dtype=np.float64)
    jr = 0
    for jm in range(0, ntru + 1):
        for jn in range(jm, ntru + 1):
            rnindex[jr] = float(jn)
            rnindex[jr + 1] = float(jn)
            if jn >= nhdiff:
                val = zakk * (float(jn - nhdiff) ** jdel)
                sak_row[jr] = val
                sak_row[jr + 1] = val
            jr += 2
    sakpp = np.tile(sak_row[None, :], (nlev, 1))
    t0 = np.full(nlev, cfg.t0_ref / ct, dtype=np.float64)

    return (
        sigma, sigmah, dsigma, rdsig,
        damp, tfrc, tdissd, tdissz, tdisst, tdissq,
        sakpp, rnindex, t0,
    )


def initsi(
    cfg: PlasimConfig,
    sigmah: np.ndarray,
    dsigma: np.ndarray,
    rdsig: np.ndarray,
    t0: np.ndarray,
):
    """Semi-implicit vertical coupling matrices ``c_mat, g_mat, tau_mat`` (plasim.f90::initsi)."""
    nlev = cfg.nlev
    tkp = cfg.akap * t0
    t01s2 = np.zeros(nlev, dtype=np.float64)
    t01s2[:-1] = t0[1:] - t0[:-1]

    zalp = np.zeros(nlev, dtype=np.float64)
    zalp[1:] = np.log(sigmah[1:]) - np.log(sigmah[:-1])

    # Build in Fortran indexing (row, col), then transpose to JAX-native layout
    g_f = np.zeros((nlev, nlev), dtype=np.float64)
    g_f[0, 0] = 1.0
    for jlev in range(1, nlev):
        g_f[jlev, jlev] = 1.0 - zalp[jlev] * sigmah[jlev - 1] / dsigma[jlev]
        g_f[jlev, :jlev] = zalp[jlev]

    c_f = np.zeros((nlev, nlev), dtype=np.float64)
    for jlev in range(nlev):
        c_f[jlev, :] = g_f[:, jlev] * (dsigma[jlev] / dsigma[:])

    tau_f = np.zeros((nlev, nlev), dtype=np.float64)
    zt01s2 = t01s2[0]
    zsig = sigmah[0]
    tau_f[0, 0] = 0.5 * zt01s2 * (zsig - 1.0) + tkp[0]
    tau_f[1:, 0] = 0.5 * zt01s2 * dsigma[1:]

    for jlev in range(1, nlev):
        zttm = zt01s2
        zsigm = zsig
        zt01s2 = t01s2[jlev]
        zsig = sigmah[jlev]
        for jlev2 in range(nlev):
            ztm = 1.0 if jlev2 <= jlev else 0.0
            ztmm = 1.0 if jlev2 < jlev else 0.0
            ztau = zttm * (zsigm - ztmm)
            if jlev < nlev - 1:
                ztau = ztau + zt01s2 * (zsig - ztm)
            ztau = ztau * rdsig[jlev] * dsigma[jlev2]
            if jlev2 <= jlev:
                ztau = ztau + tkp[jlev] * c_f[jlev2, jlev]
            tau_f[jlev2, jlev] = ztau

    # JAX layout is transposed from Fortran
    return tkp, t01s2, np.ascontiguousarray(c_f.T), np.ascontiguousarray(g_f.T), np.ascontiguousarray(tau_f.T)


def makebm(
    nlev: int,
    ntru: int,
    delt: float,
    t0: np.ndarray,
    dsigma: np.ndarray,
    g_mat: np.ndarray,
    tau_mat: np.ndarray,
) -> np.ndarray:
    """Compute semi-implicit Helmholtz inverse ``bm1`` in JAX layout ``(ntru, nlev, nlev)``."""
    # Convert JAX-layout g_mat/tau_mat back to Fortran orientation for verbatim formula
    g_f = np.asarray(g_mat, dtype=np.float64).T
    tau_f = np.asarray(tau_mat, dtype=np.float64).T
    t0_np = np.asarray(t0, dtype=np.float64)
    ds_np = np.asarray(dsigma, dtype=np.float64)

    zdeltsq = float(delt) * float(delt)
    # base_f[jlev2, jlev1] = zdeltsq * (t0[jlev1] * dsigma[jlev2] + dot(g_f[:, jlev1], tau_f[jlev2, :]))
    base_f = zdeltsq * (ds_np[:, None] * t0_np[None, :] + tau_f @ g_f)

    bm1_jax = np.empty((ntru, nlev, nlev), dtype=np.float64)
    eye = np.eye(nlev, dtype=np.float64)
    for jn in range(1, ntru + 1):
        mat_f = base_f + (1.0 / (jn * (jn + 1))) * eye
        inv_f = np.linalg.inv(mat_f)
        # Fortran bm1(nlev, nlev, ntru) -> JAX transpose(2, 1, 0) => bm1_jax[jn-1] = inv_f.T
        bm1_jax[jn - 1] = inv_f.T
    return bm1_jax


# =============================================================================
# 4. Initial restoration profile, river routing, sea-ice & calendar helpers
# =============================================================================

def setzt(cfg: PlasimConfig, sigma: np.ndarray, t0: np.ndarray) -> np.ndarray:
    """Compute restoration temperature spectral array ``srp`` ``(nlev, nesp)`` (plasim.f90::setzt)."""
    nlev, nesp = cfg.nlev, cfg.nesp
    ww = PLASIM_TWOPI / cfg.sidereal_day
    cv = cfg.plarad * ww
    ct = cv * cv / cfg.gascon

    srp = np.zeros((nlev, nesp), dtype=np.float64)
    zdttrp = cfg.dttrp  # Note: in Fortran dttrp was divided by ct in initpm, then *ct here -> original dttrp
    zsigprev = 1.0
    ztprev = cfg.tgr
    zzprev = 0.0
    ztrs = np.zeros(nlev, dtype=np.float64)

    for jlev in range(nlev - 1, -1, -1):
        dlog = math.log(zsigprev / float(sigma[jlev]))
        zzp = zzprev + (cfg.gascon * ztprev / cfg.ga) * dlog
        ztp = cfg.tgr - cfg.dtrop * cfg.alr
        ztp = ztp + math.sqrt((0.5 * cfg.alr * (zzp - cfg.dtrop)) ** 2 + zdttrp ** 2)
        ztp = ztp - 0.5 * cfg.alr * (zzp - cfg.dtrop)
        ztpm = 0.5 * (ztprev + ztp)
        zzpp = zzprev + (cfg.gascon * ztpm / cfg.ga) * dlog
        ztpp = cfg.tgr - cfg.dtrop * cfg.alr
        ztpp = ztpp + math.sqrt((0.5 * cfg.alr * (zzpp - cfg.dtrop)) ** 2 + zdttrp ** 2)
        ztpp = ztpp - 0.5 * cfg.alr * (zzpp - cfg.dtrop)
        ztrs[jlev] = ztpp
        zzprev = zzprev + (0.5 * (ztpp + ztprev) * cfg.gascon / cfg.ga) * dlog
        ztprev = ztpp
        zsigprev = float(sigma[jlev])

    ztrs = ztrs / ct
    zttrop = cfg.tgr - cfg.dtrop * cfg.alr
    ztps = (zttrop / cfg.tgr) ** (cfg.ga / (cfg.alr * cfg.gascon))

    dtns_nd = cfg.dtns / ct
    dtep_nd = cfg.dtep / ct
    zsqrt2 = math.sqrt(2.0)
    zsqrt04 = math.sqrt(0.4)
    zsqrt6 = math.sqrt(6.0)

    for jlev in range(nlev):
        zfac = math.sin(0.5 * PLASIM_PI * (float(sigma[jlev]) - ztps) / (1.0 - ztps))
        if zfac < 0.0:
            zfac = 0.0
        srp[jlev, 0] = zsqrt2 * (ztrs[jlev] - t0[jlev])
        if nesp > 2:
            srp[jlev, 2] = (1.0 / zsqrt6) * dtns_nd * zfac
        if nesp > 4:
            srp[jlev, 4] = (-2.0 / 3.0) * zsqrt04 * dtep_nd * zfac
    return srp


def _cal2step_360(cfg: PlasimConfig) -> int:
    return cfg.ntspd * (
        cfg.n_start_year * cfg.n_days_per_year
        + (cfg.n_start_month - 1) * cfg.n_days_per_month
    )


def _momint_np(kstep: int, cfg: PlasimConfig, *, use_perpetual: bool = True) -> Tuple[int, int, float]:
    """Exact ``calmod::momint`` for simplified calendar (0-based indices into 14-month array)."""
    if use_perpetual and cfg.nperpetual > 0:
        doy_0 = (cfg.nperpetual - 1) % cfg.n_days_per_year
        imon = doy_0 // cfg.n_days_per_month + 1
        iday = doy_0 % cfg.n_days_per_month + 1
        zday = float(iday)
    else:
        idall = kstep // cfg.ntspd
        doy_0 = idall % cfg.n_days_per_year
        imon = doy_0 // cfg.n_days_per_month + 1   # 1..12
        iday = doy_0 % cfg.n_days_per_month + 1    # 1..dpm
        istp = kstep % cfg.ntspd
        imin_tot = int((istp * cfg.solar_day) / (cfg.ntspd * 60.0))
        ihou = imin_tot // 60
        imin = imin_tot % 60
        zday = float(iday) + ((ihou * 60.0 + imin) * 60.0) / cfg.solar_day
    zmeda = 0.5 * (cfg.n_days_per_month + 1.0)
    kmonb = (imon + 1) if (zday > zmeda) else (imon - 1)
    pweight = abs(zday - zmeda) / (2.0 * zmeda - 1.0)
    return imon, kmonb, pweight


def _gp2sp_np(gp: np.ndarray, qc: np.ndarray, nlat: int, nlon: int, nesp: int) -> np.ndarray:
    """Forward FFT + Legendre projection (matching ``gp2fc`` + ``fc2sp``) for a 1D ``(nhor,)`` field."""
    g2 = gp.reshape((nlat, nlon))
    c = np.fft.rfft(g2, axis=-1)[:, : nlon // 2] / float(nlon)  # (nlat, nlon//2)
    ntp1 = int(round((-1 + math.sqrt(1 + 4 * nesp)) / 2))
    # Wait: ncsp = nesp//2 = ntp1*(ntp1+1)//2
    ncsp = nesp // 2
    ntp1 = int(round((-1.0 + math.sqrt(1.0 + 8.0 * ncsp)) / 2.0))
    sp = np.zeros(nesp, dtype=np.float64)
    w = 0
    for m in range(ntp1):
        cm_r = c[:, m].real
        cm_i = c[:, m].imag
        for _n in range(m, ntp1):
            sp[2 * w] = float(np.dot(qc[:, w], cm_r))
            sp[2 * w + 1] = float(np.dot(qc[:, w], cm_i))
            w += 1
    return sp


def _roffini_np(
    doro: np.ndarray, dls: np.ndarray, sid: np.ndarray, gwd: np.ndarray, cfg: PlasimConfig
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact river-routing initialization ``landmod::roffini`` (depression filling + flow velocities)."""
    nlat, nlon = cfg.nlat, cfg.nlon
    zcvel = 4.2
    zcexp = 0.18

    darea = np.repeat(gwd, nlon)
    zoro = np.maximum(doro.reshape((nlat, nlon)).copy(), 0.0)
    zlsm = dls.reshape((nlat, nlon))
    zoro = np.where(zlsm < 1.0, zlsm - 1.0, zoro)

    # Iterative depression filling (landmod.f90:1070-1172)
    while True:
        east = np.roll(zoro, -1, axis=1)
        west = np.roll(zoro, 1, axis=1)
        # Interior latitudes 1..nlat-2 have north & south neighbors; poles have 3 neighbors
        north = np.empty_like(zoro)
        south = np.empty_like(zoro)
        north[1:, :] = zoro[:-1, :]
        north[0, :] = np.inf
        south[:-1, :] = zoro[1:, :]
        south[-1, :] = np.inf

        min_nb = np.minimum(np.minimum(east, west), np.minimum(north, south))
        is_sink = (zlsm > 0.0) & (zoro <= east) & (zoro <= west) & (zoro <= north) & (zoro <= south)
        if not np.any(is_sink):
            break
        zoro = np.where(is_sink, 1.0 + min_nb, zoro)

    # Zonal & meridional river velocities (landmod.f90:1174-1198)
    zuroff = np.zeros((nlat, nlon), dtype=np.float64)
    zvroff = np.zeros((nlat, nlon), dtype=np.float64)
    lat_rad = np.arcsin(sid)

    for jlat in range(nlat):
        zdx = PLASIM_TWOPI * math.cos(float(lat_rad[jlat])) * cfg.plarad / float(nlon)
        dh = (np.roll(zoro[jlat], -1) - zoro[jlat]) / zdx
        zfac = np.where(dh > 0.0, -1.0, 1.0)
        zuroff[jlat, :] = zfac * (zcvel / zdx) * (np.abs(dh) ** zcexp)

    for jlat in range(nlat - 1):
        zdy = (float(lat_rad[jlat + 1]) - float(lat_rad[jlat])) * cfg.plarad
        dh = (zoro[jlat + 1, :] - zoro[jlat, :]) / zdy
        zfac = np.where(dh < 0.0, -1.0, 1.0)
        zvroff[jlat, :] = zfac * (zcvel / zdy) * (np.abs(dh) ** zcexp)

    return darea, zuroff.reshape(-1), zvroff.reshape(-1)


def _make_ice_thickness(xclicec: np.ndarray, nlat: int, nlon: int) -> np.ndarray:
    """Exact ``icemod::make_ice_thickness`` (shape ``(14, nhor)``)."""
    cminn, cmins = 0.1, 0.25
    cmaxn, cmaxs = 0.9, 1.0
    hminn, hmins = 0.25, 0.25
    hmaxn, hmaxs = 3.0, 0.50
    zhfac = np.array(
        [0.912, 0.942, 1.0, 1.058, 1.124, 1.161, 1.175, 1.058, 0.931, 0.883, 0.88, 0.876, 0.912, 0.942],
        dtype=np.float64,
    )
    zc = xclicec.reshape((14, nlat, nlon))
    zd = np.zeros_like(zc)
    nh = nlat // 2

    for jm in range(14):
        c_n = zc[jm, :nh, :]
        zd[jm, :nh, :] = np.where(
            c_n >= cmaxn,
            hmaxn * zhfac[jm],
            np.where(
                c_n >= cminn,
                (hminn + (hmaxn - hminn) * (c_n - cminn) / (cmaxn - cminn)) * zhfac[jm],
                np.where(c_n > 0.0, hminn * zhfac[jm], 0.0),
            ),
        )
        c_s = zc[jm, nh:, :]
        zd[jm, nh:, :] = np.where(
            c_s >= cmins,
            hmaxs,
            np.where(c_s > 0.0, hmins + c_s, 0.0),
        )
    return zd.reshape((14, nlat * nlon))


def build_scalars_from_config(cfg: PlasimConfig, psurf: float) -> PlasimScalars:
    """Build GPU-resident ``PlasimScalars`` from a resolved ``PlasimConfig`` and mean ``psurf``."""
    ww = PLASIM_TWOPI / cfg.sidereal_day
    acpd = cfg.gascon / cfg.akap
    adv = PLASIM_ACPV / acpd - 1.0
    cv = cfg.plarad * ww
    ct = cv * cv / cfg.gascon
    pnu21 = 1.0 - 2.0 * cfg.pnu
    rdbrv = cfg.gascon / PLASIM_RV

    deltsec = cfg.solar_day / float(cfg.ntspd)
    deltsec2 = deltsec + deltsec
    delt = PLASIM_TWOPI / float(cfg.ntspd)
    delt2 = delt + delt

    iyrad = None if cfg.nfixorb == 1 else (1950 - int(cfg.iyrbp))
    eccen, _obliq, _mvelp, obliqr, lambm0, mvelpp = orb_params(
        iyear_ad=iyrad, eccen=cfg.eccen, obliq=cfg.obliq, mvelp=cfg.mvelp
    )

    if cfg.clwcrit1 > cfg.clwcrit2:
        clwfac = 1.0 / (cfg.clwcrit1 - cfg.clwcrit2)
    elif cfg.clwcrit1 < cfg.clwcrit2:
        clwfac = -1.0
    else:
        clwfac = 1.0

    return make_scalars(
        akap=cfg.akap, ga=cfg.ga, gascon=cfg.gascon, acpd=acpd, adv=adv,
        rdbrv=rdbrv, psurf=psurf, ww=ww, cv=cv, ct=ct, plavor=PLASIM_EZ,
        delt=delt, delt2=delt2, deltsec=deltsec, deltsec2=deltsec2,
        solar_day=cfg.solar_day, pnu=cfg.pnu, pnu21=pnu21, dampsp=cfg.dampsp,
        twopi=PLASIM_TWOPI, alv=cfg.alv, als=cfg.als, tmelt=cfg.tmelt,
        ra1=cfg.ra1, ra2=cfg.ra2, ra4=cfg.ra4,
        zumin=cfg.zumin, vdiff_lamm=cfg.vdiff_lamm, vdiff_b=cfg.vdiff_b,
        vdiff_c=cfg.vdiff_c, vdiff_d=cfg.vdiff_d,
        gsol0=cfg.gsol0, dawn=cfg.dawn, solclat=cfg.solclat, solcdec=cfg.solcdec,
        clgray=cfg.clgray, th2oc=cfg.th2oc, tswr1=cfg.tswr1, tswr2=cfg.tswr2,
        tswr3=cfg.tswr3, tpofmt=cfg.tpofmt, acllwr=cfg.acllwr,
        a0o3=cfg.a0o3, a1o3=cfg.a1o3, aco3=cfg.aco3, bo3=cfg.bo3, co3=cfg.co3,
        toffo3=cfg.toffo3, o3scale=cfg.o3scale,
        eccen=eccen, obliqr=obliqr, lambm0=lambm0, mvelpp=mvelpp,
        rhbeta=cfg.rhbeta, rbeta=cfg.rbeta, clwcrit1=cfg.clwcrit1,
        clwcrit2=cfg.clwcrit2, clwfac=clwfac, pdeep=cfg.pdeep,
        pdeepth=cfg.pdeepth, rkshallow=cfg.rkshallow, gamma_ev=cfg.gamma_ev,
        albsmin=cfg.albsmin, albsmax=cfg.albsmax, albsminf=cfg.albsminf,
        albsmaxf=cfg.albsmaxf, albgmin=cfg.albgmin, albgmax=cfg.albgmax,
        drhsfull=cfg.drhsfull, dztop=cfg.dztop, dsmax=cfg.dsmax,
        rhosnow=cfg.rhosnow, soildiff=cfg.soildiff, sicediff=cfg.sicediff,
        snowdiff=cfg.snowdiff, soilcap=cfg.soilcap, sicecap=cfg.sicecap,
        snowcap=cfg.snowcap,
        albsea=cfg.albsea, albice=cfg.albice, dz0sea=cfg.dz0sea, dz0ice=cfg.dz0ice,
        drhssea=cfg.drhssea, drhsice=cfg.drhsice, charnock=cfg.charnock,
        tfreeze=cfg.tfreeze, crhos=cfg.crhos, crhoi=cfg.crhoi, crhosn=cfg.crhosn,
        cps=cfg.cps, cpi=cfg.cpi, ckapi=cfg.ckapi, ckapsn=cfg.ckapsn,
        clfi=cfg.clfi, clfsn=cfg.clfsn, xdt=deltsec, dtmix=deltsec,
        xmind=cfg.xmind, xmaxd=cfg.xmaxd, thicec=cfg.thicec, cicemin=cfg.cicemin,
        co2=cfg.co2, rlue=cfg.rlue, co2conv=cfg.co2conv,
        tau_veg_sec=cfg.tau_veg * cfg.n_days_per_year * cfg.solar_day,
        tau_soil_sec=cfg.tau_soil * cfg.n_days_per_year * cfg.solar_day,
        rnbiocats=cfg.rnbiocats, ncveg=float(cfg.ncveg),
        taunc_ocean_sec=cfg.taunc_ocean * cfg.solar_day,
        taunc_ice_sec=cfg.taunc_ice * cfg.solar_day,
    )


# =============================================================================
# 5. Master standalone prolog + optional cold-start nkits warmup
# =============================================================================

def init_plasim(
    resolution: str = "T21",
    nlev: int = 10,
    *,
    planet: str = "earth",
    config: Optional[PlasimConfig] = None,
    data_dir: Optional[Path] = None,
    lsg_data_dir: Optional[Path] = None,
    yfsst: Optional[np.ndarray] = None,
    xflxice: Optional[np.ndarray] = None,
    initial_tracers: Optional[np.ndarray] = None,
    warmup: bool = True,
    **overrides,
) -> Tuple[PlasimConsts, PlasimState]:
    """Standalone pure-Python PlaSim initialization (``prolog`` + cold-start warmup).

    Builds all GPU-resident ``PlasimConsts`` and initial ``PlasimState`` directly
    from PlaSim ``.sra`` surface files (bundled for Earth T21/T31/T42 and Mars
    T21/T31/T42) or analytically in aquaplanet/exoplanet mode (``naqua=1``).

    Args:
      resolution: Standard truncation preset (``"T21"``, ``"T31"``, ``"T42"``,
        ``"T63"``, ``"T85"``); ignored if ``config`` is passed explicitly.
      nlev: Number of vertical sigma levels (e.g. ``5``, ``10``, ``20``).
      planet: Planet preset (``"earth"``, ``"mars"``, ``"exo"``, ``"tidally_locked"``).
      config: Optional explicit :class:`PlasimConfig` instance.
      data_dir: Optional path containing ``N{nlat:03d}_surf_*.sra`` files.
      warmup: If ``True`` (default), runs PlaSim's ``nkits`` small-timestep
        startup sequence (halving/doubling ``delt`` without advancing ``nstep``)
        so the returned state is smoothly balanced for immediate ``plasim_run``.
      **overrides: Any :class:`PlasimConfig` keyword overrides (e.g. ``co2=560.0``,
        ``ndcycle=1``, ``nperpetual=80``, ``naqua=1``, ``kick=0``, ``nfixorb=1``).

    Returns:
      ``(consts, state)`` ready for :func:`plasim_step` / :func:`plasim_run`.
    """
    if config is not None:
        cfg = config.resolved()
    else:
        cfg = PlasimConfig.from_resolution(
            resolution=resolution, nlev=nlev, planet=planet, **overrides
        )

    nlat, nlon, nhor = cfg.nlat, cfg.nlon, cfg.nhor
    nlev, nlep, ntru, nesp, nlsoil = cfg.nlev, cfg.nlep, cfg.ntru, cfg.nesp, cfg.nlsoil

    # 1. Gaussian grid & Legendre matrices
    sid, gwd = inigau(nlat)
    csq = 1.0 - sid * sid
    cola = np.sqrt(csq)
    rcsq = np.repeat(1.0 / csq, nlon)
    misc_zgw = np.repeat(gwd, nlon)
    qi, qj, qc, qe, qm, qq, qu, qv = legini(nlat, ntru, sid, gwd)
    lp = build_legendre_pack(qi, qj, qu, qv, qc, qe, qm, qq, nlat, nlon, ntru)

    # 2. Vertical levels, diffusion & semi-implicit matrices
    (
        sigma, sigmah, dsigma, rdsig,
        damp, tfrc, tdissd, tdissz, tdisst, tdissq,
        sakpp, rnindex, t0,
    ) = initpm(cfg)
    tkp, t01s2, c_mat, g_mat, tau_mat = initsi(cfg, sigmah, dsigma, rdsig, t0)
    delt = PLASIM_TWOPI / float(cfg.ntspd)
    bm1 = makebm(nlev, ntru, delt, t0, dsigma, g_mat, tau_mat)

    # 3. Initial spectral fields (initfd + setzt + optional kick noise)
    srp = setzt(cfg, sigma, t0)
    sd = np.zeros((nlev, nesp), dtype=np.float64)
    st = np.zeros((nlev, nesp), dtype=np.float64)
    sz = np.zeros((nlev, nesp), dtype=np.float64)
    sq = np.zeros((nlev, nesp), dtype=np.float64)
    sp = np.zeros(nesp, dtype=np.float64)
    st[:, 0] = srp[:, 0]
    if nesp > 2:
        sz[:, 2] = PLASIM_EZ
    if cfg.kick == 1 and nesp > 2 * cfg.ntp1:
        rng = np.random.default_rng(cfg.seed)
        zscale = 1.0e-4 / math.sqrt(2.0)
        sp[2 * cfg.ntp1 :] += zscale * (rng.random(nesp - 2 * cfg.ntp1) - 0.5)

    # 4. Radiation & precipitation static arrays
    rad_rcl1 = np.asarray(cfg.rcl1, dtype=np.float64)
    rad_rcl2 = np.asarray(cfg.rcl2, dtype=np.float64)
    rad_acl2 = np.asarray(cfg.acl2, dtype=np.float64)
    dqco2 = np.full((nlev, nhor), cfg.co2, dtype=np.float64)
    rain_rcrit = np.maximum(0.85, np.maximum(sigma, 1.0 - sigma))

    # 5. Surface / land / sea / ice / ocean initialization (surfini -> landini -> seaini)
    n_start_step = _cal2step_360(cfg)
    jm1_l, jm2_l, zgw2_l = _momint_np(n_start_step + 1, cfg, use_perpetual=True)
    zgw1_l = 1.0 - zgw2_l
    jm1_s, jm2_s, zgw2_s = _momint_np(n_start_step + 1, cfg, use_perpetual=False)
    zgw1_s = 1.0 - zgw2_s

    ww = PLASIM_TWOPI / cfg.sidereal_day
    cv = cfg.plarad * ww
    rdbrv = cfg.gascon / PLASIM_RV
    psurf_init = cfg.psurf_sea_level  # Pre-topography psurf used inside landini & seaini

    ddir = resolve_data_dir(nlat, resolution=cfg.resolution_name, data_dir=data_dir, planet=cfg.planet)
    if cfg.naqua != 0:
        dls = np.zeros(nhor, dtype=np.float64)
        doro = np.zeros(nhor, dtype=np.float64)
        sop = np.zeros(nesp, dtype=np.float64)
        dglac = np.zeros(nhor, dtype=np.float64)
        dforest = np.full(nhor, cfg.rinifor, dtype=np.float64)
        dwmax = np.full(nhor, cfg.wsmax, dtype=np.float64)
        dz0clim = np.full(nhor, cfg.dz0land, dtype=np.float64)
        dz0climo = np.zeros(nhor, dtype=np.float64)
        dalbcl = np.full((14, nhor), cfg.albland, dtype=np.float64)
        darea = np.repeat(gwd, nlon)
        duroff = np.zeros(nhor, dtype=np.float64)
        dvroff = np.zeros(nhor, dtype=np.float64)
    else:
        doro_raw, has_oro = read_surface_field(ddir, nlat, 129, nhor, klot=1)
        # Coupled LSG uses its own LSG-consistent T21 land-sea mask (lsg/dat/N032_surf_0172.sra)
        lsg_mask_dir = Path(lsg_data_dir) if lsg_data_dir is not None else (Path(__file__).resolve().parent / "data" / "lsg")
        if cfg.nlsg > 0 and data_dir is None and (lsg_mask_dir / f"N{nlat:03d}_surf_0172.sra").is_file():
            dls_raw, has_ls = read_surface_field(lsg_mask_dir, nlat, 172, nhor, klot=1, default=np.ones(nhor))
        else:
            dls_raw, has_ls = read_surface_field(ddir, nlat, 172, nhor, klot=1, default=np.ones(nhor))
        if not has_oro and not has_ls:
            raise FileNotFoundError(
                f"No PlaSim .sra boundary files found for N{nlat:03d} ({cfg.resolution_name}) in {ddir}. "
                f"Pass data_dir=... or use naqua=1 for aquaplanet mode."
            )
        doro_scaled = doro_raw * cfg.oroscale
        sop = _gp2sp_np(doro_scaled, qc, nlat, nlon, nesp) / (cv * cv)
        if cfg.noromax < ntru:
            sop = np.where(rnindex > cfg.noromax, 0.0, sop)
        if cfg.nspinit > 0:
            sp = -sop * (cv * cv) / (cfg.gascon * cfg.tgr)
        doro = doro_raw  # landini re-reads raw doro before roffini
        dls = np.where(dls_raw > 0.5, 1.0, 0.0)

        dz0clim, _ = read_surface_field(ddir, nlat, 173, nhor, klot=1, default=np.full(nhor, cfg.dz0land))
        dz0climo, _ = read_surface_field(ddir, nlat, 1730, nhor, klot=1, default=np.zeros(nhor))
        dglac, _ = read_surface_field(ddir, nlat, 232, nhor, klot=1, default=np.zeros(nhor))
        dforest, _ = read_surface_field(ddir, nlat, 212, nhor, klot=1, default=np.full(nhor, cfg.rinifor))
        dwmax, _ = read_surface_field(ddir, nlat, 229, nhor, klot=1, default=np.full(nhor, cfg.wsmax))
        dalbcl, _ = read_surface_field(ddir, nlat, 174, nhor, klot=14, default=np.full((14, nhor), cfg.albland))
        dwmax = np.maximum(dwmax, 0.0)
        if cfg.dzglac > 0.0:
            dglac = np.where(doro > cfg.dzglac * cfg.ga, 1.0, dglac)
        dglac = np.where(dglac > 0.5, 1.0, 0.0)

        if np.any(dls < 0.5):
            darea, duroff, dvroff = _roffini_np(doro, dls, sid, gwd, cfg)
        else:
            darea = np.repeat(gwd, nlon)
            duroff = np.zeros(nhor, dtype=np.float64)
            dvroff = np.zeros(nhor, dtype=np.float64)

    # Land cold-start state (landini + soilini)
    dsoilz = np.asarray(cfg.dsoilz[:nlsoil], dtype=np.float64)
    land_mask = dls > 0.0
    dtclsoil, _ = (
        read_surface_field(ddir, nlat, 209, nhor, klot=1, default=np.full(nhor, cfg.tmelt))
        if cfg.naqua == 0 else (np.full(nhor, cfg.tmelt), False)
    )
    land_dts = np.where(land_mask, dtclsoil, 1.0e20)
    land_dtsm = np.where(land_mask, land_dts, 1.0e20)
    land_dsnowz = np.zeros(nhor, dtype=np.float64)
    land_dsnowt = np.full(nhor, cfg.tmelt, dtype=np.float64)
    land_dsoilt = np.where(land_mask[None, :], land_dts[None, :], cfg.tmelt)
    land_dsoilt = np.broadcast_to(land_dsoilt, (nlsoil, nhor)).copy()
    if cfg.nwatcini > 0:
        dwatc = np.where(land_mask, cfg.dwatcini, 0.0)
    else:
        dwatc = np.where(land_mask, cfg.drhsland * cfg.drhsfull * dwmax, 0.0)
    land_driver = np.zeros(nhor, dtype=np.float64)

    # Land surface humidity, albedo, roughness, snow, glaciers (landini:280-328)
    dalbclim = zgw1_l * dalbcl[jm1_l, :] + zgw2_l * dalbcl[jm2_l, :]
    land_dts_safe = np.where(land_mask, land_dts, cfg.tmelt)
    dqs_l = rdbrv * cfg.ra1 * np.exp(cfg.ra2 * (land_dts_safe - cfg.tmelt) / (land_dts_safe - cfg.ra4)) / psurf_init
    dqs_l = dqs_l / (1.0 - (1.0 / rdbrv - 1.0) * dqs_l)
    land_dqs = np.where(land_mask, dqs_l, 1.0e20)

    dsnow = np.zeros(nhor, dtype=np.float64)
    dalb = np.zeros(nhor, dtype=np.float64)
    drhs = np.zeros(nhor, dtype=np.float64)
    dz0 = np.zeros(nhor, dtype=np.float64)
    dt_surf = np.zeros(nhor, dtype=np.float64)
    dq_surf = np.zeros(nhor, dtype=np.float64)

    # Non-glacier land
    drhs_l = np.where(dwmax > 0.0, np.minimum(1.0, dwatc / np.where(dwmax > 0.0, cfg.drhsfull * dwmax, 1.0)), 0.0)
    dalb_l = dalbclim.copy()
    dsnowz_l = land_dsnowz.copy()

    # Glacier points
    glac_mask = land_mask & (dglac > 0.5)
    dsnowz_l = np.where(glac_mask, max(cfg.dsmax, 0.0), dsnowz_l)
    zdalb_g = (cfg.albgmax - cfg.albgmin) * (land_dts_safe - 263.16) / (cfg.tmelt - 263.16)
    dalb_g = np.maximum(cfg.albgmin, np.minimum(cfg.albgmax, cfg.albgmax - zdalb_g))
    dalb_l = np.where(glac_mask, dalb_g, dalb_l)
    drhs_l = np.where(glac_mask, 1.0, drhs_l)

    land_dsnowz = dsnowz_l
    dsnow = np.where(land_mask, land_dsnowz, dsnow)
    dalb = np.where(land_mask, dalb_l, dalb)
    drhs = np.where(land_mask, drhs_l, drhs)
    dz0 = np.where(land_mask, dz0clim, dz0)
    dt_surf = np.where(land_mask, land_dts, dt_surf)
    dq_surf = np.where(land_mask, land_dqs, dq_surf)

    dtsoil = np.where(land_mask, land_dsoilt[0], 0.0)
    dtd2 = np.where(land_mask, land_dsoilt[1], 0.0) if nlsoil > 2 else np.zeros(nhor)
    dtd3 = np.where(land_mask, land_dsoilt[2], 0.0) if nlsoil > 3 else np.zeros(nhor)
    dtd4 = np.where(land_mask, land_dsoilt[3], 0.0) if nlsoil > 4 else np.zeros(nhor)
    dtd5 = np.where(land_mask, land_dsoilt[nlsoil - 1], 0.0)

    # Ocean & Sea-Ice initialization (seaini -> iceini -> oceanini; skipped on dry planets)
    sea_mask = dls < 0.5
    has_ocean = bool(np.any(sea_mask)) if cfg.has_ocean is None else bool(cfg.has_ocean)
    if not np.any(sea_mask):
        has_ocean = False
    cfg = replace(cfg, has_ocean=has_ocean)

    ice_xls = dls.copy()
    oce_yls = dls.copy()
    ice_xgw = misc_zgw.copy()

    if has_ocean:
        # Read climatological SST (0169) and sea ice cover (0210)
        lat_2d = np.repeat(np.arcsin(sid), nlon)
        analytic_sst = np.maximum(cfg.tfreeze, 271.25 + 29.0 * (np.cos(lat_2d) ** 2))
        xclsst_raw, has_sst = (
            read_surface_field(ddir, nlat, 169, nhor, klot=14)
            if (cfg.naqua == 0 and ddir.is_dir()) else (np.tile(analytic_sst[None, :], (14, 1)), False)
        )
        if not has_sst:
            xclsst_raw = np.tile(analytic_sst[None, :], (14, 1))
        yclsst = np.maximum(xclsst_raw, cfg.tfreeze)

        # Support nperpetual_ocean / nperpetual_ice at initialization
        if cfg.nperpetual_ocean > 0:
            jm1_o, jm2_o, zgw2_o = _momint_np(n_start_step + 1, replace(cfg, nperpetual=cfg.nperpetual_ocean), use_perpetual=True)
        else:
            jm1_o, jm2_o, zgw2_o = jm1_s, jm2_s, zgw2_s
        if cfg.nperpetual_ice > 0:
            jm1_i, jm2_i, zgw2_i = _momint_np(n_start_step + 1, replace(cfg, nperpetual=cfg.nperpetual_ice), use_perpetual=True)
        else:
            jm1_i, jm2_i, zgw2_i = jm1_s, jm2_s, zgw2_s
        zgw1_o, zgw1_i = 1.0 - zgw2_o, 1.0 - zgw2_i

        oce_ysst = zgw1_o * yclsst[jm1_o, :] + zgw2_o * yclsst[jm2_o, :]
        oce_ymld = np.full(nhor, cfg.dlayer[0], dtype=np.float64)

        xclicec, has_icec = (
            read_surface_field(ddir, nlat, 210, nhor, klot=14)
            if (cfg.naqua == 0 and ddir.is_dir()) else (np.zeros((14, nhor)), False)
        )
        if has_icec:
            if float(np.max(xclicec)) > 5.0:
                xclicec = xclicec * 0.01
        elif cfg.naqua == 0:
            xclicec = np.where(yclsst <= cfg.tfreeze, 1.0, 0.0)

        xcliced, has_iced = (
            read_surface_field(ddir, nlat, 211, nhor, klot=14)
            if (cfg.naqua == 0 and ddir.is_dir()) else (np.full((14, nhor), -999.0), False)
        )
        if not has_iced:
            xcliced = _make_ice_thickness(xclicec, nlat, nlon) if cfg.naqua == 0 else np.zeros((14, nhor))

        xclicec = np.where(ice_xls[None, :] >= 1.0, 0.0, xclicec)
        xcliced = np.where(ice_xls[None, :] >= 1.0, 0.0, xcliced)

        xclicec2 = np.maximum(zgw1_i * xclicec[jm1_i, :] + zgw2_i * xclicec[jm2_i, :], 0.0)
        xcliced2 = np.maximum(zgw1_i * xcliced[jm1_i, :] + zgw2_i * xcliced[jm2_i, :], 0.0)
        xclicec2 = np.where(xcliced2 <= 0.0, 0.0, xclicec2)

        ice_xiced = xcliced2.copy()
        ice_xicec = np.where(xclicec2 >= cfg.thicec, 1.0, 0.0)
        ice_xsst = oce_ysst.copy()
        ice_xts = ice_xsst.copy()
        ice_xmld = oce_ymld.copy()
        ice_xsnow = np.zeros(nhor, dtype=np.float64)
        ice_xicecc = np.zeros(nhor, dtype=np.float64)
        ice_xoheat = np.zeros(nhor, dtype=np.float64)

        # seaini over sea points
        sea_dsst = np.where(sea_mask, ice_xsst, 0.0)
        sea_dts = np.where(sea_mask, ice_xts, 0.0)
        dmld = np.where(sea_mask, ice_xmld, 0.0)
        dicec = np.where(sea_mask, ice_xicec, 0.0)
        diced = np.where(sea_mask, ice_xiced, 0.0)
        dsnow = np.where(sea_mask, ice_xsnow, dsnow)
        dt_surf = np.where(sea_mask, sea_dts, dt_surf)

        dt_s_safe = np.where(sea_mask, dt_surf, cfg.tmelt)
        dqs_s = rdbrv * cfg.ra1 * np.exp(cfg.ra2 * (dt_s_safe - cfg.tmelt) / (dt_s_safe - cfg.ra4)) / psurf_init
        dqs_s = dqs_s / (1.0 - (1.0 / rdbrv - 1.0) * dqs_s)
        sea_dqs = np.where(sea_mask, dqs_s, 0.0)
        dq_surf = np.where(sea_mask, sea_dqs, dq_surf)

        drhs_s = cfg.drhssea * (1.0 - dicec) + cfg.drhsice * dicec
        dalb_s = cfg.albsea * (1.0 - dicec) + dicec * np.minimum(cfg.albice, 0.5 + 0.025 * (273.0 - sea_dts))
        dz0_s = cfg.dz0sea * (1.0 - dicec) + cfg.dz0ice * dicec

        drhs = np.where(sea_mask, drhs_s, drhs)
        dalb = np.where(sea_mask, dalb_s, dalb)
        dz0 = np.where(sea_mask, dz0_s, dz0)
    else:
        oce_ysst = np.zeros(nhor, dtype=np.float64)
        oce_ymld = np.zeros(nhor, dtype=np.float64)
        ice_xiced = np.zeros(nhor, dtype=np.float64)
        ice_xicec = np.zeros(nhor, dtype=np.float64)
        ice_xsst = np.zeros(nhor, dtype=np.float64)
        ice_xts = np.zeros(nhor, dtype=np.float64)
        ice_xmld = np.zeros(nhor, dtype=np.float64)
        ice_xsnow = np.zeros(nhor, dtype=np.float64)
        ice_xicecc = np.zeros(nhor, dtype=np.float64)
        ice_xoheat = np.zeros(nhor, dtype=np.float64)
        sea_dsst = np.zeros(nhor, dtype=np.float64)
        sea_dts = np.zeros(nhor, dtype=np.float64)
        sea_dqs = np.zeros(nhor, dtype=np.float64)
        dmld = np.zeros(nhor, dtype=np.float64)
        dicec = np.zeros(nhor, dtype=np.float64)
        diced = np.zeros(nhor, dtype=np.float64)

    # 6. Final prolog adjustment: mean surface pressure reduced by mean topography (plasim.f90:423-425)
    zmeanoro = float(sop[0]) * cv * cv / math.sqrt(2.0)
    zdlnp = zmeanoro / cfg.gascon / cfg.tgr
    psurf = math.exp(math.log(psurf_init) - zdlnp)
    scalars = build_scalars_from_config(cfg, psurf=psurf)

    def _j(a):
        return jnp.asarray(a, dtype=jnp.float64)

    # 7. Extended Ocean / Sea-Ice forcing constants & deep slab state (when enabled)
    use_ocean_full = has_ocean and (
        cfg.nocean == 0 or cfg.nice == 0 or cfg.nsnow == 0 or cfg.ntskin == 0
        or cfg.nfluko_ocean > 0 or cfg.nfluko_ice > 0
        or cfg.nhdiff_ocean > 0 or cfg.nlev_oce > 1
        or cfg.nperpetual_ocean > 0 or cfg.nperpetual_ice > 0
        or cfg.nlsg > 0
    )
    ocean_full_consts = None
    oce_deep_t = None
    if use_ocean_full:
        if xflxice is not None:
            xflxice_arr = np.asarray(xflxice, dtype=np.float64)
            if xflxice_arr.ndim == 1:
                xflxice_arr = np.tile(xflxice_arr[None, :], (14, 1))
        elif cfg.nfluko_ice == 1 and ddir.is_dir():
            xflxice_arr, _ = read_surface_field(ddir, nlat, 709, nhor, klot=14, default=np.zeros((14, nhor)))
        else:
            xflxice_arr = np.zeros((14, nhor), dtype=np.float64)

        if yfsst is not None:
            yfsst_arr = np.asarray(yfsst, dtype=np.float64)
            if yfsst_arr.ndim == 1:
                yfsst_arr = np.tile(yfsst_arr[None, :], (14, 1))
        elif cfg.nfluko_ocean == 1 and ddir.is_dir():
            yfsst_arr, _ = read_surface_field(ddir, nlat, 903, nhor, klot=14, default=np.zeros((14, nhor)))
        else:
            yfsst_arr = np.zeros((14, nhor), dtype=np.float64)

        # Multi-layer thicknesses & interface vertical diffusivities (oceanmod.f90:224-233)
        dl_arr = np.asarray(cfg.dlayer, dtype=np.float64)
        ymld_layers = np.broadcast_to(dl_arr[:, None], (cfg.nlev_oce, nhor)).copy()
        hdiffk_arr = np.asarray(cfg.hdiffk, dtype=np.float64)
        vd_l = np.asarray(cfg.vdiffkl, dtype=np.float64)
        if cfg.nlev_oce > 1:
            vdiffk_arr = (dl_arr[:-1] * vd_l[:-1] + dl_arr[1:] * vd_l[1:]) / (dl_arr[:-1] + dl_arr[1:])
            oce_deep_t = _j(np.tile(oce_ysst[None, :], (cfg.nlev_oce, 1)))
        else:
            vdiffk_arr = np.zeros((1,), dtype=np.float64)

        # hdiffo Gaussian metrics (oceanmod.f90:156-172)
        dlam_oce = PLASIM_TWOPI / float(nlon)
        lat_oce = np.arcsin(sid)
        cphi_oce = np.cos(lat_oce)
        dphi_oce = lat_oce[1:] - lat_oce[:-1]
        cphih_oce = np.empty((nlat - 1,), dtype=np.float64)
        dmue_oce = np.empty((nlat,), dtype=np.float64)
        zzsi = 1.0
        for j in range(nlat // 2):
            zzsi -= gwd[j]
            ch = math.cos(math.asin(max(-1.0, min(1.0, zzsi))))
            cphih_oce[j] = ch
            cphih_oce[nlat - 2 - j] = ch
            dmue_oce[j] = -gwd[j]
            dmue_oce[nlat - 1 - j] = -gwd[j]

        ocean_full_consts = OceanFullConsts(
            yclsst=_j(yclsst), xclsst=_j(xclsst_raw),
            xclicec=_j(xclicec), xcliced=_j(xcliced),
            xflxice=_j(xflxice_arr), yfsst=_j(yfsst_arr),
            ymld_layers=_j(ymld_layers), hdiffk=_j(hdiffk_arr), vdiffk=_j(vdiffk_arr),
            dlam=_j(dlam_oce), cphi=_j(cphi_oce), dphi=_j(dphi_oce),
            cphih=_j(cphih_oce), dmue=_j(dmue_oce),
        )

    # 8. SIMBA Dynamic Vegetation initialization (simba.f90::vegini)
    veg_consts = None
    veg_state = None
    if cfg.nveg > 0:
        dforest = np.where(dls == 0.0, 0.0, dforest)  # simba.f90:165
        veg_consts = VegConsts(
            dz0climo=_j(dz0climo),
            dagg=_j(np.full(nhor, cfg.rinidagg, dtype=np.float64)),
            dsc=_j(np.full(nhor, cfg.rinidsc, dtype=np.float64)),
            dmr=_j(np.full(nhor, cfg.rinidmr, dtype=np.float64)),
            dgrow=_j(np.full(nhor, cfg.forgrow, dtype=np.float64)),
        )
        z_v = jnp.zeros((nhor,), dtype=jnp.float64)
        veg_state = VegState(
            dcveg=_j(np.full(nhor, cfg.riniveg, dtype=np.float64)),
            dcsoil=_j(np.full(nhor, cfg.rinisoil, dtype=np.float64)),
            dlai=z_v,
            dvsoil=z_v,
            dforest=_j(dforest),
            dwmax=_j(dwmax),
            agpp=z_v, anpp=z_v, agppl=z_v, agppw=z_v,
            anogrow=z_v, aresh=z_v, alitter=z_v,
        )

    # 9. TPCORE FFSL Advection & Passive Tracers initialization (tracermod.f90)
    tpcore_geom = None
    tracer_state = None
    if cfg.nsela > 0 or cfg.nqspec == 0:
        if cfg.nsela > 0:
            from .kernels.tpcore import init_tpcore_geometry
            deltsec_full = cfg.solar_day / float(cfg.ntspd)
            tpcore_geom = init_tpcore_geometry(
                nlat, nlon, nlev, sid, dsigma, deltsec_full, cfg.plarad, umax=50.0,
            )
        if initial_tracers is not None:
            tr_arr = np.asarray(initial_tracers, dtype=np.float64)
            if tr_arr.shape != (cfg.ntrace, nlev, nlat, nlon):
                raise ValueError(
                    f"initial_tracers must have shape {(cfg.ntrace, nlev, nlat, nlon)} (got {tr_arr.shape})"
                )
        else:
            tr_arr = np.ones((cfg.ntrace, nlev, nlat, nlon), dtype=np.float64)
        tracer_state = TracerState(
            dq_atm=jnp.zeros((nlev, nhor), dtype=jnp.float64),
            dtrace=_j(tr_arr),
        )

    # 10. LSG 3D Dynamic Ocean & Coupler initialization (lsgmod.f90 + cpl.f90)
    lsg_consts = None
    lsg_cpl = None
    lsg_state = None
    if cfg.nlsg > 0:
        from .lsg_coupler import init_lsg_coupler, load_lsg_bundle
        from .lsg_ocean import init_lsg_ocean

        lsg_bundle = load_lsg_bundle(lsg_data_dir)
        kdcoup = max(1, cfg.naomod // cfg.ntspd)
        dt_lsg = float(kdcoup) * 86400.0
        lsg_consts, lsg_state = init_lsg_ocean(
            depth_in=lsg_bundle["depth"],
            fricin_in=None,
            depp_in=None,
            t_init=lsg_bundle["t"],
            s_init=lsg_bundle["s"],
            u_init=lsg_bundle["u"],
            v_init=lsg_bundle["v"],
            ub_init=lsg_bundle["ub"],
            vb_init=lsg_bundle["vb"],
            utotold_init=lsg_bundle["utotold"],
            vtotold_init=lsg_bundle["vtotold"],
            wold_init=lsg_bundle["wold"],
            zeta_init=lsg_bundle["zeta"],
            sice_init=lsg_bundle["sice"],
            nhor_atm=nhor,
            dt_sec=dt_lsg,
            kiterm=cfg.lsg_kiterm,
            naqua=cfg.naqua,
        )
        lsg_cpl = init_lsg_coupler(
            sid, gwd, dls, lsg_consts, lsg_bundle,
            naomod=cfg.naomod, ncoupling=cfg.nlsg, nroffc=cfg.lsg_nroffc,
            nflsst=cfg.lsg_nflsst, nfltau=cfg.lsg_nfltau, nflice=cfg.lsg_nflice,
            nflfresh=cfg.lsg_nflfresh, nfloheat=cfg.lsg_nfloheat,
            cfacsst=cfg.lsg_cfacsst, cfacice=cfg.lsg_cfacice,
            cfactau=cfg.lsg_cfactau, cfacfresh=cfg.lsg_cfacfresh,
        )

    consts = PlasimConsts(
        cfg=cfg,
        sigma=_j(sigma), sigmah=_j(sigmah), dsigma=_j(dsigma), rdsig=_j(rdsig),
        t0=_j(t0), t01s2=_j(t01s2), tkp=_j(tkp),
        c_mat=_j(c_mat), g_mat=_j(g_mat), tau_mat=_j(tau_mat), bm1=_j(bm1),
        damp=_j(damp), tfrc=_j(tfrc),
        tdissd=_j(tdissd), tdissz=_j(tdissz), tdisst=_j(tdisst), tdissq=_j(tdissq),
        rcsq=_j(rcsq), sop=_j(sop), srp=_j(srp), sakpp=_j(sakpp), rnindex=_j(rnindex),
        qi=_j(qi), qj=_j(qj), qc=_j(qc), qe=_j(qe), qm=_j(qm), qq=_j(qq), qu=_j(qu), qv=_j(qv),
        sid=_j(sid), cola=_j(cola), gwd=_j(gwd), misc_zgw=_j(misc_zgw),
        rad_rcl1=_j(rad_rcl1), rad_rcl2=_j(rad_rcl2), rad_acl2=_j(rad_acl2),
        dqco2=_j(dqco2), rain_rcrit=_j(rain_rcrit),
        dls=_j(dls), dglac=_j(dglac), dforest=_j(dforest), dwmax=_j(dwmax),
        dsoilz=_j(dsoilz), darea=_j(darea), duroff=_j(duroff), dvroff=_j(dvroff),
        dalbcl=_j(dalbcl), ice_xls=_j(ice_xls), ice_xgw=_j(ice_xgw), oce_yls=_j(oce_yls),
        lp=lp, scalars=scalars,
        ocean_full=ocean_full_consts,
        veg_consts=veg_consts,
        tpcore_geom=tpcore_geom,
        lsg_consts=lsg_consts,
        lsg_cpl=lsg_cpl,
    )

    zeros_lh = jnp.zeros((nlep, nhor), dtype=jnp.float64)
    zeros_h = jnp.zeros((nhor,), dtype=jnp.float64)
    state = PlasimState(
        nstep=jnp.int32(n_start_step),
        sd=_j(sd), st=_j(st), sz=_j(sz), sq=_j(sq), sp=_j(sp),
        sdm=_j(sd), stm=_j(st), szm=_j(sz), sqm=_j(sq), spm=_j(sp),
        sdp=_j(sd), stp=_j(st), szp=_j(sz), sqp=_j(sq), spp=_j(sp),
        dt_surf=_j(dt_surf), dq_surf=_j(dq_surf),
        dcc=zeros_lh, dql=zeros_lh,
        dalb=_j(dalb), drhs=_j(drhs), dz0=_j(dz0),
        land_dts=_j(land_dts), land_dtsm=_j(land_dtsm), land_dqs=_j(land_dqs),
        land_dsnowz=_j(land_dsnowz), land_dsnowt=_j(land_dsnowt), land_dsoilt=_j(land_dsoilt),
        dwatc=_j(dwatc), land_driver=_j(land_driver), dsnow=_j(dsnow),
        dtsoil=_j(dtsoil), dtd2=_j(dtd2), dtd3=_j(dtd3), dtd4=_j(dtd4), dtd5=_j(dtd5),
        ice_xts=_j(ice_xts), ice_xsst=_j(ice_xsst), ice_xmld=_j(ice_xmld),
        ice_xicec=_j(ice_xicec), ice_xiced=_j(ice_xiced), ice_xsnow=_j(ice_xsnow),
        ice_xicecc=_j(ice_xicecc), ice_xoheat=_j(ice_xoheat),
        oce_ysst=_j(oce_ysst), oce_ymld=_j(oce_ymld),
        sea_dsst=_j(sea_dsst), sea_dts=_j(sea_dts), sea_dqs=_j(sea_dqs), dmld=_j(dmld),
        dicec=_j(dicec), diced=_j(diced), dsmelt=zeros_h, dsndch=zeros_h,
        oce_deep_t=oce_deep_t,
        veg_state=veg_state,
        tracer_state=tracer_state,
        lsg_state=lsg_state,
    )

    if warmup and cfg.nkits > 0:
        from .step import run_cold_start_warmup
        state = run_cold_start_warmup(state, consts)

    return consts, state
