"""PlaSim <-> LSG 3D Ocean Coupler (verbatim port of upstream ``cpl.f90``).

Precomputes exact static grid-remapping linear operators (``cinter`` area-overlap
and ``cinter2`` area-weighted bilinear, each propagated through the exact
Gauss-Seidel ``cfill`` extrapolation loop), global area-conservation weights
(``conserve``, modes 0..4), low-rank runoff basin redistribution (``croffc``,
modes 0..3), and monthly flux-correction tables (``flukofile.txt``) once at
initialization, so runtime coupling inside ``lax.scan`` is pure vectorized JAX.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, Optional, Tuple
import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

from .lsg_ocean import LSG_IEN, LSG_JEN, LSGConsts, LSGState, lsg_ocean_step_core

jax.config.update("jax_enable_x64", True)

_CPL_RKELVIN = 273.16
_CPL_RHO_RATIO = 1000.0 / 1030.0
_ZERR = -9.0e9

_CPL_AUX_FIELDS = (
    "naomod", "ncoupling",
    "ncssta", "ncicea", "ncpmea", "nctaua", "nchfla", "nchflo", "ncssto",
)
_CPL_ARR_FIELDS = (
    "w_a2o_sst", "w_a2o_ice", "w_a2o_pme", "w_a2o_hfl", "w_a2o_vec",
    "w_o2a_hfl", "w_o2a_sst",
    "a_atm", "A_atm", "m_atm",
    "a_oce_s", "A_oce_s", "m_oce_s",
    "a_oce_v", "A_oce_v", "m_oce_v",
    "d_roff", "G_roff", "P_roff",
    "fluko_sst", "fluko_ice", "fluko_fresh", "fluko_taux", "fluko_tauy", "fluko_oheat",
    "cfacsst", "cfacice", "cfactau", "cfacfresh",
)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class LSGCouplerConsts:
    """Static precomputed PlaSim <-> LSG remapping, conservation, runoff, and fluko operators."""
    naomod: int
    ncoupling: int
    # Conservation modes (static ints)
    ncssta: int
    ncicea: int
    ncpmea: int
    nctaua: int
    nchfla: int
    nchflo: int
    ncssto: int
    # Linear remapping matrices (dense float64; called only once every naomod steps)
    w_a2o_sst: jax.Array     # (5184, 2048)
    w_a2o_ice: jax.Array     # (5184, 2048)
    w_a2o_pme: jax.Array     # (5184, 2048)
    w_a2o_hfl: jax.Array     # (5184, 2048)
    w_a2o_vec: jax.Array     # (5184, 2048)
    w_o2a_hfl: jax.Array     # (2048, 5184)
    w_o2a_sst: jax.Array     # (2048, 5184)
    # Conservation area vectors & binary sea masks (1 = sea, 0 = land)
    a_atm: jax.Array         # (2048,)
    A_atm: jax.Array         # scalar
    m_atm: jax.Array         # (2048,)
    a_oce_s: jax.Array       # (5184,)
    A_oce_s: jax.Array       # scalar
    m_oce_s: jax.Array       # (5184,)
    a_oce_v: jax.Array       # (5184,)
    A_oce_v: jax.Array       # scalar
    m_oce_v: jax.Array       # (5184,)
    # Low-rank runoff routing operator croffc: out = d_roff * r + P_roff @ (G_roff @ r)
    d_roff: jax.Array        # (2048,)
    G_roff: jax.Array        # (K, 2048)
    P_roff: jax.Array        # (2048, K)
    # Monthly flux corrections (12, 72, 72) pre-multiplied by enable flags
    fluko_sst: jax.Array
    fluko_ice: jax.Array
    fluko_fresh: jax.Array
    fluko_taux: jax.Array
    fluko_tauy: jax.Array
    fluko_oheat: jax.Array
    # Coupling blend factors (1.0 = 100% PlaSim)
    cfacsst: jax.Array
    cfacice: jax.Array
    cfactau: jax.Array
    cfacfresh: jax.Array

    def tree_flatten(self):
        return (
            tuple(getattr(self, f) for f in _CPL_ARR_FIELDS),
            tuple(getattr(self, f) for f in _CPL_AUX_FIELDS),
        )

    @classmethod
    def tree_unflatten(cls, aux, children):
        kw = dict(zip(_CPL_ARR_FIELDS, children))
        kw.update(zip(_CPL_AUX_FIELDS, aux))
        return cls(**kw)


# =============================================================================
# 1. Exact Static Weight-Matrix Builders (cpl.f90::cinigrids, cinter, cinter2, cfill)
# =============================================================================

def _build_grids_np(zsi_ns: np.ndarray, zgw_ns: np.ndarray):
    """Exact ``cpl.f90::cinigrids`` + ``cmklonlate`` (lines 531-634)."""
    nxa, nya = 64, 32
    nxo, nyo = 72, 72
    zpi = 2.0 * math.asin(1.0)
    z2pi = 2.0 * zpi

    zgw = np.asarray(zgw_ns, dtype=np.float64)
    zgw = 2.0 * zgw / np.sum(zgw)
    zsi = np.asarray(zsi_ns, dtype=np.float64)

    zdxa = z2pi / float(nxa)
    i_a = np.arange(nxa, dtype=np.float64)
    xa = np.broadcast_to((zdxa * i_a)[None, :], (nya, nxa)).copy()
    xa1 = np.broadcast_to(((i_a - 0.5) * zdxa)[None, :], (nya, nxa)).copy()
    xa2 = np.broadcast_to(((i_a + 0.5) * zdxa)[None, :], (nya, nxa)).copy()
    ya_1d = np.arcsin(zsi)
    ya = np.broadcast_to(ya_1d[:, None], (nya, nxa)).copy()

    ya1_1d = np.empty((nya,), dtype=np.float64)
    ya2_1d = np.empty((nya,), dtype=np.float64)
    ya1_1d[0] = 0.5 * zpi
    cum_gw = 1.0
    for j in range(nya - 1):
        cum_gw -= zgw[j]
        edge = math.asin(max(-1.0, min(1.0, cum_gw)))
        ya2_1d[j] = edge
        ya1_1d[j + 1] = edge
    ya2_1d[nya - 1] = -0.5 * zpi
    ya1 = np.broadcast_to(ya1_1d[:, None], (nya, nxa)).copy()
    ya2 = np.broadcast_to(ya2_1d[:, None], (nya, nxa)).copy()
    agw = zdxa * np.abs(np.sin(ya1) - np.sin(ya2))

    # Ocean interior (nyo=72, nxo=72)
    zdxo = z2pi / float(nxo)
    zdyo = zpi / float(nyo)
    j_o = np.arange(1, nyo + 1, dtype=np.float64)
    i_o = np.arange(1, nxo + 1, dtype=np.float64)
    yo_deg = (90.0 / float(nyo)) - (180.0 / float(nyo)) * (j_o - float(nyo // 2))
    yo = np.broadcast_to((yo_deg * zpi / 180.0)[:, None], (nyo, nxo)).copy()
    yo1 = yo - 0.5 * zdyo
    yo2 = yo + 0.5 * zdyo

    # cmklonlate wrapping: exact upstream arithmetic (cpl.f90:618-631, 570-572)
    delta = 360.0 / float(nxo)
    rlonlimit = 180.0 - delta / 100.0
    xos_deg = (((i_o[None, :] - (j_o[:, None] / 2.0)) / (float(nxo) / 2.0)) * 180.0) - delta
    xos_deg = np.where(xos_deg > rlonlimit, -(360.0 - xos_deg), xos_deg)
    xos_deg = np.where(xos_deg < -rlonlimit, -xos_deg, xos_deg)
    xos = xos_deg * zpi / 180.0
    xov = xos + zpi / float(nxo)
    xos = np.where(xos < 0.0, xos + z2pi, xos)
    xov = np.where(xov < 0.0, xov + z2pi, xov)
    xos1, xos2 = xos - 0.5 * zdxo, xos + 0.5 * zdxo
    xov1, xov2 = xov - 0.5 * zdxo, xov + 0.5 * zdxo
    ogw = zdxo * np.abs(np.sin(yo1) - np.sin(yo2))

    return dict(
        xa=xa, xa1=xa1, xa2=xa2, ya=ya, ya1=ya1, ya2=ya2, agw=agw,
        xos=xos, xos1=xos1, xos2=xos2, xov=xov, xov1=xov1, xov2=xov2,
        yo=yo, yo1=yo1, yo2=yo2, ogw=ogw,
    )


def _cfill_weights(W_raw: np.ndarray, miss_mask: np.ndarray, slmo: np.ndarray) -> np.ndarray:
    """Propagate linear interpolation weight rows through exact Gauss-Seidel ``cpl.f90::cfill``."""
    ny, nx = slmo.shape
    n_in = W_raw.shape[1]
    if not np.any(miss_mask):
        return W_raw

    # Pad weight array (ny+2, nx+2, n_in), valid flag, and mutable ppm mask
    W_pad = np.zeros((ny + 2, nx + 2, n_in), dtype=np.float64)
    W_pad[1:ny + 1, 1:nx + 1, :] = W_raw.reshape((ny, nx, n_in))
    valid = np.ones((ny + 2, nx + 2), dtype=bool)
    valid[1:ny + 1, 1:nx + 1] = ~miss_mask
    ppm = np.zeros((ny + 2, nx + 2), dtype=np.float64)
    ppm[1:ny + 1, 1:nx + 1] = slmo

    # Initial periodic/pole halos
    for arr in (W_pad, valid, ppm):
        arr[1:ny + 1, 0] = arr[1:ny + 1, nx]
        arr[1:ny + 1, nx + 1] = arr[1:ny + 1, 1]
        arr[0, 1:nx + 1] = arr[1, 1:nx + 1]
        arr[ny + 1, 1:nx + 1] = arr[ny, 1:nx + 1]

    kmiss = int(np.sum(miss_mask))
    for _ in range(ny * nx + 5):
        if kmiss <= 0:
            break
        kmiss = 0
        for j in range(1, ny + 1):
            for i in range(1, nx + 1):
                if (not valid[j, i]) or (ppm[j, i] < 0.5):
                    zgw = 0.0
                    acc = None
                    for nj, ni in ((j, i - 1), (j, i + 1), (j - 1, i), (j + 1, i)):
                        if valid[nj, ni] and ppm[nj, ni] > 0.0:
                            w_nb = ppm[nj, ni]
                            zgw += w_nb
                            if acc is None:
                                acc = w_nb * W_pad[nj, ni]
                            else:
                                acc = acc + w_nb * W_pad[nj, ni]
                    if zgw > 0.0:
                        W_pad[j, i] = acc / zgw
                        valid[j, i] = True
                        ppm[j, i] = 1.0
                        # Upstream updates ppf halos ONLY (not ppm halos!)
                        if i == 1:
                            W_pad[j, nx + 1] = W_pad[j, i]
                            valid[j, nx + 1] = True
                        if i == nx:
                            W_pad[j, 0] = W_pad[j, i]
                            valid[j, 0] = True
                        if j == 1:
                            W_pad[0, i] = W_pad[j, i]
                            valid[0, i] = True
                        if j == ny:
                            W_pad[ny + 1, i] = W_pad[j, i]
                            valid[ny + 1, i] = True
                if not valid[j, i]:
                    kmiss += 1

    return W_pad[1:ny + 1, 1:nx + 1, :].reshape((ny * nx, n_in))


def _build_cinter_matrix(
    xi1: np.ndarray, xi2: np.ndarray, yi1: np.ndarray, yi2: np.ndarray, slmi: np.ndarray,
    xo1: np.ndarray, xo2: np.ndarray, yo1: np.ndarray, yo2: np.ndarray, slmo: np.ndarray,
) -> np.ndarray:
    """Exact ``cpl.f90::cinter`` + ``cfill`` weight matrix ``(nyo*nxo, nyi*nxi)``."""
    zpi = 2.0 * math.asin(1.0)
    z2pi = 2.0 * zpi
    if yi1[0, 0] >= yi2[0, 0]:
        yi1, yi2 = yi2, yi1
    if yo1[0, 0] >= yo2[0, 0]:
        yo1, yo2 = yo2, yo1

    nyi, nxi = slmi.shape
    nyo, nxo = slmo.shape
    n_in, n_out = nyi * nxi, nyo * nxo

    xil = xi1.ravel()[None, :]
    xir = xi2.ravel()[None, :]
    xol = xo1.ravel()[:, None]
    xor = xo2.ravel()[:, None]

    # Periodic alignment (cpl.f90:1367-1378)
    diff = np.abs(xol - xil)
    shift_o = (diff > zpi) & (xol > xil)
    shift_i = (diff > zpi) & (xil > xol)
    xol_a = np.where(shift_o, xol - z2pi, xol)
    xor_a = np.where(shift_o, xor - z2pi, xor)
    xil_a = np.where(shift_i, xil - z2pi, xil)
    xir_a = np.where(shift_i, xir - z2pi, xir)

    dx = np.maximum(0.0, np.minimum(xor_a, xir_a) - np.maximum(xol_a, xil_a))

    syi1 = np.sin(yi1.ravel())[None, :]
    syi2 = np.sin(yi2.ravel())[None, :]
    syo1 = np.sin(yo1.ravel())[:, None]
    syo2 = np.sin(yo2.ravel())[:, None]
    dy = np.maximum(0.0, np.minimum(syo2, syi2) - np.maximum(syo1, syi1))

    W = dx * dy * slmi.ravel()[None, :]
    zgw = np.sum(W, axis=1)
    has_w = zgw > 0.0
    W = np.where(has_w[:, None], W / np.where(has_w, zgw, 1.0)[:, None], 0.0)

    slmo_f = slmo.ravel()
    miss_flat = (~has_w) & (slmo_f > 0.0)
    # Zero dry points (where not missing)
    W = np.where((~miss_flat)[:, None], W * slmo_f[:, None], 0.0)
    return _cfill_weights(W, miss_flat.reshape((nyo, nxo)), slmo)


def _build_cinter2_matrix(
    pxi: np.ndarray, pyi: np.ndarray, pgwi: np.ndarray, pslmi: np.ndarray,
    pxo: np.ndarray, pyo: np.ndarray, pslmo: np.ndarray,
) -> np.ndarray:
    """Exact ``cpl.f90::cinter2`` + ``cfill`` weight matrix ``(nyo*nxo, nyi*nxi)``."""
    zpi = 2.0 * math.asin(1.0)
    z2pi = 2.0 * zpi
    nyi, nxi = pslmi.shape
    nyo, nxo = pslmo.shape
    n_in = nyi * nxi

    # Padded 1-based Fortran layout: j_p in 0..nyi+1, i_p in 0..nxi
    xi = np.zeros((nyi + 2, nxi + 1), dtype=np.float64)
    yi = np.zeros((nyi + 2, nxi + 1), dtype=np.float64)
    gwi = np.zeros((nyi + 2, nxi + 1), dtype=np.float64)
    slmi = np.zeros((nyi + 2, nxi + 1), dtype=np.float64)
    src_idx = np.zeros((nyi + 2, nxi + 1), dtype=np.int32)

    xi[1:nyi + 1, 1:nxi + 1] = pxi
    yi[1:nyi + 1, 1:nxi + 1] = pyi
    gwi[1:nyi + 1, 1:nxi + 1] = pgwi
    slmi[1:nyi + 1, 1:nxi + 1] = pslmi
    src_idx[1:nyi + 1, 1:nxi + 1] = np.arange(n_in, dtype=np.int32).reshape((nyi, nxi))

    # i = 0 periodic wrap
    xi[1:nyi + 1, 0] = pxi[:, nxi - 1] - z2pi
    yi[1:nyi + 1, 0] = pyi[:, nxi - 1]
    gwi[1:nyi + 1, 0] = pgwi[:, nxi - 1]
    slmi[1:nyi + 1, 0] = pslmi[:, nxi - 1]
    src_idx[1:nyi + 1, 0] = src_idx[1:nyi + 1, nxi]

    # Polar halos j = 0 and j = nyi + 1
    yi_north = pyi[0, 0] > pyi[nyi - 1, 0]
    xi[0, :] = xi[1, :]
    gwi[0, :] = gwi[1, :]
    slmi[0, :] = slmi[1, :]
    src_idx[0, :] = src_idx[1, :]
    yi[0, :] = 0.5 * zpi if yi_north else -0.5 * zpi

    xi[nyi + 1, :] = xi[nyi, :]
    gwi[nyi + 1, :] = gwi[nyi, :]
    slmi[nyi + 1, :] = slmi[nyi, :]
    src_idx[nyi + 1, :] = src_idx[nyi, :]
    yi[nyi + 1, :] = -0.5 * zpi if yi_north else 0.5 * zpi

    W = np.zeros((nyo * nxo, n_in), dtype=np.float64)
    has_w = np.zeros((nyo, nxo), dtype=bool)
    yi_col = yi[:, 1]  # latitude is constant across columns ii

    for jo in range(nyo):
        zyo = float(pyo[jo, 0])
        if yi_north:
            ji_cand = np.where((zyo <= yi_col[:-1]) & (zyo > yi_col[1:]))[0] + 1
        else:
            ji_cand = np.where((zyo >= yi_col[:-1]) & (zyo < yi_col[1:]))[0] + 1
        if ji_cand.size == 0:
            continue
        ji = int(ji_cand[0])
        for io in range(nxo):
            zxo = float(pxo[jo, io])
            out_idx = jo * nxo + io
            # Exact upstream cpl.f90:1519-1587 periodic scan along row ji
            for ii in range(1, nxi + 1):
                zxi = float(xi[ji, ii])
                zxil = float(xi[ji, ii - 1])
                if zxil > zxi:
                    zxil -= z2pi
                if abs(zxil - zxi) > zpi:
                    if zxil > zxi:
                        zxil -= z2pi
                    else:
                        zxi -= z2pi
                if abs(zxo - zxi) > zpi:
                    if zxo > zxi:
                        zxo -= z2pi
                    else:
                        zxi -= z2pi
                        zxil -= z2pi
                if not ((zxo <= zxi) and (zxo > zxil)):
                    continue

                # Row ji
                wx1 = abs(zxo - zxi) * float(slmi[ji, ii - 1])
                wx2 = abs(zxo - zxil) * float(slmi[ji, ii])
                wx = wx1 + wx2
                wy1 = (
                    abs(zyo - float(yi[ji - 1, ii]))
                    * (float(gwi[ji, ii]) * float(slmi[ji, ii]) + float(gwi[ji, ii - 1]) * float(slmi[ji, ii - 1]))
                    if wx > 0.0
                    else 0.0
                )

                # Row ji - 1
                zxi_p = float(xi[ji - 1, ii])
                zxil_p = float(xi[ji - 1, ii - 1])
                if zxil_p > zxi_p:
                    zxil_p -= z2pi
                if abs(zxil_p - zxi_p) > zpi:
                    if zxil_p > zxi_p:
                        zxil_p -= z2pi
                    else:
                        zxi_p -= z2pi
                if abs(zxo - zxi_p) > zpi:
                    if zxo > zxi_p:
                        zxo -= z2pi
                    else:
                        zxi_p -= z2pi
                        zxil_p -= z2pi
                wx1p = abs(zxo - zxi_p) * float(slmi[ji - 1, ii - 1])
                wx2p = abs(zxo - zxil_p) * float(slmi[ji - 1, ii])
                wxp = wx1p + wx2p
                wy2 = (
                    abs(zyo - float(yi[ji, ii]))
                    * (float(gwi[ji - 1, ii]) * float(slmi[ji - 1, ii]) + float(gwi[ji - 1, ii - 1]) * float(slmi[ji - 1, ii - 1]))
                    if wxp > 0.0
                    else 0.0
                )

                wtot = wy1 + wy2
                if wtot > 0.0:
                    if wx > 0.0 and wy1 > 0.0:
                        f1 = wy1 / (wtot * wx)
                        W[out_idx, src_idx[ji, ii - 1]] += f1 * wx1
                        W[out_idx, src_idx[ji, ii]] += f1 * wx2
                    if wxp > 0.0 and wy2 > 0.0:
                        f2 = wy2 / (wtot * wxp)
                        W[out_idx, src_idx[ji - 1, ii - 1]] += f2 * wx1p
                        W[out_idx, src_idx[ji - 1, ii]] += f2 * wx2p
                    has_w[jo, io] = True
                break

    slmo_f = pslmo.ravel()
    miss_flat = (~has_w.ravel()) & (slmo_f > 0.0)
    W = np.where((~miss_flat)[:, None], W * slmo_f[:, None], 0.0)
    return _cfill_weights(W, miss_flat.reshape((nyo, nxo)), pslmo)


def _build_runoff_operator_np(
    nroffc: int,
    iroffi: Optional[np.ndarray],
    iroffo: Optional[np.ndarray],
    a_atm: np.ndarray,
    m_atm: np.ndarray,
):
    """Low-rank exact operator for ``cpl.f90::croffc`` (modes 0, 1, 2, 3)."""
    n_a = a_atm.shape[0]
    if nroffc == 0:
        return np.ones((n_a,), dtype=np.float64), np.zeros((1, n_a), dtype=np.float64), np.zeros((n_a, 1), dtype=np.float64)
    if nroffc == 1:
        A_tot = float(np.sum(a_atm))
        d = np.zeros((n_a,), dtype=np.float64)
        G = a_atm[None, :].copy()
        P = (m_atm / A_tot)[:, None] if A_tot > 0.0 else np.zeros((n_a, 1), dtype=np.float64)
        return d, G, P

    if iroffi is None:
        raise ValueError("nroffc >= 2 requires runoff catchment map iroffi")
    ri = iroffi.ravel()
    ro = iroffo.ravel() if (nroffc == 3 and iroffo is not None) else ri
    nb = max(1, int(np.max(ri)))
    d = np.where(ri == 0, 1.0, 0.0).astype(np.float64)
    G = np.zeros((nb, n_a), dtype=np.float64)
    P = np.zeros((n_a, nb), dtype=np.float64)
    for b in range(1, nb + 1):
        G[b - 1] = np.where(ri == b, a_atm, 0.0)
        m_out = (ro == b)
        A_b = float(np.sum(np.where(m_out, a_atm, 0.0)))
        if A_b > 0.0:
            P[:, b - 1] = np.where(m_out, m_atm / A_b, 0.0)
    return d, G, P


def load_lsg_bundle(lsg_data_dir: Optional[Path] = None) -> Dict[str, np.ndarray]:
    """Load bundled lossless ``lsg_earth.npz`` (or from a custom directory)."""
    if lsg_data_dir is None:
        lsg_data_dir = Path(__file__).resolve().parent / "data" / "lsg"
    npz_path = Path(lsg_data_dir) / "lsg_earth.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(f"LSG data bundle not found at {npz_path}")
    with np.load(npz_path) as data:
        return {k: np.array(data[k]) for k in data.files}


def init_lsg_coupler(
    zsi_ns: np.ndarray,
    zgw_ns: np.ndarray,
    dls_atm: np.ndarray,
    lsg_consts: LSGConsts,
    lsg_bundle: Dict[str, np.ndarray],
    *,
    naomod: int = 320,
    ncoupling: int = 1,
    nroffc: int = 1,
    nflsst: int = 0,
    nfltau: int = 0,
    nflice: int = 0,
    nflfresh: int = 0,
    nfloheat: int = 0,
    cfacsst: float = 1.0,
    cfacice: float = 1.0,
    cfactau: float = 1.0,
    cfacfresh: float = 1.0,
    nissta: int = 0,
    niicea: int = 0,
    nipmea: int = 0,
    nitaua: int = 0,
    nihfla: int = 0,
    nissto: int = 1,
    nihflo: int = 1,
    ncssta: int = 3,
    ncicea: int = 1,
    ncpmea: int = 3,
    nctaua: int = 3,
    nchfla: int = 3,
    nchflo: int = 3,
    ncssto: int = 3,
) -> LSGCouplerConsts:
    """Initialize all static PlaSim <-> LSG remapping, conservation, runoff, and fluko arrays."""
    g = _build_grids_np(zsi_ns, zgw_ns)
    # Mask convention in cpl.f90: 1.0 = sea, 0.0 = land
    aslm = np.rint(1.0 - np.asarray(dls_atm, dtype=np.float64).reshape((32, 64)))
    oslms = np.rint(np.asarray(lsg_consts.wet[0, 2:74, :], dtype=np.float64))
    oslmv = np.rint(np.asarray(lsg_consts.wetvec[0, 2:74, :], dtype=np.float64))

    cache_a2o: Dict[int, np.ndarray] = {}
    cache_o2a: Dict[int, np.ndarray] = {}

    def _get_a2o_sca(mode: int):
        if mode not in cache_a2o:
            if mode == 1:
                cache_a2o[mode] = _build_cinter_matrix(
                    g["xa1"], g["xa2"], g["ya1"], g["ya2"], aslm,
                    g["xos1"], g["xos2"], g["yo1"], g["yo2"], oslms,
                )
            else:
                cache_a2o[mode] = _build_cinter2_matrix(
                    g["xa"], g["ya"], g["agw"], aslm,
                    g["xos"], g["yo"], oslms,
                )
        return cache_a2o[mode]

    def _get_o2a_sca(mode: int):
        if mode not in cache_o2a:
            if mode == 1:
                cache_o2a[mode] = _build_cinter_matrix(
                    g["xos1"], g["xos2"], g["yo1"], g["yo2"], oslms,
                    g["xa1"], g["xa2"], g["ya1"], g["ya2"], aslm,
                )
            else:
                cache_o2a[mode] = _build_cinter2_matrix(
                    g["xos"], g["yo"], g["ogw"], oslms,
                    g["xa"], g["ya"], aslm,
                )
        return cache_o2a[mode]

    if nitaua == 1:
        w_a2o_vec = _build_cinter_matrix(
            g["xa1"], g["xa2"], g["ya1"], g["ya2"], aslm,
            g["xov1"], g["xov2"], g["yo1"], g["yo2"], oslmv,
        )
    else:
        w_a2o_vec = _build_cinter2_matrix(
            g["xa"], g["ya"], g["agw"], aslm,
            g["xov"], g["yo"], oslmv,
        )

    a_atm = (g["agw"] * aslm).ravel()
    a_oce_s = (g["ogw"] * oslms).ravel()
    a_oce_v = (g["ogw"] * oslmv).ravel()
    m_atm = aslm.ravel()
    m_oce_s = oslms.ravel()
    m_oce_v = oslmv.ravel()

    d_roff, G_roff, P_roff = _build_runoff_operator_np(
        nroffc, lsg_bundle.get("iroffi"), lsg_bundle.get("iroffo"), a_atm, m_atm,
    )

    def _fluko_arr(key: str, flag: int):
        base = lsg_bundle.get(key)
        if flag == 1 and base is not None:
            return np.asarray(base, dtype=np.float64)
        return np.zeros((12, 72, 72), dtype=np.float64)

    _j = lambda a: jnp.asarray(a, dtype=jnp.float64)
    return LSGCouplerConsts(
        naomod=int(naomod),
        ncoupling=int(ncoupling),
        ncssta=int(ncssta), ncicea=int(ncicea), ncpmea=int(ncpmea),
        nctaua=int(nctaua), nchfla=int(nchfla), nchflo=int(nchflo), ncssto=int(ncssto),
        w_a2o_sst=_j(_get_a2o_sca(nissta)),
        w_a2o_ice=_j(_get_a2o_sca(niicea)),
        w_a2o_pme=_j(_get_a2o_sca(nipmea)),
        w_a2o_hfl=_j(_get_a2o_sca(nihfla)),
        w_a2o_vec=_j(w_a2o_vec),
        w_o2a_hfl=_j(_get_o2a_sca(nihflo)),
        w_o2a_sst=_j(_get_o2a_sca(nissto)),
        a_atm=_j(a_atm), A_atm=_j(np.sum(a_atm)), m_atm=_j(m_atm),
        a_oce_s=_j(a_oce_s), A_oce_s=_j(np.sum(a_oce_s)), m_oce_s=_j(m_oce_s),
        a_oce_v=_j(a_oce_v), A_oce_v=_j(np.sum(a_oce_v)), m_oce_v=_j(m_oce_v),
        d_roff=_j(d_roff), G_roff=_j(G_roff), P_roff=_j(P_roff),
        fluko_sst=_j(_fluko_arr("fluko_sst", nflsst)),
        fluko_ice=_j(_fluko_arr("fluko_ice", nflice)),
        fluko_fresh=_j(_fluko_arr("fluko_fresh", nflfresh)),
        fluko_taux=_j(_fluko_arr("fluko_taux", nfltau)),
        fluko_tauy=_j(_fluko_arr("fluko_tauy", nfltau)),
        fluko_oheat=_j(_fluko_arr("fluko_oheat", nfloheat)),
        cfacsst=_j(cfacsst), cfacice=_j(cfacice), cfactau=_j(cfactau), cfacfresh=_j(cfacfresh),
    )


# =============================================================================
# 2. Runtime Coupled Step (cpl.f90::clsgstep + cget* + cput* + lsgstep)
# =============================================================================

def _conserve(fi, fo, a_i, A_i, a_o, A_o, m_o, nc: int):
    """Exact upstream ``cpl.f90::conserve`` (modes 0..4)."""
    if nc == 0:
        return fo
    si = jnp.dot(a_i, fi)
    so = jnp.dot(a_o, fo)
    if nc == 1:
        return jnp.where(so != 0.0, fo * (si / jnp.where(so != 0.0, so, 1.0)), fo)
    if nc == 2:
        return jnp.where(so != 0.0, fo * (si / jnp.where(so != 0.0, so, 1.0)) * (A_o / A_i), fo)
    if nc == 3:
        return fo + ((si - so) / A_o) * m_o
    if nc == 4:
        return fo + (si / A_i - so / A_o) * m_o
    return fo


def _pad_lsg_halos(f_72x72):
    """Embed active interior ``(72, 72)`` into full ``(76, 72)`` LSG grid (zero polar halos)."""
    z2 = jnp.zeros((2, LSG_IEN), dtype=f_72x72.dtype)
    return jnp.concatenate([z2, f_72x72, z2], axis=0)


def lsg_couple_step(
    lsg_state: LSGState,
    lsg_consts: LSGConsts,
    cpl: LSGCouplerConsts,
    nstep_oce: jax.Array,
    month_0b: jax.Array,
    zsst_k: jax.Array,
    ztaux: jax.Array,
    ztauy: jax.Array,
    zpme: jax.Array,
    zroff: jax.Array,
    zice_h2o: jax.Array,
    zheat: jax.Array,
) -> Tuple[LSGState, jax.Array, jax.Array]:
    """Accumulate PlaSim fluxes and execute ``lsg_ocean_step_core`` every ``naomod`` steps.

    Matches upstream ``oceanmod.f90:438-456`` + ``cpl.f90::clsgstep``:
      - Accumulates ``taux, tauy, pme + croffc(roff), heat`` on every step.
      - Triggers on ``nstep_oce % naomod == naomod - 1`` using instantaneous
        end-of-interval snapshots for ``zsst_k`` and ``zice_h2o``.
      - Returns ``(new_lsg_state, yfldo_atm, zsst_override_k)`` where
        ``yfldo_atm`` is the persisted deep-ocean heat flux (for ``nlsg==1``)
        and ``zsst_override_k`` is the LSG SST in Kelvin (for ``nlsg>=2``).
    """
    # Apply croffc runoff routing linearly on this step
    zroff_r = cpl.d_roff * zroff + cpl.P_roff @ (cpl.G_roff @ zroff)
    zfresh = zpme + zroff_r

    acc_taux = lsg_state.acc_taux + ztaux
    acc_tauy = lsg_state.acc_tauy + ztauy
    acc_pme = lsg_state.acc_pme + zfresh
    acc_heat = lsg_state.acc_heat + zheat
    acc_n = lsg_state.acc_n + jnp.int32(1)

    trigger = (nstep_oce % jnp.int32(cpl.naomod)) == jnp.int32(cpl.naomod - 1)

    def _run_lsg(_):
        inv_n = 1.0 / jnp.maximum(acc_n.astype(jnp.float64), 1.0)
        m_taux = acc_taux * inv_n
        m_tauy = acc_tauy * inv_n
        m_pme = acc_pme * inv_n
        m_heat = acc_heat * inv_n

        # Remap atm -> oce + conserve + unit conversions (exact cpl.f90 ordering!)
        # 1. SST (conserve in K, THEN -273.16 -> deg C)
        osst_k = _conserve(
            zsst_k, cpl.w_a2o_sst @ zsst_k,
            cpl.a_atm, cpl.A_atm, cpl.a_oce_s, cpl.A_oce_s, cpl.m_oce_s, cpl.ncssta,
        )
        tbound_int = (osst_k - _CPL_RKELVIN).reshape((72, 72)) + cpl.fluko_sst[month_0b]

        # 2. Sea ice (conserve in freshwater eq, THEN * 1000/1030 -> seawater eq)
        oice_fw = _conserve(
            zice_h2o, cpl.w_a2o_ice @ zice_h2o,
            cpl.a_atm, cpl.A_atm, cpl.a_oce_s, cpl.A_oce_s, cpl.m_oce_s, cpl.ncicea,
        )
        sice_int = (oice_fw * _CPL_RHO_RATIO).reshape((72, 72)) + cpl.fluko_ice[month_0b]

        # 3. Freshwater P-E + runoff (* 1000/1030 -> seawater eq)
        opme_fw = _conserve(
            m_pme, cpl.w_a2o_pme @ m_pme,
            cpl.a_atm, cpl.A_atm, cpl.a_oce_s, cpl.A_oce_s, cpl.m_oce_s, cpl.ncpmea,
        )
        pme_int = (opme_fw * _CPL_RHO_RATIO).reshape((72, 72)) + cpl.fluko_fresh[month_0b]

        # 4. Wind stress (vector grid)
        otaux = _conserve(
            m_taux, cpl.w_a2o_vec @ m_taux,
            cpl.a_atm, cpl.A_atm, cpl.a_oce_v, cpl.A_oce_v, cpl.m_oce_v, cpl.nctaua,
        ).reshape((72, 72)) + cpl.fluko_taux[month_0b]
        otauy = _conserve(
            m_tauy, cpl.w_a2o_vec @ m_tauy,
            cpl.a_atm, cpl.A_atm, cpl.a_oce_v, cpl.A_oce_v, cpl.m_oce_v, cpl.nctaua,
        ).reshape((72, 72)) + cpl.fluko_tauy[month_0b]

        # 5. Heat flux (used only when ncoupling >= 2)
        ohfl = _conserve(
            m_heat, cpl.w_a2o_hfl @ m_heat,
            cpl.a_atm, cpl.A_atm, cpl.a_oce_s, cpl.A_oce_s, cpl.m_oce_s, cpl.nchfla,
        ).reshape((72, 72))

        # Apply cfac coupling scaling (1.0 = 100% PlaSim)
        tbound_full = _pad_lsg_halos(cpl.cfacsst * tbound_int)
        sice_full = _pad_lsg_halos(cpl.cfacice * sice_int)
        pme_full = _pad_lsg_halos(cpl.cfacfresh * pme_int)
        taux_full = _pad_lsg_halos(cpl.cfactau * otaux)
        tauy_full = _pad_lsg_halos(cpl.cfactau * otauy)
        hfl_full = _pad_lsg_halos(ohfl)

        next_s, out_lsg = lsg_ocean_step_core(
            lsg_state, lsg_consts,
            tbound_full, taux_full, tauy_full, pme_full, sice_full, hfl_full,
            ncoupling=cpl.ncoupling,
        )

        # Remap oce -> atm
        out_int = out_lsg[2:74, :]
        if cpl.ncoupling < 2:
            flx_oce = (out_int + cpl.fluko_oheat[month_0b]).reshape((-1,))
            yfldo_new = _conserve(
                flx_oce, cpl.w_o2a_hfl @ flx_oce,
                cpl.a_oce_s, cpl.A_oce_s, cpl.a_atm, cpl.A_atm, cpl.m_atm, cpl.nchflo,
            )
            sst_ovr = zsst_k
        else:
            # ncoupling >= 2: +273.16 BEFORE interp & conserve (cpl.f90::cgetssta)
            sst_oce_k = (out_int + _CPL_RKELVIN).reshape((-1,))
            sst_ovr = _conserve(
                sst_oce_k, cpl.w_o2a_sst @ sst_oce_k,
                cpl.a_oce_s, cpl.A_oce_s, cpl.a_atm, cpl.A_atm, cpl.m_atm, cpl.ncssto,
            )
            yfldo_new = jnp.zeros_like(lsg_state.yfldo)

        z0 = jnp.zeros_like(acc_taux)
        fin_s = next_s._replace(
            yfldo=yfldo_new,
            acc_sst=z0, acc_taux=z0, acc_tauy=z0,
            acc_pme=z0, acc_roff=z0, acc_ice=z0, acc_heat=z0,
            acc_n=jnp.int32(0),
        )
        return fin_s, yfldo_new, sst_ovr

    init_s = lsg_state._replace(
        acc_taux=acc_taux, acc_tauy=acc_tauy,
        acc_pme=acc_pme, acc_heat=acc_heat,
        acc_n=acc_n,
    )

    # Use a 0/1-iteration while_loop instead of lax.cond so that under jax.vmap
    # with batched state.nstep, all-False steps (319/320 steps for naomod=320)
    # short-circuit cleanly via jnp.any(trigger) without evaluating the full
    # 3D LSG ocean step on every atmosphere timestep.
    def _cond(carry):
        return carry[0]

    def _body(carry):
        fin_s, yfldo_new, sst_ovr = _run_lsg(None)
        return (jnp.zeros_like(carry[0]), fin_s, yfldo_new, sst_ovr)

    _, out_s, out_yfldo, out_sst = lax.while_loop(
        _cond,
        _body,
        (jnp.asarray(trigger, dtype=jnp.bool_), init_s, lsg_state.yfldo, zsst_k),
    )
    return out_s, out_yfldo, out_sst
