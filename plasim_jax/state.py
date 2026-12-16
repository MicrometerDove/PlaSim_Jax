"""Resolution-general JAX PyTree containers for PlaSim-JAX."""
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple, Optional
import numpy as np
import jax
import jax.numpy as jnp

from .config import PlasimConfig, PLASIM_TWOPI, PLASIM_EZ

jax.config.update("jax_enable_x64", True)


class LegendrePack(NamedTuple):
    """Pre-packed triangular Legendre tensors for zero-scatter spectral transforms."""

    qi_mn: jax.Array       # (nlat, ntp1, ntp1)
    qj_mn: jax.Array       # (nlat, ntp1, ntp1)
    qu_mn: jax.Array       # (nlat, ntp1, ntp1)
    qv_mn: jax.Array       # (nlat, ntp1, ntp1)
    qc_mn: jax.Array       # (nlat//2, ntp1, ntp1)
    qe_mn: jax.Array       # (nlat//2, ntp1, ntp1)
    qm_mn: jax.Array       # (nlat//2, ntp1, ntp1)
    qq_mn: jax.Array       # (nlat//2, ntp1, ntp1)
    tri_idx: jax.Array     # (ntp1, ntp1) int32
    tri_mask: jax.Array    # (ntp1, ntp1) bool
    m_idx: jax.Array       # (ncsp,) int32
    n_idx: jax.Array       # (ncsp,) int32
    sym_mn: jax.Array      # (ntp1, ntp1) bool
    m_vals: jax.Array      # (1, nlon//2) float64


def build_legendre_pack(
    qi, qj, qu, qv, qc, qe, qm, qq,
    nlat: int, nlon: int, ntru: int,
) -> LegendrePack:
    """Build static zero-scatter triangular Legendre tensors for any resolution."""
    ntp1 = ntru + 1
    ncsp = ntp1 * (ntru + 2) // 2
    nh = nlat // 2
    m_np, n_np = np.triu_indices(ntp1)
    tri_idx_np = np.zeros((ntp1, ntp1), dtype=np.int32)
    tri_mask_np = np.zeros((ntp1, ntp1), dtype=bool)
    tri_idx_np[m_np, n_np] = np.arange(ncsp, dtype=np.int32)
    tri_mask_np[m_np, n_np] = True
    sym_np = ((np.arange(ntp1)[:, None] + np.arange(ntp1)[None, :]) % 2) == 0

    def _pack_full(q):
        arr = np.zeros((nlat, ntp1, ntp1), dtype=np.float64)
        arr[:, m_np, n_np] = np.asarray(q, dtype=np.float64)
        return jnp.asarray(arr, dtype=jnp.float64)

    def _pack_half(q):
        arr = np.zeros((nh, ntp1, ntp1), dtype=np.float64)
        arr[:, m_np, n_np] = np.asarray(q, dtype=np.float64)[:nh, :]
        return jnp.asarray(arr, dtype=jnp.float64)

    return LegendrePack(
        qi_mn=_pack_full(qi),
        qj_mn=_pack_full(qj),
        qu_mn=_pack_full(qu),
        qv_mn=_pack_full(qv),
        qc_mn=_pack_half(qc),
        qe_mn=_pack_half(qe),
        qm_mn=_pack_half(qm),
        qq_mn=_pack_half(qq),
        tri_idx=jnp.asarray(tri_idx_np),
        tri_mask=jnp.asarray(tri_mask_np),
        m_idx=jnp.asarray(m_np, dtype=jnp.int32),
        n_idx=jnp.asarray(n_np, dtype=jnp.int32),
        sym_mn=jnp.asarray(sym_np),
        m_vals=jnp.arange(nlon // 2, dtype=jnp.float64)[None, :],
    )


class PlasimScalars(NamedTuple):
    """Differentiable GPU-resident float64 scalar parameters for a PlaSim configuration."""

    # Core planet / pumamod
    akap: jax.Array
    ga: jax.Array
    gascon: jax.Array
    acpd: jax.Array
    adv: jax.Array
    rdbrv: jax.Array
    psurf: jax.Array
    ww: jax.Array
    cv: jax.Array
    ct: jax.Array
    plavor: jax.Array
    delt: jax.Array
    delt2: jax.Array
    deltsec: jax.Array
    deltsec2: jax.Array
    solar_day: jax.Array
    pnu: jax.Array
    pnu21: jax.Array
    dampsp: jax.Array
    twopi: jax.Array
    alv: jax.Array
    als: jax.Array
    tmelt: jax.Array
    ra1: jax.Array
    ra2: jax.Array
    ra4: jax.Array
    # Fluxmod
    zumin: jax.Array
    vdiff_lamm: jax.Array
    vdiff_b: jax.Array
    vdiff_c: jax.Array
    vdiff_d: jax.Array
    # Radmod
    gsol0: jax.Array
    dawn: jax.Array
    solclat: jax.Array
    solcdec: jax.Array
    clgray: jax.Array
    th2oc: jax.Array
    tswr1: jax.Array
    tswr2: jax.Array
    tswr3: jax.Array
    tpofmt: jax.Array
    acllwr: jax.Array
    a0o3: jax.Array
    a1o3: jax.Array
    aco3: jax.Array
    bo3: jax.Array
    co3: jax.Array
    toffo3: jax.Array
    o3scale: jax.Array
    eccen: jax.Array
    obliqr: jax.Array
    lambm0: jax.Array
    mvelpp: jax.Array
    # Rainmod
    rhbeta: jax.Array
    rbeta: jax.Array
    clwcrit1: jax.Array
    clwcrit2: jax.Array
    clwfac: jax.Array
    pdeep: jax.Array
    pdeepth: jax.Array
    rkshallow: jax.Array
    gamma_ev: jax.Array
    # Landmod
    albsmin: jax.Array
    albsmax: jax.Array
    albsminf: jax.Array
    albsmaxf: jax.Array
    albgmin: jax.Array
    albgmax: jax.Array
    drhsfull: jax.Array
    dztop: jax.Array
    dsmax: jax.Array
    rhosnow: jax.Array
    soildiff: jax.Array
    sicediff: jax.Array
    snowdiff: jax.Array
    soilcap: jax.Array
    sicecap: jax.Array
    snowcap: jax.Array
    # Seamod / icemod / oceanmod
    albsea: jax.Array
    albice: jax.Array
    dz0sea: jax.Array
    dz0ice: jax.Array
    drhssea: jax.Array
    drhsice: jax.Array
    charnock: jax.Array
    tfreeze: jax.Array
    crhos: jax.Array
    crhoi: jax.Array
    crhosn: jax.Array
    cps: jax.Array
    cpi: jax.Array
    ckapi: jax.Array
    ckapsn: jax.Array
    clfi: jax.Array
    clfsn: jax.Array
    xdt: jax.Array
    dtmix: jax.Array
    xmind: jax.Array
    xmaxd: jax.Array
    thicec: jax.Array
    cicemin: jax.Array
    # Extended ocean/ice & SIMBA vegetation scalars
    co2: jax.Array
    rlue: jax.Array
    co2conv: jax.Array
    tau_veg_sec: jax.Array
    tau_soil_sec: jax.Array
    rnbiocats: jax.Array
    ncveg: jax.Array
    taunc_ocean_sec: jax.Array
    taunc_ice_sec: jax.Array


class OceanFullConsts(NamedTuple):
    """Static climatologies, Q-flux tables, and diffusion metrics for extended ocean/ice modes."""
    yclsst: jax.Array         # (14, nhor) clim SST [K] (>= tfreeze)
    xclsst: jax.Array         # (14, nhor) clim SST [K] (raw for icemod)
    xclicec: jax.Array        # (14, nhor) clim sea-ice cover
    xcliced: jax.Array        # (14, nhor) clim sea-ice thickness [m]
    xflxice: jax.Array        # (14, nhor) prescribed sea-ice Q-flux (0709) [W/m^2]
    yfsst: jax.Array          # (14, nhor) prescribed ocean Q-flux (0903) [W/m^2]
    ymld_layers: jax.Array    # (nlev_oce, nhor) layer thicknesses [m]
    hdiffk: jax.Array         # (nlev_oce,) horizontal diffusivities [m^2/s]
    vdiffk: jax.Array         # (max(1, nlev_oce-1),) vertical interface diffusivities [m^2/s]
    dlam: jax.Array           # scalar 2*pi/nlon
    cphi: jax.Array           # (nlat,) cos(lat)
    dphi: jax.Array           # (nlat-1,) lat[j+1] - lat[j]
    cphih: jax.Array          # (nlat-1,) half-lat cos
    dmue: jax.Array           # (nlat,) -gw[j]


class VegConsts(NamedTuple):
    """Static SIMBA vegetation parameters (simba.f90 + landmod 1730)."""
    dz0climo: jax.Array       # (nhor,) topographic roughness length (code 1730) [m]
    dagg: jax.Array           # (nhor,) above-ground growth allocation
    dsc: jax.Array            # (nhor,) stomatal conductance factor
    dmr: jax.Array            # (nhor,) max vegetation roughness [m]
    dgrow: jax.Array          # (nhor,) growth fraction


class VegState(NamedTuple):
    """Prognostic SIMBA dynamic vegetation pools, land couplings, and diagnostics."""
    dcveg: jax.Array          # (nhor,) vegetation biomass [kg C / m^2]
    dcsoil: jax.Array         # (nhor,) soil carbon [kg C / m^2]
    dlai: jax.Array           # (nhor,) leaf area index [m^2 / m^2]
    dvsoil: jax.Array         # (nhor,) vegetation soil cover [0..1]
    dforest: jax.Array        # (nhor,) dynamic forest cover (used when nveg==2)
    dwmax: jax.Array          # (nhor,) dynamic soil bucket capacity [m] (used when nveg==2)
    agpp: jax.Array           # (nhor,) accumulated GPP
    anpp: jax.Array           # (nhor,) accumulated NPP
    agppl: jax.Array          # (nhor,) accumulated light-limited GPP
    agppw: jax.Array          # (nhor,) accumulated water-limited GPP
    anogrow: jax.Array        # (nhor,) accumulated non-growth carbon flux
    aresh: jax.Array          # (nhor,) accumulated heterotrophic respiration
    alitter: jax.Array        # (nhor,) accumulated litterfall


class TracerState(NamedTuple):
    """Prognostic grid-point moisture (nqspec==0) and TPCORE 3D passive tracers."""
    dq_atm: jax.Array         # (nlev, nhor) atmospheric specific humidity (N->S)
    dtrace: jax.Array         # (ntrace, nlev, nlat, nlon) S->N tracers (index 0 = q if nqspec==0)


def make_scalars(**kwargs) -> PlasimScalars:
    """Convert plain Python floats into a GPU-resident PlasimScalars PyTree."""
    return PlasimScalars(**{k: jnp.asarray(float(kwargs[k]), dtype=jnp.float64) for k in PlasimScalars._fields})


_CONST_ARRAY_FIELDS = (
    "sigma", "sigmah", "dsigma", "rdsig", "t0", "t01s2", "tkp",
    "c_mat", "g_mat", "tau_mat", "bm1",
    "damp", "tfrc", "tdissd", "tdissz", "tdisst", "tdissq",
    "rcsq", "sop", "srp", "sakpp", "rnindex",
    "qi", "qj", "qc", "qe", "qm", "qq", "qu", "qv",
    "sid", "cola", "gwd", "misc_zgw",
    "rad_rcl1", "rad_rcl2", "rad_acl2", "dqco2", "rain_rcrit",
    "dls", "dglac", "dforest", "dwmax", "dsoilz",
    "darea", "duroff", "dvroff", "dalbcl",
    "ice_xls", "ice_xgw", "oce_yls",
    "lp", "scalars",
    "ocean_full", "veg_consts", "tpcore_geom", "lsg_consts", "lsg_cpl",
)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class PlasimConsts:
    """Time-invariant PlaSim arrays, pre-packed Legendre tensors, scalars, and config.

    Registered as a JAX PyTree with ``cfg`` as static auxiliary metadata and all
    arrays / ``lp`` / ``scalars`` as dynamic children (compatible with ``jit``,
    ``vmap``, and ``grad`` across any resolution without extra ``static_argnums``).
    """

    cfg: PlasimConfig
    # Vertical & spectral dynamics
    sigma: jax.Array       # (nlev,)
    sigmah: jax.Array      # (nlev,)
    dsigma: jax.Array      # (nlev,)
    rdsig: jax.Array       # (nlev,)
    t0: jax.Array          # (nlev,)
    t01s2: jax.Array       # (nlev,)
    tkp: jax.Array         # (nlev,)
    c_mat: jax.Array       # (nlev, nlev)
    g_mat: jax.Array       # (nlev, nlev)
    tau_mat: jax.Array     # (nlev, nlev)
    bm1: jax.Array         # (ntru, nlev, nlev)
    damp: jax.Array        # (nlev,)
    tfrc: jax.Array        # (nlev,)
    tdissd: jax.Array      # (nlev,)
    tdissz: jax.Array      # (nlev,)
    tdisst: jax.Array      # (nlev,)
    tdissq: jax.Array      # (nlev,)
    rcsq: jax.Array        # (nhor,)
    sop: jax.Array         # (nesp,)
    srp: jax.Array         # (nlev, nesp)
    sakpp: jax.Array       # (nlev, nesp)
    rnindex: jax.Array     # (nesp,)
    # Legendre matrices (nlat, ncsp)
    qi: jax.Array
    qj: jax.Array
    qc: jax.Array
    qe: jax.Array
    qm: jax.Array
    qq: jax.Array
    qu: jax.Array
    qv: jax.Array
    # Latitudinal / weights
    sid: jax.Array         # (nlat,)
    cola: jax.Array        # (nlat,)
    gwd: jax.Array         # (nlat,)
    misc_zgw: jax.Array    # (nhor,)
    # Radiation / Rain
    rad_rcl1: jax.Array    # (3,)
    rad_rcl2: jax.Array    # (3,)
    rad_acl2: jax.Array    # (3,)
    dqco2: jax.Array       # (nlev, nhor)
    rain_rcrit: jax.Array  # (nlev,)
    # Land / Sea masks & static fields
    dls: jax.Array         # (nhor,)
    dglac: jax.Array       # (nhor,)
    dforest: jax.Array     # (nhor,)
    dwmax: jax.Array       # (nhor,)
    dsoilz: jax.Array      # (nlsoil,)
    darea: jax.Array       # (nhor,)
    duroff: jax.Array      # (nhor,)
    dvroff: jax.Array      # (nhor,)
    dalbcl: jax.Array      # (14, nhor)
    ice_xls: jax.Array     # (nhor,)
    ice_xgw: jax.Array     # (nhor,)
    oce_yls: jax.Array     # (nhor,)
    # Pre-packed Legendre tensors & differentiable scalars
    lp: LegendrePack
    scalars: PlasimScalars
    # Optional extended subsystem constants (None when disabled -> zero overhead)
    ocean_full: Optional[OceanFullConsts] = None
    veg_consts: Optional[VegConsts] = None
    tpcore_geom: Optional[Any] = None
    lsg_consts: Optional[Any] = None
    lsg_cpl: Optional[Any] = None

    def tree_flatten(self):
        children = tuple(getattr(self, f) for f in _CONST_ARRAY_FIELDS)
        return children, self.cfg

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        kwargs = dict(zip(_CONST_ARRAY_FIELDS, children))
        return cls(cfg=aux_data, **kwargs)


class PlasimState(NamedTuple):
    """Complete prognostic state carried from step t to step t+1 (native JAX GPU layout)."""

    nstep: jax.Array          # int32 scalar
    # Spectral state: (nlev, nesp) and (nesp,)
    sd: jax.Array
    st: jax.Array
    sz: jax.Array
    sq: jax.Array
    sp: jax.Array
    sdm: jax.Array
    stm: jax.Array
    szm: jax.Array
    sqm: jax.Array
    spm: jax.Array
    sdp: jax.Array
    stp: jax.Array
    szp: jax.Array
    sqp: jax.Array
    spp: jax.Array
    # Persistent gridpoint surface/cloud/radiation state
    dt_surf: jax.Array        # (nhor,)
    dq_surf: jax.Array        # (nhor,)
    dcc: jax.Array            # (nlep, nhor)
    dql: jax.Array            # (nlep, nhor)
    dalb: jax.Array           # (nhor,)
    drhs: jax.Array           # (nhor,)
    dz0: jax.Array            # (nhor,)
    # Persistent land state
    land_dts: jax.Array       # (nhor,)
    land_dtsm: jax.Array      # (nhor,)
    land_dqs: jax.Array       # (nhor,)
    land_dsnowz: jax.Array    # (nhor,)
    land_dsnowt: jax.Array    # (nhor,)
    land_dsoilt: jax.Array    # (nlsoil, nhor)
    dwatc: jax.Array          # (nhor,)
    land_driver: jax.Array    # (nhor,)
    dsnow: jax.Array          # (nhor,)
    dtsoil: jax.Array         # (nhor,)
    dtd2: jax.Array           # (nhor,)
    dtd3: jax.Array           # (nhor,)
    dtd4: jax.Array           # (nhor,)
    dtd5: jax.Array           # (nhor,)
    # Persistent sea-ice & mixed-layer ocean state
    ice_xts: jax.Array        # (nhor,)
    ice_xsst: jax.Array       # (nhor,)
    ice_xmld: jax.Array       # (nhor,)
    ice_xicec: jax.Array      # (nhor,)
    ice_xiced: jax.Array      # (nhor,)
    ice_xsnow: jax.Array      # (nhor,)
    ice_xicecc: jax.Array     # (nhor,)
    ice_xoheat: jax.Array     # (nhor,)
    oce_ysst: jax.Array       # (nhor,)
    oce_ymld: jax.Array       # (nhor,)
    sea_dsst: jax.Array       # (nhor,)
    sea_dts: jax.Array        # (nhor,)
    sea_dqs: jax.Array        # (nhor,)
    dmld: jax.Array           # (nhor,)
    dicec: jax.Array          # (nhor,)
    diced: jax.Array          # (nhor,)
    dsmelt: jax.Array         # (nhor,)
    dsndch: jax.Array         # (nhor,)
    # Optional extended subsystem states (None when disabled -> zero device memory/overhead)
    oce_deep_t: Optional[jax.Array] = None       # (nlev_oce, nhor) when nlev_oce > 1
    veg_state: Optional[VegState] = None         # when nveg > 0
    tracer_state: Optional[TracerState] = None   # when nsela > 0 or nqspec == 0
    lsg_state: Optional[Any] = None              # LSGState when nlsg > 0


def _rf(path: Path, shape, dtype=np.float64) -> jax.Array:
    """Read Fortran-ordered binary file and return reversed-axis JAX array."""
    arr = np.fromfile(path, dtype=dtype).reshape(shape, order="F")
    if arr.ndim == 2:
        arr = np.ascontiguousarray(arr.T)
    elif arr.ndim == 3:
        arr = np.ascontiguousarray(arr.transpose(2, 1, 0))
    return jnp.asarray(arr, dtype=jnp.float64)


def load_consts(
    snap_root: Path,
    config: Optional[PlasimConfig] = None,
) -> PlasimConsts:
    """Load static arrays from a Fortran reference snapshot directory onto GPU.

    For standalone Fortran-free initialization, prefer ``init_plasim()``.
    """
    from .init import build_scalars_from_config

    cfg = (config or PlasimConfig.from_resolution("T21", 10)).resolved()
    ini = Path(snap_root) / "init"
    nlat, nlon, nhor = cfg.nlat, cfg.nlon, cfg.nhor
    nlev, ntru, ncsp, nesp, nlsoil = cfg.nlev, cfg.ntru, cfg.ncsp, cfg.nesp, cfg.nlsoil

    sop = _rf(ini / "sop.f64", (nesp,))
    qi = _rf(ini / "leg_qi.f64", (ncsp, nlat))
    qj = _rf(ini / "leg_qj.f64", (ncsp, nlat))
    qc = _rf(ini / "leg_qc.f64", (ncsp, nlat))
    qe = _rf(ini / "leg_qe.f64", (ncsp, nlat))
    qm = _rf(ini / "leg_qm.f64", (ncsp, nlat))
    qq = _rf(ini / "leg_qq.f64", (ncsp, nlat))
    qu = _rf(ini / "leg_qu.f64", (ncsp, nlat))
    qv = _rf(ini / "leg_qv.f64", (ncsp, nlat))
    lp = build_legendre_pack(qi, qj, qu, qv, qc, qe, qm, qq, nlat, nlon, ntru)

    # Recompute exact psurf adjusted for mean spectral orography sop[0]
    ww = PLASIM_TWOPI / cfg.sidereal_day
    cv = cfg.plarad * ww
    zmeanoro = float(sop[0]) * cv * cv / np.sqrt(2.0)
    psurf = float(np.exp(np.log(cfg.psurf_sea_level) - zmeanoro / (cfg.gascon * cfg.tgr)))
    scalars = build_scalars_from_config(cfg, psurf=psurf)

    def _tdiss(days: float) -> jax.Array:
        val = (cfg.solar_day / (PLASIM_TWOPI * (days * cfg.solar_day))) if (cfg.nhordif and days > 0.0) else 0.0
        return jnp.full((nlev,), val, dtype=jnp.float64)

    rnindex = jnp.asarray(
        np.fromfile(ini / "nindex.i32", dtype=np.int32).astype(np.float64), dtype=jnp.float64
    )
    dqco2_path = Path(snap_root) / "step160" / "pre_gridpointa" / "rad_dqco2.f64"
    if dqco2_path.is_file():
        dqco2 = _rf(dqco2_path, (nhor, nlev))
    else:
        dqco2 = jnp.full((nlev, nhor), cfg.co2, dtype=jnp.float64)

    return PlasimConsts(
        cfg=cfg,
        sigma=_rf(ini / "sigma.f64", (nlev,)),
        sigmah=_rf(ini / "sigmah.f64", (nlev,)),
        dsigma=_rf(ini / "dsigma.f64", (nlev,)),
        rdsig=_rf(ini / "rdsig.f64", (nlev,)),
        t0=_rf(ini / "t0.f64", (nlev,)),
        t01s2=_rf(ini / "t01s2.f64", (nlev,)),
        tkp=_rf(ini / "tkp.f64", (nlev,)),
        c_mat=_rf(ini / "c_mat.f64", (nlev, nlev)),
        g_mat=_rf(ini / "g_mat.f64", (nlev, nlev)),
        tau_mat=_rf(ini / "tau_mat.f64", (nlev, nlev)),
        bm1=_rf(ini / "bm1.f64", (nlev, nlev, ntru)),
        damp=_rf(ini / "damp.f64", (nlev,)),
        tfrc=_rf(ini / "tfrc.f64", (nlev,)),
        tdissd=_tdiss(cfg.tdissd_days),
        tdissz=_tdiss(cfg.tdissz_days),
        tdisst=_tdiss(cfg.tdisst_days),
        tdissq=_tdiss(cfg.tdissq_days),
        rcsq=_rf(ini / "rcsq.f64", (nhor,)),
        sop=sop,
        srp=_rf(ini / "srp.f64", (nesp, nlev)),
        sakpp=_rf(ini / "sakpp.f64", (nesp, nlev)),
        rnindex=rnindex,
        qi=qi, qj=qj, qc=qc, qe=qe, qm=qm, qq=qq, qu=qu, qv=qv,
        sid=_rf(ini / "sid.f64", (nlat,)),
        cola=_rf(ini / "cola.f64", (nlat,)),
        gwd=_rf(ini / "gwd.f64", (nlat,)),
        misc_zgw=_rf(ini / "misc_zgw.f64", (nhor,)),
        rad_rcl1=_rf(ini / "rad_rcl1.f64", (3,)),
        rad_rcl2=_rf(ini / "rad_rcl2.f64", (3,)),
        rad_acl2=_rf(ini / "rad_acl2.f64", (3,)),
        dqco2=dqco2,
        rain_rcrit=_rf(ini / "rain_rcrit.f64", (nlev,)),
        dls=_rf(ini / "dls.f64", (nhor,)),
        dglac=_rf(ini / "dglac.f64", (nhor,)),
        dforest=_rf(ini / "dforest.f64", (nhor,)),
        dwmax=_rf(ini / "dwmax.f64", (nhor,)),
        dsoilz=_rf(ini / "land_dsoilz.f64", (nlsoil,)),
        darea=_rf(ini / "land_darea.f64", (nhor,)),
        duroff=_rf(ini / "land_duroff.f64", (nhor,)),
        dvroff=_rf(ini / "land_dvroff.f64", (nhor,)),
        dalbcl=_rf(ini / "land_dalbcl.f64", (nhor, 14)),
        ice_xls=_rf(ini / "ice_xls.f64", (nhor,)),
        ice_xgw=_rf(ini / "ice_xgw.f64", (nhor,)),
        oce_yls=_rf(ini / "oce_yls.f64", (nhor,)),
        lp=lp,
        scalars=scalars,
    )


def load_state_from_snapshot(
    snap_dir: Path,
    config: Optional[PlasimConfig] = None,
) -> PlasimState:
    """Load complete prognostic PlasimState from a Fortran binary snapshot directory."""
    cfg = (config or PlasimConfig.from_resolution("T21", 10)).resolved()
    nhor, nlev, nlep, nesp, nlsoil = cfg.nhor, cfg.nlev, cfg.nlep, cfg.nesp, cfg.nlsoil
    d = Path(snap_dir)
    nstep_val = 0
    meta = d / "meta.txt"
    if meta.exists():
        for line in meta.read_text().splitlines():
            if line.startswith("nstep="):
                nstep_val = int(line.split("=")[1].strip())
                break
    dt_full = _rf(d / "dt.f64", (nhor, nlep))
    dq_full = _rf(d / "dq.f64", (nhor, nlep))
    return PlasimState(
        nstep=jnp.int32(nstep_val),
        sd=_rf(d / "sd.f64", (nesp, nlev)),
        st=_rf(d / "st.f64", (nesp, nlev)),
        sz=_rf(d / "sz.f64", (nesp, nlev)),
        sq=_rf(d / "sq.f64", (nesp, nlev)),
        sp=_rf(d / "sp.f64", (nesp,)),
        sdm=_rf(d / "sdm.f64", (nesp, nlev)),
        stm=_rf(d / "stm.f64", (nesp, nlev)),
        szm=_rf(d / "szm.f64", (nesp, nlev)),
        sqm=_rf(d / "sqm.f64", (nesp, nlev)),
        spm=_rf(d / "spm.f64", (nesp,)),
        sdp=_rf(d / "sdp.f64", (nesp, nlev)),
        stp=_rf(d / "stp.f64", (nesp, nlev)),
        szp=_rf(d / "szp.f64", (nesp, nlev)),
        sqp=_rf(d / "sqp.f64", (nesp, nlev)),
        spp=_rf(d / "spp.f64", (nesp,)),
        dt_surf=dt_full[nlev, :],
        dq_surf=dq_full[nlev, :],
        dcc=_rf(d / "dcc.f64", (nhor, nlep)),
        dql=_rf(d / "dql.f64", (nhor, nlep)),
        dalb=_rf(d / "dalb.f64", (nhor,)),
        drhs=_rf(d / "drhs.f64", (nhor,)),
        dz0=_rf(d / "dz0.f64", (nhor,)),
        land_dts=_rf(d / "land_dts.f64", (nhor,)),
        land_dtsm=_rf(d / "land_dtsm.f64", (nhor,)),
        land_dqs=_rf(d / "land_dqs.f64", (nhor,)),
        land_dsnowz=_rf(d / "land_dsnowz.f64", (nhor,)),
        land_dsnowt=_rf(d / "land_dsnowt.f64", (nhor,)),
        land_dsoilt=_rf(d / "land_dsoilt.f64", (nhor, nlsoil)),
        dwatc=_rf(d / "dwatc.f64", (nhor,)),
        land_driver=_rf(d / "land_driver.f64", (nhor,)),
        dsnow=_rf(d / "dsnow.f64", (nhor,)),
        dtsoil=_rf(d / "dtsoil.f64", (nhor,)),
        dtd2=_rf(d / "dtd2.f64", (nhor,)),
        dtd3=_rf(d / "dtd3.f64", (nhor,)),
        dtd4=_rf(d / "dtd4.f64", (nhor,)),
        dtd5=_rf(d / "dtd5.f64", (nhor,)),
        ice_xts=_rf(d / "ice_xts.f64", (nhor,)),
        ice_xsst=_rf(d / "ice_xsst.f64", (nhor,)),
        ice_xmld=_rf(d / "ice_xmld.f64", (nhor,)),
        ice_xicec=_rf(d / "ice_xicec.f64", (nhor,)),
        ice_xiced=_rf(d / "ice_xiced.f64", (nhor,)),
        ice_xsnow=_rf(d / "ice_xsnow.f64", (nhor,)),
        ice_xicecc=_rf(d / "ice_xicecc.f64", (nhor,)),
        ice_xoheat=_rf(d / "ice_xoheat.f64", (nhor,)),
        oce_ysst=_rf(d / "oce_ysst.f64", (nhor,)),
        oce_ymld=_rf(d / "oce_ymld.f64", (nhor,)),
        sea_dsst=_rf(d / "sea_dsst.f64", (nhor,)),
        sea_dts=_rf(d / "sea_dts.f64", (nhor,)),
        sea_dqs=_rf(d / "sea_dqs.f64", (nhor,)),
        dmld=_rf(d / "dmld.f64", (nhor,)),
        dicec=_rf(d / "dicec.f64", (nhor,)),
        diced=_rf(d / "diced.f64", (nhor,)),
        dsmelt=_rf(d / "dsmelt.f64", (nhor,)),
        dsndch=_rf(d / "dsndch.f64", (nhor,)),
    )
