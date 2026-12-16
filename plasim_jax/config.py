"""Resolution-aware configuration for PlaSim-JAX.

Implements upstream PlaSim's resolution-dependent grid geometry, timestep,
hyperdiffusion, and radiation/convection tuning defaults (T21/L5, T21/L10,
T31/L10, T42/L10, and arbitrary custom ``nlat``/``nlev``), while allowing any
parameter to be overridden cleanly.
"""
from dataclasses import dataclass, replace
from typing import Optional, Tuple

RESOLUTION_NLAT = {
    "T21": 32,
    "T31": 48,
    "T42": 64,
    "T63": 96,
    "T85": 128,
}

# PlaSim global constants (plasimmod.f90)
PLASIM_PI = 3.14159265359
PLASIM_TWOPI = PLASIM_PI + PLASIM_PI
PLASIM_EZ = 1.63299310207
PLASIM_RV = 461.51
PLASIM_ACPV = 1870.0


@dataclass(frozen=True)
class PlasimConfig:
    """Static model configuration and switches (hashable PyTree aux_data)."""

    # Grid & spectral geometry
    nlat: int = 32
    nlev: int = 10
    nlsoil: int = 5

    # Timestep & calendar (0 = auto from resolution as in PlaSim readnl)
    mpstep: int = 0
    ntspd: int = 0
    n_days_per_month: int = 30
    n_days_per_year: int = 360
    n_start_year: int = 1
    n_start_month: int = 1

    # Planet / Earth defaults (p_earth.f90 & plasimmod.f90)
    solar_day: float = 86400.0
    sidereal_day: float = 86164.0916
    rotspd: float = 1.0
    ga: float = 9.80665
    plarad: float = 6371220.0
    gascon: float = 287.0
    akap: float = 0.286
    alr: float = 0.0065
    pnu: float = 0.1
    ra1: float = 610.78
    ra2: float = 17.2693882
    ra4: float = 35.86
    alv: float = 2.5008e6
    als: float = 2.8345e6
    tmelt: float = 273.16
    psurf_sea_level: float = 101100.0
    tgr: float = 288.0
    dtrop: float = 12000.0
    dttrp: float = 2.0
    dtep: float = 0.0
    dtns: float = 0.0
    t0_ref: float = 250.0
    oroscale: float = 1.0
    noromax: Optional[int] = None
    nspinit: int = 0

    # Orbit (nfixorb=0 -> Berger 1978 for iyrbp; nfixorb=1 -> fixed AMIP-II)
    nfixorb: int = 0
    iyrbp: Optional[int] = None
    eccen: float = 0.016715
    obliq: float = 23.441
    mvelp: float = 102.7

    # Atmospheric composition & radiation
    gsol0: float = 1365.0
    co2: float = 360.0
    ndcycle: int = 0
    ncstsol: int = 0
    solclat: float = 1.0
    solcdec: float = 1.0
    dawn: float = 0.0
    clgray: float = -1.0
    tpofmt: float = 1.0
    acllwr: float = 0.100
    a0o3: float = 0.25
    a1o3: float = 0.11
    aco3: float = 0.08
    bo3: float = 20000.0
    co3: float = 5000.0
    toffo3: float = 90.0
    o3scale: float = 1.0
    # Resolution-tuned radiation params (None = auto from PlaSim radini)
    th2oc: Optional[float] = None
    tswr1: Optional[float] = None
    tswr2: Optional[float] = None
    tswr3: Optional[float] = None
    rcl1: Tuple[float, float, float] = (0.15, 0.30, 0.60)
    rcl2: Tuple[float, float, float] = (0.15, 0.30, 0.60)
    acl2: Tuple[float, float, float] = (0.05, 0.10, 0.20)

    # Vertical coordinate & diffusion switches
    neqsig: int = 0
    nhordif: int = 1
    ndheat: int = 1
    dampsp: float = 0.0
    nhdiff: Optional[int] = None
    ndel: Optional[int] = None
    tdissd_days: Optional[float] = None
    tdissz_days: Optional[float] = None
    tdisst_days: Optional[float] = None
    tdissq_days: Optional[float] = None

    # Flux / boundary layer defaults
    zumin: float = 1.0
    vdiff_lamm: float = 160.0
    vdiff_b: float = 5.0
    vdiff_c: float = 5.0
    vdiff_d: float = 5.0

    # Convection & precipitation (None = auto from PlaSim rainini)
    nshallow: Optional[int] = None
    gamma_ev: Optional[float] = None
    rhbeta: float = 0.0
    rbeta: float = 0.0
    clwcrit1: float = -0.1
    clwcrit2: float = 0.0
    pdeep: float = 999999.0
    pdeepth: float = 70000.0
    rkshallow: float = 10.0

    # Surface / land / sea / ice / ocean switches & defaults
    naqua: int = 0
    albland: float = 0.2
    albsmin: float = 0.4
    albsmax: float = 0.8
    albsminf: float = 0.3
    albsmaxf: float = 0.4
    albgmin: float = 0.6
    albgmax: float = 0.8
    dz0land: float = 2.0
    drhsland: float = 0.25
    drhsfull: float = 0.4
    dzglac: float = -1.0
    dztop: float = 0.20
    dsmax: float = 5.0
    wsmax: float = 0.5
    rinifor: float = 0.5
    nwatcini: int = 0
    dwatcini: float = 0.0
    rhosnow: float = 330.0
    soildiff: float = 1.8
    sicediff: float = 2.03
    snowdiff: float = 0.31
    soilcap: float = 2.4e6
    sicecap: float = 2.07e6
    snowcap: float = 0.6897e6
    dsoilz: Tuple[float, ...] = (0.4, 0.8, 1.6, 3.2, 6.4)

    albsea: float = 0.069
    albice: float = 0.7
    dz0sea: float = 1.5e-5
    dz0ice: float = 0.001
    drhssea: float = 1.0
    drhsice: float = 1.0
    charnock: float = 0.018
    tfreeze: float = 271.25
    crhos: float = 1030.0
    crhoi: float = 920.0
    crhosn: float = 330.0
    cps: float = 4180.0
    cpi: float = 2070.0
    ckapi: float = 2.03
    ckapsn: float = 0.31
    clfi: float = 3.28e5
    clfsn: float = 3.337e5
    xmind: float = 0.1
    xmaxd: float = 9.0
    thicec: float = 0.5
    cicemin: float = 0.5
    ocean_mld: float = 50.0

    # Cold-start parameters
    nkits: int = 3
    kick: int = 1
    seed: int = 42

    # --- Derived geometric properties ---
    @property
    def nlon(self) -> int:
        return 2 * self.nlat

    @property
    def nhor(self) -> int:
        return self.nlon * self.nlat

    @property
    def ntru(self) -> int:
        return (self.nlon - 1) // 3

    @property
    def ntp1(self) -> int:
        return self.ntru + 1

    @property
    def ncsp(self) -> int:
        return (self.ntru + 1) * (self.ntru + 2) // 2

    @property
    def nesp(self) -> int:
        return 2 * self.ncsp

    @property
    def nlem(self) -> int:
        return self.nlev - 1

    @property
    def nlep(self) -> int:
        return self.nlev + 1

    @property
    def resolution_name(self) -> str:
        return f"T{self.ntru}"

    @classmethod
    def from_resolution(cls, resolution: str = "T21", nlev: int = 10, **overrides) -> "PlasimConfig":
        """Construct a fully resolved PlasimConfig with PlaSim's per-resolution tuning."""
        key = resolution.upper()
        if "nlat" in overrides:
            nlat = int(overrides.pop("nlat"))
        elif key in RESOLUTION_NLAT:
            nlat = RESOLUTION_NLAT[key]
        else:
            raise ValueError(
                f"Unknown resolution {resolution!r}. Choose from {sorted(RESOLUTION_NLAT)} or pass nlat=..."
            )
        if nlat < 4 or nlat % 2 != 0:
            raise ValueError(f"nlat must be an even integer >= 4 (got {nlat})")
        if nlev < 2:
            raise ValueError(f"nlev must be >= 2 (got {nlev})")

        raw = cls(nlat=nlat, nlev=int(nlev), **overrides)
        return raw.resolved()

    def resolved(self) -> "PlasimConfig":
        """Fill all resolution-dependent defaults matching upstream PlaSim Fortran."""
        solar_day = self.solar_day
        sidereal_day = self.sidereal_day
        n_days_per_year = self.n_days_per_year
        n_days_per_month = self.n_days_per_month
        if self.rotspd != 1.0:
            if n_days_per_year == 365:
                n_days_per_year = 360
            solar_day = solar_day / self.rotspd
            n_days_per_year = int(round(n_days_per_year * self.rotspd))
            n_days_per_month = n_days_per_year // 12
            sidereal_day = (n_days_per_year * solar_day) / (n_days_per_year + 1.0)

        # Timestep (plasim.f90:1036-1052)
        mpstep = self.mpstep
        ntspd = self.ntspd
        if mpstep <= 0 and ntspd <= 0:
            if self.nlat <= 32:
                mpstep = 45
            elif self.nlat <= 48:
                mpstep = 36
            else:
                mpstep = (30 * 64) // self.nlat
        if mpstep > 0:
            ntspd = int(round(solar_day)) // (mpstep * 60)
            ntspd = ntspd + (ntspd % 2)
        mpstep = int(round(solar_day / (ntspd * 60)))

        # Hyperdiffusion defaults (plasim.f90:990-997, plasimmod.f90:180,262,443-446)
        if self.ntru == 42:
            def_nhdiff, def_ndel = 16, 4
            def_td, def_tz, def_tt, def_tq = 0.06, 0.30, 0.76, 0.10
        else:
            def_nhdiff, def_ndel = 15, 2
            def_td, def_tz, def_tt, def_tq = 0.20, 1.10, 5.60, 0.10

        nhdiff = def_nhdiff if self.nhdiff is None else self.nhdiff
        ndel = def_ndel if self.ndel is None else self.ndel
        tdissd_days = def_td if self.tdissd_days is None else self.tdissd_days
        tdissz_days = def_tz if self.tdissz_days is None else self.tdissz_days
        tdisst_days = def_tt if self.tdisst_days is None else self.tdisst_days
        tdissq_days = def_tq if self.tdissq_days is None else self.tdissq_days

        # Radiation resolution tuning (radmod.f90:179-243)
        def_th2oc, def_tswr1, def_tswr2, def_tswr3 = 0.024, 0.077, 0.065, 0.0055
        if self.ndheat > 0 and self.ndcycle == 0 and self.neqsig == 0:
            if self.ntru in (21, 1) and self.nlev == 5:
                def_tswr1, def_tswr2, def_tswr3, def_th2oc = 0.02, 0.065, 0.004, 0.024
            elif self.ntru in (21, 1) and self.nlev == 10:
                def_tswr1, def_tswr2, def_tswr3, def_th2oc = 0.077, 0.065, 0.0055, 0.024
            elif self.ntru == 31 and self.nlev == 10:
                def_tswr1, def_tswr2, def_tswr3, def_th2oc = 0.077, 0.067, 0.0055, 0.024
            elif self.ntru == 42 and self.nlev == 10:
                def_tswr1, def_tswr2, def_tswr3, def_th2oc = 0.089, 0.06, 0.0048, 0.0285

        th2oc = def_th2oc if self.th2oc is None else self.th2oc
        tswr1 = def_tswr1 if self.tswr1 is None else self.tswr1
        tswr2 = def_tswr2 if self.tswr2 is None else self.tswr2
        tswr3 = def_tswr3 if self.tswr3 is None else self.tswr3

        # Convection/precipitation resolution tuning (rainmod.f90:75-80)
        def_nshallow = 0 if (self.ntru == 21 and self.nlev == 5) else 1
        def_gamma = 0.007 if (self.ntru == 42 and self.nlev == 10) else 0.01
        nshallow = def_nshallow if self.nshallow is None else self.nshallow
        gamma_ev = def_gamma if self.gamma_ev is None else self.gamma_ev

        noromax = self.ntru if self.noromax is None else self.noromax
        iyrbp = (1950 - self.n_start_year) if self.iyrbp is None else self.iyrbp

        return replace(
            self,
            mpstep=mpstep,
            ntspd=ntspd,
            solar_day=solar_day,
            sidereal_day=sidereal_day,
            n_days_per_year=n_days_per_year,
            n_days_per_month=n_days_per_month,
            nhdiff=nhdiff,
            ndel=ndel,
            tdissd_days=tdissd_days,
            tdissz_days=tdissz_days,
            tdisst_days=tdisst_days,
            tdissq_days=tdissq_days,
            th2oc=th2oc,
            tswr1=tswr1,
            tswr2=tswr2,
            tswr3=tswr3,
            nshallow=nshallow,
            gamma_ev=gamma_ev,
            noromax=noromax,
            iyrbp=iyrbp,
            rotspd=1.0,  # Already applied to solar_day/sidereal_day/calendar
        )
