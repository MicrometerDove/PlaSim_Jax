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

    # Planet identity & presets ("earth", "mars", "exo", "tidally_locked")
    planet: str = "earth"
    is_mars: int = 0
    has_ocean: Optional[bool] = None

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
    nperpetual: int = 0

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
    no3: int = 1
    ndcycle: int = 0
    ncstsol: int = 0
    tidal_lock: bool = False
    substellar_lon: float = 180.0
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
    sigh: Optional[Tuple[float, ...]] = None
    nhordif: int = 1
    ndheat: int = 1
    ndivdamp: int = 0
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

    # Extended Ocean / Sea-Ice forcing modes (oceanmod_nl & icemod_nl)
    nocean: int = 1                # 1=slab mixed-layer, 0=prescribed AMIP SST (0169)
    nice: int = 1                  # 1=prognostic sea-ice, 0=prescribed clim sea-ice (0210/0211)
    nsnow: int = 1                 # 1=snow on sea-ice, 0=disable snow on sea-ice
    ntskin: int = 1                # 1=prognostic sea-ice skin temp, 0=skip skintemp
    nfluko_ocean: int = 0          # 0=off, 1=prescribed Q-flux (0903), 2=Newtonian restoring
    taunc_ocean: float = 0.0       # restoring timescale [days] (nfluko_ocean=2)
    nfluko_ice: int = 0            # 0=off, 1=prescribed Q-flux (0709), 2=Newtonian restoring
    taunc_ice: float = 0.0         # restoring timescale [days] (nfluko_ice=2)
    nhdiff_ocean: int = 0          # 1=enable 100-substep ocean horizontal heat diffusion (hdiffo)
    hdiffk: Tuple[float, ...] = (1.0e3,)
    nlev_oce: int = 1              # >1 enables multi-layer slab ocean + semi-implicit vdiffo
    dlayer: Tuple[float, ...] = (50.0,)
    vdiffkl: Tuple[float, ...] = (1.0e-4,)
    nperpetual_ocean: int = 0      # perpetual day-of-year for ocean climatologies
    nperpetual_ice: int = 0        # perpetual day-of-year for sea-ice climatologies

    # SIMBA Dynamic Vegetation (plasim_nl, landmod_nl, vegmod_nl)
    nveg: int = 0                  # 0=off, 1=diagnostic SIMBA, 2=interactive two-way SIMBA
    ncveg: int = 1                 # vegetation carbon timestep accelerator
    rlue: float = 3.4e-10          # light use efficiency [kg C / J]
    co2conv: float = 8.3e-4        # water-limited GPP conversion factor
    tau_veg: float = 10.0          # vegetation biomass turnover time [years]
    tau_soil: float = 42.0         # soil carbon turnover time [years]
    rnbiocats: float = 0.0         # >=2.0 discretizes forest/soil cover into N biome classes
    forgrow: float = 1.0           # initial dgrow fraction
    rinidagg: float = 0.5          # initial above-ground allocation fraction dagg
    rinidsc: float = 1.0           # initial stomatal conductance factor dsc
    rinidmr: float = 2.0           # initial max vegetation roughness length dmr [m]
    rinisoil: float = 0.0          # initial soil carbon pool [kg C / m^2]
    riniveg: float = 0.0           # initial vegetation carbon pool [kg C / m^2]

    # TPCORE FFSL Advection & Passive Tracers (tracermod.f90 / tpcore.f90)
    nsela: int = 0                 # >0 enables TPCORE FFSL 3D tracer advection
    nqspec: int = 1                # 1=spectral q (sq), 0=grid-point q advected by TPCORE tracer 0
    ntrace: int = 1                # number of 3D tracers when nsela > 0
    ffsl_iord: int = 2             # E-W order: 1=upwind, 2=van Leer, 3..6=PPM
    ffsl_jord: int = 2             # N-S order: 1=upwind, 2=van Leer
    ffsl_kord: int = 3             # Vertical PPM order: 3=monotonic, 4=semi-mono, 5=pos-def, 6=unconst
    ffsl_cnst: int = 1             # 1=constant-preserving (delp2), 2=mass-conserving (delp2dyn)
    ffsl_zcross: bool = True       # pass horizontally updated qz to FZPPM
    ffsl_mfct: bool = False        # 3D Zalesak MFCT antidiffusive limiter
    ffsl_fill: bool = False        # 3D negative mass filler

    # LSG 3D Dynamic Ocean Coupling (oceanmod_nl, lsg/dat/input, cpl_namelist)
    nlsg: int = 0                  # 0=off, 1=flux-coupled LSG 3D ocean, 2=direct heat-flux/SST LSG
    naomod: int = 320              # atmosphere steps per LSG coupling step (320 = 10 days at T21)
    lsg_kiterm: int = 8            # QUICK advection-diffusion sub-cycles per LSG step
    lsg_nroffc: int = 1            # runoff routing: 0=local, 1=global mean, 2=basin avg, 3=basin redist
    lsg_nflsst: int = 0            # 1=apply SST flux correction from flukofile
    lsg_nfltau: int = 0            # 1=apply wind-stress flux correction
    lsg_nflice: int = 0            # 1=apply sea-ice flux correction
    lsg_nflfresh: int = 0          # 1=apply freshwater flux correction
    lsg_nfloheat: int = 0          # 1=apply deep-ocean heat flux correction
    lsg_cfacsst: float = 1.0       # SST coupling factor (1.0 = 100% PlaSim)
    lsg_cfacice: float = 1.0       # sea-ice coupling factor
    lsg_cfactau: float = 1.0       # wind-stress coupling factor
    lsg_cfacfresh: float = 1.0     # freshwater coupling factor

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
    def from_resolution(
        cls,
        resolution: str = "T21",
        nlev: int = 10,
        *,
        planet: str = "earth",
        **overrides,
    ) -> "PlasimConfig":
        """Construct a fully resolved PlasimConfig with per-resolution and planet presets.

        Supported ``planet`` presets:
          - ``"earth"``: Standard Earth (``p_earth.f90``).
          - ``"mars"``: Dry Mars with CO2-like constants, no ozone, 660-sol year,
            and 100-step initial divergence damping (``p_mars.f90``).
          - ``"exo"`` / ``"exoplanet"``: Configurable exoplanet aquaplanet (``p_exo.f90``).
          - ``"tidally_locked"``: Synchronous-rotation exoplanet with permanent dayside
            centered at ``substellar_lon`` (default 180 deg) and diurnal-cycle SW enabled.
        """
        pname = planet.lower()
        if pname == "mars":
            return cls.mars(resolution=resolution, nlev=nlev, **overrides)
        if pname in ("exo", "exoplanet"):
            return cls.exoplanet(resolution=resolution, nlev=nlev, **overrides)
        if pname in ("tidally_locked", "tidal_lock", "synchronous"):
            return cls.exoplanet(resolution=resolution, nlev=nlev, tidally_locked=True, **overrides)
        if pname != "earth":
            raise ValueError(
                f"Unknown planet preset {planet!r}. Choose from 'earth', 'mars', 'exo', 'tidally_locked'."
            )
        return cls._build_with_resolution(resolution, nlev, planet="earth", **overrides)

    @classmethod
    def _build_with_resolution(
        cls,
        resolution: str,
        nlev: int,
        **kwargs,
    ) -> "PlasimConfig":
        key = resolution.upper()
        if "nlat" in kwargs:
            nlat = int(kwargs.pop("nlat"))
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

        raw = cls(nlat=nlat, nlev=int(nlev), **kwargs)
        return raw.resolved()

    @classmethod
    def earth(cls, resolution: str = "T21", nlev: int = 10, **overrides) -> "PlasimConfig":
        """Standard Earth preset (upstream ``p_earth.f90``)."""
        return cls._build_with_resolution(resolution, nlev, planet="earth", **overrides)

    @classmethod
    def earth_lsg(cls, nlev: int = 10, *, nlsg: int = 1, naomod: int = 320, **overrides) -> "PlasimConfig":
        """Earth coupled to the 3D Hamburg LSG dynamic ocean (T21, 360-day calendar)."""
        defaults = dict(
            planet="earth",
            nlsg=int(nlsg),
            naomod=int(naomod),
            n_days_per_year=360,
            n_days_per_month=30,
            ocean_mld=50.0,
        )
        defaults.update(overrides)
        return cls._build_with_resolution("T21", nlev, **defaults)

    @classmethod
    def mars(cls, resolution: str = "T21", nlev: int = 10, **overrides) -> "PlasimConfig":
        """Mars preset matching upstream ``p_mars.f90`` and ``landmod.f90``."""
        defaults = dict(
            planet="mars",
            is_mars=1,
            has_ocean=False,
            naqua=0,
            nfixorb=1,
            eccen=0.09341233,
            mvelp=336.04084,
            obliq=25.19,
            rotspd=1.0,
            sidereal_day=88642.663,
            solar_day=88775.24409,
            akap=0.2273,
            alr=0.0025,
            gascon=188.9,
            psurf_sea_level=636.0,
            ra1=610.66,
            ra2=21.875,
            ra4=7.65,
            tgr=210.0,
            n_days_per_month=55,
            n_days_per_year=660,
            ndivdamp=100,
            pnu=0.15,
            oroscale=1.0,
            ga=3.728,
            plarad=3396200.0,
            gsol0=595.0,
            no3=0,
            wsmax=0.0,
        )
        defaults.update(overrides)
        return cls._build_with_resolution(resolution, nlev, **defaults)

    @classmethod
    def exoplanet(
        cls,
        resolution: str = "T21",
        nlev: int = 10,
        *,
        tidally_locked: bool = False,
        substellar_lon: float = 180.0,
        rotation_period_days: Optional[float] = None,
        **overrides,
    ) -> "PlasimConfig":
        """Configurable exoplanet preset (upstream ``p_exo.f90`` + tidal-locking option).

        For slow rotators (e.g. ``rotation_period_days=10.0``), sets both
        ``sidereal_day`` and ``solar_day`` to ``rotation_period_days * 86400``
        so PlaSim's dimensionless dynamical timestep ``delt = 2*pi/ntspd`` stays
        strictly consistent with the physical timestep ``deltsec`` (CFL-stable).
        """
        defaults = dict(
            planet="tidally_locked" if tidally_locked else "exo",
            nfixorb=1,
            naqua=1,
            has_ocean=True,
            tidal_lock=bool(tidally_locked),
            substellar_lon=float(substellar_lon),
        )
        if tidally_locked:
            defaults.update(
                ndcycle=1,
                eccen=0.0,
                obliq=0.0,
                mvelp=0.0,
            )
        if rotation_period_days is not None:
            rot_sec = float(rotation_period_days) * 86400.0
            dpm = max(1, int(round(30.0 / float(rotation_period_days))))
            defaults.update(
                sidereal_day=rot_sec,
                solar_day=rot_sec,
                n_days_per_month=dpm,
                n_days_per_year=12 * dpm,
            )
        elif "sidereal_day" in overrides and "solar_day" not in overrides:
            rot_sec = float(overrides["sidereal_day"])
            rot_days = rot_sec / 86400.0
            dpm = max(1, int(round(30.0 / rot_days)))
            defaults.setdefault("solar_day", rot_sec)
            defaults.setdefault("n_days_per_month", dpm)
            defaults.setdefault("n_days_per_year", 12 * dpm)
        defaults.update(overrides)
        return cls._build_with_resolution(resolution, nlev, **defaults)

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
            n_days_per_month = max(1, int(round((n_days_per_year * self.rotspd) / 12.0)))
            n_days_per_year = 12 * n_days_per_month
            sidereal_day = (n_days_per_year * solar_day) / (n_days_per_year + 1.0)

        # Custom half-level sigma interfaces (plasim.f90:1176)
        neqsig = self.neqsig
        sigh = self.sigh
        if sigh is not None:
            sigh = tuple(float(x) for x in sigh)
            if len(sigh) != self.nlev:
                raise ValueError(f"sigh must have length nlev={self.nlev} (got {len(sigh)})")
            if sigh[0] <= 0.0 or any(b <= a for a, b in zip(sigh, sigh[1:])) or abs(sigh[-1] - 1.0) > 1e-6:
                raise ValueError(f"sigh must be strictly increasing in (0, 1] ending at 1.0 (got {sigh})")
            neqsig = -1
        elif neqsig == -1:
            raise ValueError("neqsig=-1 requires explicit sigh=(...) of length nlev")

        # Tidally locked planets require longitudinal (non-zonal-mean) SW insolation
        ndcycle = 1 if self.tidal_lock else int(self.ndcycle)

        # Mars dry land default (landmod.f90:142)
        wsmax = 0.0 if (self.is_mars == 1 and self.wsmax == 0.5) else self.wsmax

        # Timestep (plasim.f90:1036-1052); small-radius Mars (plarad=3396 km)
        # uses a CFL-safe 2/3 default timestep (ntspd=50, dt~1776s at T21) so
        # full-year runs remain stable through the southern-winter polar jet
        # (pass mpstep=45 explicitly to reproduce raw Fortran default namelist).
        mpstep = self.mpstep
        ntspd = self.ntspd
        if mpstep <= 0 and ntspd <= 0:
            if self.nlat <= 32:
                mpstep = 45
            elif self.nlat <= 48:
                mpstep = 36
            else:
                mpstep = (30 * 64) // self.nlat
            if self.is_mars == 1:
                mpstep = max(10, (mpstep * 2) // 3)
        if mpstep > 0:
            ntspd = int(round(solar_day)) // (mpstep * 60)
            ntspd = ntspd + (ntspd % 2)
        mpstep = int(solar_day / (ntspd * 60))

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
        if self.ndheat > 0 and ndcycle == 0 and neqsig != 1:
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

        # SIMBA disabled on aquaplanets (plasim.f90:1008)
        nveg = 0 if self.naqua != 0 else int(self.nveg)

        # Multi-layer slab ocean arrays normalized to length nlev_oce
        nlev_oce = max(1, int(self.nlev_oce))
        if len(self.dlayer) == nlev_oce:
            dlayer = tuple(float(x) for x in self.dlayer)
        elif len(self.dlayer) == 1:
            dlayer = (float(self.ocean_mld if self.dlayer[0] == 50.0 else self.dlayer[0]),) * nlev_oce
        else:
            raise ValueError(f"dlayer length ({len(self.dlayer)}) must equal nlev_oce ({nlev_oce})")
        if len(self.hdiffk) == nlev_oce:
            hdiffk = tuple(float(x) for x in self.hdiffk)
        elif len(self.hdiffk) == 1:
            hdiffk = (float(self.hdiffk[0]),) * nlev_oce
        else:
            raise ValueError(f"hdiffk length ({len(self.hdiffk)}) must equal nlev_oce ({nlev_oce})")
        if len(self.vdiffkl) == nlev_oce:
            vdiffkl = tuple(float(x) for x in self.vdiffkl)
        elif len(self.vdiffkl) == 1:
            vdiffkl = (float(self.vdiffkl[0]),) * nlev_oce
        else:
            raise ValueError(f"vdiffkl length ({len(self.vdiffkl)}) must equal nlev_oce ({nlev_oce})")

        # Validate TPCORE / LSG requirements
        if self.nsela > 0 and self.nlev < 6:
            raise ValueError(f"TPCORE/FFSL (nsela > 0) requires nlev >= 6 (got {self.nlev})")
        if self.nsela > 0 and self.ntrace < 1:
            raise ValueError(f"ntrace must be >= 1 when nsela > 0 (got {self.ntrace})")
        if self.nlsg > 0:
            if self.nlat != 32:
                raise ValueError(f"Coupled LSG 3D ocean currently requires T21 (nlat=32, got nlat={self.nlat})")
            if n_days_per_year != 360:
                raise ValueError(f"Coupled LSG requires n_days_per_year=360 (got {n_days_per_year})")

        return replace(
            self,
            mpstep=mpstep,
            ntspd=ntspd,
            solar_day=solar_day,
            sidereal_day=sidereal_day,
            n_days_per_year=n_days_per_year,
            n_days_per_month=n_days_per_month,
            neqsig=neqsig,
            sigh=sigh,
            ndcycle=ndcycle,
            wsmax=wsmax,
            nveg=nveg,
            nlev_oce=nlev_oce,
            dlayer=dlayer,
            hdiffk=hdiffk,
            vdiffkl=vdiffkl,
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
