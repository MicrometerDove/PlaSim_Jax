"""Portable standalone smoke, I/O, diurnal, and planetary tests for PlaSim-JAX.

Runs with zero Fortran runtime dependencies using only bundled ``.sra``
boundary data and analytical aquaplanet/exoplanet initialization.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("JAX_ENABLE_X64", "1")

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from plasim_jax import (
    PlasimConfig,
    global_mean,
    init_plasim,
    load_restart,
    plasim_cold_start_run,
    plasim_run,
    plasim_run_climatology,
    plasim_run_mean,
    plasim_step,
    plasim_step_with_diag,
    read_netcdf,
    save_restart,
)


def test_config_resolution_and_planet_defaults():
    c21_5 = PlasimConfig.from_resolution("T21", nlev=5)
    assert c21_5.ntspd == 32 and c21_5.nshallow == 0 and c21_5.tswr1 == 0.02

    c31 = PlasimConfig.from_resolution("T31", nlev=10)
    assert c31.ntspd == 40 and c31.nshallow == 1 and c31.tswr2 == 0.067

    c42 = PlasimConfig.from_resolution("T42", nlev=10)
    assert c42.ntspd == 48 and c42.nhdiff == 16 and c42.ndel == 4 and c42.gamma_ev == 0.007

    c_mars = PlasimConfig.mars("T21", nlev=10)
    assert c_mars.is_mars == 1 and c_mars.no3 == 0 and c_mars.ndivdamp == 100
    assert c_mars.n_days_per_year == 660 and c_mars.wsmax == 0.0 and c_mars.has_ocean is False
    assert c_mars.ntspd == 50 and c_mars.mpstep == 29
    assert PlasimConfig.mars("T21", nlev=10, mpstep=45).ntspd == 32

    c_tl = PlasimConfig.exoplanet("T21", nlev=10, tidally_locked=True, substellar_lon=180.0)
    assert c_tl.tidal_lock is True and c_tl.ndcycle == 1 and c_tl.obliq == 0.0 and c_tl.eccen == 0.0

    # Custom half-level sigma interfaces
    sigh_custom = (0.10, 0.25, 0.45, 0.70, 0.90, 1.0)
    c_sig = PlasimConfig.from_resolution("T21", nlev=6, sigh=sigh_custom)
    assert c_sig.neqsig == -1 and c_sig.sigh == sigh_custom


def test_t21_l10_standalone_vmap_restart_and_netcdf():
    consts, state0 = init_plasim("T21", nlev=10, kick=0, warmup=True)
    assert consts.cfg.nlat == 32 and consts.cfg.nlon == 64 and consts.cfg.nlev == 10
    s1, diag = plasim_step_with_diag(state0, consts)
    assert int(s1.nstep) == int(state0.nstep) + 1
    assert bool(jnp.all(jnp.isfinite(s1.st)))
    assert bool(jnp.all(jnp.isfinite(diag["dt"])))
    t_surf = float(jnp.mean(diag["dt"][-1]))
    assert 240.0 < t_surf < 320.0, f"Unexpected global mean surface T: {t_surf}"

    # Bit-for-bit restart continuity check: 8 unbroken steps == 4 + save/load + 4
    s_unbroken = plasim_run(s1, consts, 8)
    s_half = plasim_run(s1, consts, 4)
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "ckpt.npz"
        save_restart(ckpt, s_half, consts, metadata={"tag": "smoke"})
        c_res, s_res, meta = load_restart(ckpt, return_metadata=True)
        assert meta["tag"] == "smoke"
        s_cont = plasim_run(s_res, c_res, 4)
        assert int(s_cont.nstep) == int(s_unbroken.nstep)
        assert float(jnp.max(jnp.abs(s_cont.st - s_unbroken.st))) == 0.0
        assert float(jnp.max(jnp.abs(s_cont.oce_ysst - s_unbroken.oce_ysst))) == 0.0

        # Online monthly climatology accumulation + CF-1.8 NetCDF round-trip
        nc_path = Path(tmp) / "clim_1m.nc"
        s_1m, clim = plasim_run_climatology(
            state0, consts, n_months=1, annual_mean=False, netcdf_path=nc_path
        )
        assert int(s_1m.nstep) == int(state0.nstep) + 30 * 32
        assert clim.monthly["ts"].shape == (1, 32, 64)
        assert clim.monthly["ta"].shape == (1, 10, 32, 64)
        summary = clim.global_summary(np.asarray(consts.gwd))
        assert 250.0 < summary["ts"] < 310.0

        dims, gattrs, vars_nc = read_netcdf(nc_path)
        assert dims == {"time": 1, "lev": 10, "lat": 32, "lon": 64}
        assert gattrs["Conventions"] == "CF-1.8"
        assert gattrs["resolution"] == "T21"
        _, ts_nc, ts_attrs = vars_nc["ts"]
        assert ts_attrs["units"] == "K"
        assert np.allclose(ts_nc, clim.monthly["ts"].astype(np.float32), atol=1e-6)

    # Ensemble vmap over 4 parallel Earths
    ens0 = jax.tree.map(lambda x: jnp.broadcast_to(x, (4,) + x.shape).copy(), state0)
    ens1 = jax.jit(jax.vmap(lambda s: plasim_run(s, consts, 2)))(ens0)
    assert ens1.st.shape == (4, 10, 506)
    assert bool(jnp.all(jnp.isfinite(ens1.st)))


def test_diurnal_perpetual_custom_sigma_and_planets():
    # 1. Diurnal cycle (ndcycle=1) creates strong longitudinal SW asymmetry
    c_dc, s_dc = init_plasim("T21", nlev=10, ndcycle=1, kick=0, warmup=True)
    _, d_dc = plasim_step_with_diag(s_dc, c_dc)
    sw_toa = np.asarray(d_dc["dswfl"][0]).reshape((32, 64))
    assert float(np.max(sw_toa) - np.min(sw_toa)) > 500.0  # day vs night hemisphere
    assert float(np.sum(sw_toa == 0.0)) > 500             # night hemisphere present

    # 2. Perpetual equinox (nperpetual=80)
    c_perp, s_perp = init_plasim("T21", nlev=10, nperpetual=80, kick=0, warmup=True)
    s_perp2 = plasim_run(s_perp, c_perp, 4)
    assert bool(jnp.all(jnp.isfinite(s_perp2.st)))

    # 3. Custom non-uniform sigma levels (neqsig=-1)
    sigh_custom = (0.08, 0.20, 0.38, 0.60, 0.82, 1.0)
    c_sig, s_sig = init_plasim("T21", nlev=6, sigh=sigh_custom, kick=0, warmup=True)
    s_sig2 = plasim_run(s_sig, c_sig, 4)
    assert bool(jnp.all(jnp.isfinite(s_sig2.st)))

    # 4. Mars preset (T21_mars topography, dry land, no ozone, ndivdamp=100)
    c_mars, s_mars_raw = init_plasim("T21", nlev=10, planet="mars", kick=0, warmup=False)
    s_mars = plasim_cold_start_run(s_mars_raw, c_mars, n_steps=16)
    s_mars_chk, d_mars = plasim_step_with_diag(s_mars, c_mars)
    assert bool(jnp.all(jnp.isfinite(s_mars_chk.st)))
    assert 100.0 < float(np.mean(d_mars["dp"])) < 2000.0  # ~636 Pa mean Martian Ps

    # 5. Tidally locked exoplanet (10-day synchronous rotator, permanent dayside at lon=180 deg)
    c_tl, s_tl = init_plasim(
        "T21", nlev=10, planet="tidally_locked", substellar_lon=180.0,
        rotation_period_days=10.0, gsol0=1200.0, kick=0, warmup=True,
    )
    s_tl1, d_tl1 = plasim_step_with_diag(s_tl, c_tl)
    s_tl8, d_tl8 = plasim_step_with_diag(plasim_run(s_tl1, c_tl, 8), c_tl)
    assert bool(jnp.all(jnp.isfinite(s_tl8.st)))
    sw1 = np.asarray(d_tl1["dswfl"][0]).reshape((32, 64))
    sw8 = np.asarray(d_tl8["dswfl"][0]).reshape((32, 64))
    # Substellar peak remains stationary at lon=180 deg (index 32) across steps
    assert int(np.argmax(sw1[16])) == 32 and int(np.argmax(sw8[16])) == 32


def test_multiresolution_and_aquaplanet():
    cases = [
        dict(resolution="T21", nlev=5, kick=0),
        dict(resolution="T31", nlev=10, kick=0),
        dict(resolution="T42", nlev=10, kick=0),
        dict(resolution="T21", nlev=20, kick=0),
        dict(resolution="T63", nlev=10, naqua=1, kick=0),
    ]
    for kw in cases:
        consts, state_raw = init_plasim(warmup=False, **kw)
        s1 = plasim_cold_start_run(state_raw, consts, n_steps=2)
        assert int(s1.nstep) == int(state_raw.nstep) + 2
        assert bool(jnp.all(jnp.isfinite(s1.st)))
        assert bool(jnp.all(jnp.isfinite(s1.oce_ysst)))
        s2, diag = plasim_step_with_diag(s1, consts)
        assert bool(jnp.all(jnp.isfinite(diag["dt"])))
        assert bool(jnp.all(jnp.isfinite(s2.sp)))


def test_ocean_ice_forcing_modes():
    # 1. Prescribed AMIP SST & sea ice + perpetual ocean/ice + snow/skintemp toggles
    c_amip, s_amip = init_plasim(
        "T21", nlev=10, kick=0, nocean=0, nice=0,
        nperpetual_ocean=80, nperpetual_ice=80, warmup=True,
    )
    s_amip2 = plasim_run(s_amip, c_amip, 4)
    assert bool(jnp.all(jnp.isfinite(s_amip2.oce_ysst)))
    assert bool(jnp.all(jnp.isfinite(s_amip2.ice_xiced)))

    c_ns, s_ns = init_plasim("T21", nlev=10, kick=0, nsnow=0, ntskin=0, warmup=True)
    s_ns2 = plasim_run(s_ns, c_ns, 2)
    assert float(jnp.max(jnp.abs(s_ns2.ice_xsnow))) == 0.0

    # 2. Multi-layer deep ocean (3L) + hdiffo + Newtonian restoring + lossless restart
    c_oce, s_oce = init_plasim(
        "T21", nlev=10, kick=0,
        nlev_oce=3, dlayer=(50.0, 100.0, 200.0),
        vdiffkl=(1.0e-4, 1.0e-4, 1.0e-4),
        nhdiff_ocean=1, hdiffk=(1.0e3, 1.0e3, 1.0e3),
        nfluko_ocean=2, taunc_ocean=30.0,
        nfluko_ice=2, taunc_ice=30.0,
        warmup=True,
    )
    assert s_oce.oce_deep_t is not None and s_oce.oce_deep_t.shape == (3, 2048)
    s_full = plasim_run(s_oce, c_oce, 6)
    s_mid = plasim_run(s_oce, c_oce, 3)
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = save_restart(Path(tmp) / "oce3.npz", s_mid, c_oce)
        c_r, s_r = load_restart(ckpt)
        s_cont = plasim_run(s_r, c_r, 3)
        assert float(jnp.max(jnp.abs(s_cont.oce_deep_t - s_full.oce_deep_t))) == 0.0
        assert float(jnp.max(jnp.abs(s_cont.st - s_full.st))) == 0.0

    # 3. Prescribed custom Q-flux arrays (nfluko=1)
    yfsst_custom = np.full((14, 2048), 5.0, dtype=np.float64)
    c_qf, s_qf = init_plasim(
        "T21", nlev=10, kick=0, nfluko_ocean=1, yfsst=yfsst_custom, warmup=True,
    )
    s_qf2 = plasim_run(s_qf, c_qf, 2)
    assert bool(jnp.all(jnp.isfinite(s_qf2.oce_ysst)))


def test_simba_vegetation_and_tpcore_tracers():
    # 1. SIMBA diagnostic (nveg=1) and interactive (nveg=2) + lossless restart
    c_v1, s_v1 = init_plasim("T21", nlev=10, kick=0, nveg=1, warmup=True)
    s_v1_end = plasim_run(s_v1, c_v1, 4)
    assert s_v1_end.veg_state is not None
    assert float(jnp.max(s_v1_end.veg_state.dcveg)) > 0.0

    c_v2, s_v2 = init_plasim("T21", nlev=10, kick=0, nveg=2, warmup=True)
    s_v2_full = plasim_run(s_v2, c_v2, 6)
    s_v2_mid = plasim_run(s_v2, c_v2, 3)
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = save_restart(Path(tmp) / "simba2.npz", s_v2_mid, c_v2)
        c_r, s_r = load_restart(ckpt)
        s_v2_cont = plasim_run(s_r, c_r, 3)
        assert float(jnp.max(jnp.abs(s_v2_cont.veg_state.dcveg - s_v2_full.veg_state.dcveg))) == 0.0
        assert float(jnp.max(jnp.abs(s_v2_cont.st - s_v2_full.st))) == 0.0

    # 2. TPCORE FFSL grid-point moisture + multi-tracer (ntrace=3, MFCT + fill) + restart
    lat = np.linspace(-1.0, 1.0, 32)[None, :, None]
    lon = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)[None, None, :]
    init_tr = np.zeros((3, 10, 32, 64), dtype=np.float64)
    init_tr[1] = 1.0  # constant field preserved by ffsl_cnst=1
    init_tr[2] = np.maximum(0.0, np.cos(lon) * (1.0 - lat * lat))
    c_tr, s_tr = init_plasim(
        "T21", nlev=10, kick=0,
        nsela=1, nqspec=0, ntrace=3, ffsl_mfct=True, ffsl_fill=True,
        initial_tracers=init_tr, warmup=True,
    )
    s_tr_full = plasim_run(s_tr, c_tr, 6)
    tr_fin = np.asarray(s_tr_full.tracer_state.dtrace)
    assert np.all(np.isfinite(tr_fin))
    assert float(np.max(np.abs(tr_fin[1] - 1.0))) < 1e-12
    assert float(np.min(tr_fin[2])) >= -1e-15

    s_tr_mid = plasim_run(s_tr, c_tr, 3)
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = save_restart(Path(tmp) / "tpcore.npz", s_tr_mid, c_tr)
        c_r, s_r = load_restart(ckpt)
        s_tr_cont = plasim_run(s_r, c_r, 3)
        assert float(jnp.max(jnp.abs(s_tr_cont.tracer_state.dtrace - s_tr_full.tracer_state.dtrace))) == 0.0
        assert float(jnp.max(jnp.abs(s_tr_cont.tracer_state.dq_atm - s_tr_full.tracer_state.dq_atm))) == 0.0


def test_lsg_3d_ocean_coupling():
    # 1. Coupled LSG 3D ocean (nlsg=1, flux coupling) across 1 full LSG coupling step + restart
    cfg1 = PlasimConfig.earth_lsg(kick=0, nlsg=1, naomod=32)
    c1, s1 = init_plasim(config=cfg1, warmup=True)
    s1_fin = plasim_run(s1, c1, 32)
    assert s1_fin.lsg_state is not None
    assert int(s1_fin.lsg_state.nt) == 1
    assert float(jnp.max(jnp.abs(s1_fin.lsg_state.yfldo))) > 1.0
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree_util.tree_leaves(s1_fin))

    # Bit-for-bit restart across LSG accumulator state
    s_full = plasim_run(s1, c1, 6)
    s_mid = plasim_run(s1, c1, 3)
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = save_restart(Path(tmp) / "lsg.npz", s_mid, c1)
        c_r, s_r = load_restart(ckpt)
        s_cont = plasim_run(s_r, c_r, 3)
        assert float(jnp.max(jnp.abs(s_cont.lsg_state.t - s_full.lsg_state.t))) == 0.0
        assert float(jnp.max(jnp.abs(s_cont.lsg_state.acc_taux - s_full.lsg_state.acc_taux))) == 0.0
        assert float(jnp.max(jnp.abs(s_cont.st - s_full.st))) == 0.0

    # 2. Direct heat-flux / SST coupling (nlsg=2)
    cfg2 = PlasimConfig.earth_lsg(kick=0, nlsg=2, naomod=32)
    c2, s2 = init_plasim(config=cfg2, warmup=True)
    s2_fin = plasim_run(s2, c2, 32)
    assert int(s2_fin.lsg_state.nt) == 1
    assert float(jnp.max(jnp.abs(s2_fin.lsg_state.yfldo))) == 0.0
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree_util.tree_leaves(s2_fin))


if __name__ == "__main__":
    for _fn in (
        test_config_resolution_and_planet_defaults,
        test_t21_l10_standalone_vmap_restart_and_netcdf,
        test_diurnal_perpetual_custom_sigma_and_planets,
        test_multiresolution_and_aquaplanet,
        test_ocean_ice_forcing_modes,
        test_simba_vegetation_and_tpcore_tracers,
        test_lsg_3d_ocean_coupling,
    ):
        _fn()
        print(f"  [PASS] {_fn.__name__}", flush=True)
    print("ALL PORTABLE STANDALONE TESTS PASSED!")
