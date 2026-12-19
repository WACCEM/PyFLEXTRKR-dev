"""Tests of the MCS / IDC identification (row tables, definition radar) and of the monthly maps with small synthetic data."""
import numpy as np
import pytest
import xarray as xr

from pyflextrkr.identifymcs_tb_rows import idc_candidates, tb_fragment_links
from pyflextrkr.monthly_stats_driver import accumulate_files, add_results, swath_maps
from pyflextrkr.robustmcs_rows import idc_periods, radar_mcs_periods

TYPES = {1: "mcs", 2: "idc"}


def test_idc_candidates():
    """A cloud of any size for one time step is a candidate; MCS, their fragments and tracks without a cloud are not."""
    ccs = np.array([10.0, 0, 0, 5, 5, np.nan, 100, 100])
    offsets = np.array([0, 2, 3, 5, 6, 8, 8])
    excluded = np.array([False, False, False, False, True, False])
    np.testing.assert_array_equal(idc_candidates(ccs, offsets, 1.0, 0, 1, excluded), [True, False, True, False, False, False])
    # Larger than 6 km^2, and for two hours
    np.testing.assert_array_equal(idc_candidates(ccs, offsets, 1.0, 6, 1, excluded), [True, False, False, False, False, False])
    np.testing.assert_array_equal(idc_candidates(ccs, offsets, 1.0, 0, 2, excluded), [False, False, True, False, False, False])


def test_fragment_links():
    """Only short tracks that link to an MCS are fragments."""
    link, life = np.array([np.nan, 1, 1, 2, np.nan]), np.array([10.0, 3, 8, 2, 5])
    tracks, roots = tb_fragment_links(link, life, 6, np.array([True, False, False, False, False]))
    assert tracks.tolist() == [1] and roots.tolist() == [0]


def test_radar_mcs_periods():
    """Longer than 5 h in total, periods split at gaps of more than one time step."""
    params = dict(mcs_pf_majoraxis_thresh=100, mcs_pf_durationthresh=5, mcs_pf_gap=1)
    axis = np.array([50, 120, 120, 120, 120, 120, 120, 30], dtype=float)
    echo = np.ones(8)
    np.testing.assert_array_equal(radar_mcs_periods(axis, echo, 1.0, params), axis > 100)
    # Five hours are not longer than five hours; without 45-dBZ echo there is no MCS
    assert not radar_mcs_periods(axis[:6], echo[:6], 1.0, params).any()
    assert not radar_mcs_periods(axis, echo * 0, 1.0, params).any()
    # Two periods of 3 h: long enough in total, but neither is one MCS period
    assert not radar_mcs_periods(np.array([120, 120, 120, 0, 0, 120, 120, 120.0]), echo, 1.0, params).any()


def test_idc_periods():
    """A core and a PF must exist at the same time."""
    core, pf = np.array([16, np.nan, 16, 16.0]), np.array([np.nan, 32, 32, 32.0])
    params = dict(idc_core_area_thresh=0, idc_pf_area_thresh=0, idc_pf_durationthresh=1)
    status, is_idc = idc_periods(core, pf, np.array([0, 2, 4]), 1.0, params)
    assert is_idc.tolist() == [False, True] and status.tolist() == [False, False, True, True]


@pytest.fixture
def pixel_files(tmp_path):
    """Three hours with random patches of 4 tracks (2 MCS, 2 IDC), and the statistics of the tracks at every hour."""
    rng = np.random.default_rng(0)
    files, stats, fields = [], [], []
    # Loop over the hours
    for i in range(3):
        cloud = rng.integers(0, 5, (6, 8)).astype(np.int32)
        pf = np.where(rng.random(cloud.shape) < 0.5, cloud, 0)
        rain = np.where(rng.random(cloud.shape) < 0.2, np.nan, rng.uniform(0, 5, cloud.shape)).astype(np.float32)
        tb = rng.uniform(200, 260, cloud.shape).astype(np.float32)
        sl3d = rng.integers(0, 6, cloud.shape).astype(np.int16)
        dims = ("time", "lat", "lon")
        f = str(tmp_path / f"p{i}.nc")
        xr.Dataset({k: (dims, v[None]) for k, v in dict(cloudtracknumber=cloud, pcptracknumber=pf, precipitation=rain, tb=tb, sl3d=sl3d).items()}
                   ).to_netcdf(f)
        # Track 3 (0-based) has no statistics in the second hour, and track 0 no speed in the first
        tracks = np.array([2, 0, 1] if i == 1 else [0, 1, 2, 3])
        speed = np.where((tracks == 0) & (i == 0), np.nan, tracks + 10.0 * i)
        stats.append(dict(track=tracks, ccs_area=tracks * 100.0 + i, speed=speed, uspeed=speed, vspeed=-speed, mcsstage=tracks == 1,
                          started=np.where(i == 0, 1.0, np.nan) * np.ones(len(tracks)), genesis=np.where((tracks == 1) & (i == 1), 1.0, np.nan)))
        files.append(f)
        fields.append((cloud, pf, np.nan_to_num(rain), tb, sl3d))
    return files, stats, [np.stack(v) for v in zip(*fields)]


def test_monthly_accumulation(pixel_files):
    """The maps are those of a loop over tracks and hours, and do not depend on the division into tasks."""
    files, stats, (cloud, pf, rain, tb, sl3d) = pixel_files
    kind, life = np.array([1, 1, 2, 2]), np.array([8.0, 10.0, 1.0, 3.0])
    maps, swaths = accumulate_files(files, stats, kind, TYPES, 1.0)
    split, split_swaths = add_results(accumulate_files(files[:2], stats[:2], kind, TYPES, 1.0), accumulate_files(files[2:], stats[2:], kind, TYPES, 1.0))
    for k in maps:
        np.testing.assert_allclose(split[k], maps[k], rtol=1e-5)
    for k in swaths:
        np.testing.assert_array_equal(split_swaths[k], swaths[k])
    ccs = swath_maps(swaths["ccs"], (6, 8), kind, life, TYPES, (50, 90))
    # Loop over the types: brute force with the 3D fields
    for code, name in TYPES.items():
        members = np.flatnonzero(kind == code) + 1
        mine = np.isin(cloud, members)
        wet = mine & (rain > 1)
        np.testing.assert_array_equal(maps[f"{name}_cloud_count"], mine.sum(0))
        np.testing.assert_allclose(maps[f"{name}_precipitation"], np.where(wet, rain, 0).sum(0), rtol=1e-5)
        np.testing.assert_allclose(maps[f"{name}_conv_precipitation"], np.where(wet & np.isin(sl3d, (1, 2)), rain, 0).sum(0), rtol=1e-5)
        np.testing.assert_allclose(maps[f"{name}_tb_sum"], np.where(mine, tb, 0).sum(0), rtol=1e-5)
        speed_sum, speed_n, area, genesis = (np.zeros((6, 8)) for _ in range(4))
        for i, s in enumerate(stats):
            for j, t in enumerate(s["track"]):
                if t + 1 in members:
                    here = cloud[i] == t + 1
                    area += here * s["ccs_area"][j]
                    genesis += here * np.nan_to_num(s["genesis"][j])
                    if np.isfinite(s["speed"][j]):
                        speed_sum += (pf[i] == t + 1) * s["speed"][j]
                        speed_n += pf[i] == t + 1
        np.testing.assert_allclose(maps[f"{name}_ccs_area_sum"], area, rtol=1e-5)
        np.testing.assert_allclose(maps[f"{name}_speed_sum"], speed_sum, rtol=1e-5)
        np.testing.assert_array_equal(maps[f"{name}_speed_count"], speed_n)
        if code == 1:
            np.testing.assert_array_equal(maps["mcs_genesis_ccs"], genesis)
        # Swaths: every track counts once at a pixel, with its lifetime
        passed = np.stack([(cloud == t).any(0) for t in members])
        np.testing.assert_array_equal(ccs[name]["number"], passed.sum(0))
        for y, x in np.ndindex(6, 8):
            lives = life[members - 1][passed[:, y, x]]
            if len(lives):
                assert ccs[name]["lifetime_mean"][y, x] == pytest.approx(lives.mean())
                np.testing.assert_allclose(ccs[name]["lifetime_pct"][:, y, x], np.percentile(lives, (50, 90)), rtol=1e-6)
            else:
                assert np.isnan(ccs[name]["lifetime_mean"][y, x])
