"""
Tests of the positions of the precipitation features (PF) and convective cores written by matchtbpf_func and matchtbradar_func:
the position of the maximum rain rate of every PF, centroids at the edge of the domain, cores without a weighted centroid, and
a periodic boundary in one direction only. One synthetic cloudid file per test; no real data is needed.
"""
import numpy as np
import pytest
import xarray as xr

from pyflextrkr import matchtbpf_func, matchtbradar_func

NY, NX = 40, 50
LAT, LON = np.linspace(30.0, 34.0, NY), np.linspace(-100.0, -95.0, NX)
MATCH = {"tb_pf": matchtbpf_func.matchtbpf_singlefile, "tb_pf_radar3d": matchtbradar_func.matchtbpf_singlefile}


def run(path, kind, cloud, rain, core=None, reflectivity=50.0, **overrides):
    """
    Write a cloudid file with one cloud and run the matching function on it.

    Args:
        path: pathlib.Path
            Folder for the file.
        kind: string
            'tb_pf' (matchtbpf_func) or 'tb_pf_radar3d' (matchtbradar_func).
        cloud: bool array [NY, NX]
            Pixels of the cloud.
        rain: float array [NY, NX]
            Rain rate [mm/h].
        core: bool array [NY, NX] (default: None)
            Pixels of convective cores.
        reflectivity: float (default: 50)
            Reflectivity in the cores [dBZ].
        **overrides:
            Config keys to change.

    Returns:
        stats: dictionary of arrays [1 cloud, PF or core]
    """
    core = np.zeros((NY, NX), dtype=bool) if core is None else core
    lon2d, lat2d = np.meshgrid(LON, LAT)
    fields = {"feature_number": cloud.astype(np.int32), "precipitation": rain.astype(np.float32),
              "reflectivity_comp": np.where(core, reflectivity, 20.0).astype(np.float32),
              "sl3d": np.where(core, 2, np.where(rain > 0, 3, 0)).astype(np.float32)}
    fields.update({f"echotop{level}": np.where(rain > 0, 8.0, np.nan).astype(np.float32) for level in (10, 20, 30, 40, 45, 50)})
    ds = xr.Dataset({name: (("time", "lat", "lon"), values[None]) for name, values in fields.items()})
    ds["longitude"], ds["latitude"], ds["base_time"] = (("lat", "lon"), lon2d), (("lat", "lon"), lat2d), (("time",), np.array([1.6e9]))
    filename = str(path / "cloudid_20200101_000000.nc")
    ds.to_netcdf(filename)
    config = {"feature_varname": "feature_number", "pf_rr_thres": 2.0, "pf_link_area_thresh": 300.0, "heavy_rainrate_thresh": 10.0,
              "pixel_radius": 10.0, "area_method": "fixed", "pbc_direction": "none", "nmaxpf": 3, "mcs_core_min_area": 0, "fillval": -9999,
              "landmask_filename": "", "landfrac_thresh": [0, 90]}
    config.update(overrides)
    none = np.zeros((1, 5), dtype=int)
    return MATCH[kind](filename, np.array([1]), none, none, config)[0]


@pytest.mark.parametrize("kind", list(MATCH))
def test_every_pf_has_the_position_of_its_own_maximum_rain_rate(tmp_path, kind):
    """Three PFs in one cloud, the heaviest rain in the smallest: pf_lon/lat_maxrainrate is inside each PF."""
    cloud, rain = np.zeros((NY, NX), dtype=bool), np.zeros((NY, NX))
    cloud[2:38, 2:48] = True
    # Largest to smallest PF, each with a maximum of its own (row, column, rain rate)
    rain[4:20, 4:24], rain[24:36, 6:20], rain[24:34, 34:44] = 5.0, 5.0, 5.0
    peaks = [(7, 21, 20.0), (33, 8, 12.0), (30, 40, 60.0)]
    for y, x, value in peaks:
        rain[y, x] = value
    stats = run(tmp_path, kind, cloud, rain)
    np.testing.assert_allclose(stats["pf_maxrainrate"][0], [v for _, _, v in peaks])
    np.testing.assert_allclose(stats["pf_lat_maxrainrate"][0], [LAT[y] for y, _, _ in peaks])
    np.testing.assert_allclose(stats["pf_lon_maxrainrate"][0], [LON[x] for _, x, _ in peaks])


@pytest.mark.parametrize("kind", list(MATCH))
def test_a_centroid_in_the_first_row_or_column_is_stored(tmp_path, kind):
    """A PF that is one row at the southern edge, and one that is one column at the western edge."""
    for name, box in (("row", (slice(0, 1), slice(10, 21))), ("column", (slice(10, 21), slice(0, 1)))):
        folder = tmp_path / name
        folder.mkdir()
        cloud, rain = np.zeros((NY, NX), dtype=bool), np.zeros((NY, NX))
        cloud[0:30, 0:30] = True
        rain[box] = 5.0
        stats = run(folder, kind, cloud, rain, core=rain > 0)
        lat, lon = (LAT[0], LON[15]) if name == "row" else (LAT[15], LON[0])
        # Loop over the PF and (radar) the core: centroid and weighted centroid
        for prefix in ("pf_",) + (("pf_core",) if kind == "tb_pf_radar3d" else ()):
            for suffix in ("centroid", "weightedcentroid"):
                np.testing.assert_allclose([stats[f"{prefix}lat_{suffix}"][0, 0], stats[f"{prefix}lon_{suffix}"][0, 0]], [lat, lon])


def test_a_core_without_reflectivity_has_no_weighted_centroid(tmp_path):
    """The weights are all 0: the weighted centroid is missing (it was a pixel next to the box of the cloud)."""
    cloud, rain, core = np.zeros((NY, NX), dtype=bool), np.zeros((NY, NX)), np.zeros((NY, NX), dtype=bool)
    cloud[10:30, 10:40], rain[12:28, 12:38], core[15:19, 20:24] = True, 5.0, True
    stats = run(tmp_path, "tb_pf_radar3d", cloud, rain, core, reflectivity=0.0)
    assert np.isnan([stats["pf_corelat_weightedcentroid"][0, 0], stats["pf_corelon_weightedcentroid"][0, 0]]).all()
    np.testing.assert_allclose(stats["pf_corelat_centroid"][0, 0], LAT[16:18].mean(), atol=0.06)


@pytest.mark.parametrize("kind", list(MATCH))
def test_the_domain_is_rolled_only_in_a_periodic_direction(tmp_path, kind):
    """A cloud in two parts at the southern and northern edges: with pbc_direction x it is as without a periodic boundary."""
    cloud, rain = np.zeros((NY, NX), dtype=bool), np.zeros((NY, NX))
    cloud[:8, 10:30], cloud[-6:, 10:30] = True, True
    rain[:6, 12:28], rain[-5:, 12:28] = 5.0, 6.0
    want, got, rolled = (run(tmp_path, kind, cloud, rain, core=rain > 0, pbc_direction=pbc) for pbc in ("none", "x", "y"))
    for name in want:
        np.testing.assert_array_equal(np.asarray(got[name]), np.asarray(want[name]), err_msg=name)
    # With a periodic y direction the two parts are one PF
    assert want["pf_npf"][0] == 2 and rolled["pf_npf"][0] == 1
