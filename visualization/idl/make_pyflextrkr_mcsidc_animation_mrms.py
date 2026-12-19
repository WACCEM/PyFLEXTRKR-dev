#!/usr/bin/env python
r"""
Animation of the PyFLEXTRKR MCS-IDC tracking (Tb + 3D radar, track_idc: True, stats_format: rows) in the style of the IDL FLEXTRKR
animation: the same code draws both, so that the two can be stacked frame by frame (stack_mcsidc_animations.py).

Run it from any folder, on a compute node, with MCS_IDC_RUN set to the root_path of the PyFLEXTRKR run and MCS_IDC_PERIOD to its
period (the name of the folder in mcstracking/):
    MCS_IDC_RUN=/path/to/run MCS_IDC_PERIOD=20210101.0000_20220101.0000 python make_pyflextrkr_mcsidc_animation_mrms.py \
        --set start_date=2021-07-01T00 --set end_date=2021-07-31T23 --set fig_root=/path/to/figures
The parameters are those of DEFAULTS in idl_mcsidc_animation.py; the style is that of make_idl_mcsidc_animation_mrms.py.
"""
import os
from idl_mcsidc_animation import main
# The style of the IDL animation: projection, colors, legend, video quality
from make_idl_mcsidc_animation_mrms import *

_run, _period = os.environ.get("MCS_IDC_RUN", "/path/to/run"), os.environ.get("MCS_IDC_PERIOD", "PERIOD")
start_date = "2021-07-01T00"
end_date = "2021-07-03T23"
# The PyFLEXTRKR files: pixel-level files, and the row tables of the final statistics
pixel_path = f"{_run}/mcstracking/{_period}"
trackstats_file = f"{_run}/stats/mcs_tracks_final_{_period}.rows"
time_format = "yyyymodd_hhmmss"
var2_varname = "reflectivity_lowlevel"      # 2 km, as the variable reflectivity of the IDL files
title_prefix = "US MCS-IDC (PyFLEXTRKR, MRMS)"
fig_basename = "pyflextrkr_mcsidc_"
fig_root = os.path.join(os.environ.get("SCRATCH", "."), "mcs_idc_mrms_pyflextrkr")

# The Dask workers import this file: the work is under __main__
if __name__ == "__main__":
    main(globals(), description=__doc__)
