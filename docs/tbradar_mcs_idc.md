# MCS and isolated deep convection from Tb + 3D radar

PyFLEXTRKR tracks mesoscale convective systems (MCS) and isolated deep convection (IDC) together from infrared brightness temperature (Tb), 3D radar reflectivity and hourly precipitation. The method follows the US MCS-IDC data of [Li et al. (2021)](https://doi.org/10.5194/essd-13-827-2021), which were made with the IDL version of FLEXTRKR.

```bash
python runscripts/run_mcs_tbpf_unified.py config.yml     # start from config/config_mcs_idc_mrms_example.yml
```

## Steps

| Step | What it does for MCS + IDC |
|---|---|
| `idfeature` | Reads the input, classifies the radar echo (SL3D), finds the cold cloud shields (CCS), and links clouds that share a radar precipitation feature (PF) |
| `tracksingle`, `gettracks`, `trackstats` | Links the CCS in time. `remove_shorttracks: 0` and `duration_range: [1, ...]` keep the short tracks, which are the IDC |
| `identifymcs` | Finds MCS candidates from the CCS area and duration, folds short tracks that merge with or split from them, and keeps the other tracks as IDC candidates |
| `matchpf` | PF and convective core statistics under every CCS |
| `robustmcs` | Radar test of the MCS (`robustmcs_definition: radar`) and of the IDC |
| `mapfeature`, `speed` | Pixel-level files with the track numbers and `track_type` (1 MCS, 2 IDC), and the movement |
| `monthly_stats` | Monthly maps (`stats/monthly/mcs_statsmap_YYYYMM.nc`) |

`track_idc: True` needs `stats_format: rows` (a dense `[tracks, times]` file of 100,000 tracks would be mostly empty).

## Definitions

- **MCS**: the CCS is larger than `mcs_tb_area_thresh` for at least `mcs_tb_duration_thresh` hours, and the largest PF has a major axis of at least `mcs_pf_majoraxis_thresh` with convective 45-dBZ echo for more than `mcs_pf_durationthresh` hours.
- **IDC**: any other track that has a convective core and a PF at the same time for `idc_pf_durationthresh` hours. The default is one pixel for one time step on any grid; `idc_tb_area_thresh`, `idc_core_area_thresh` and `idc_pf_area_thresh` raise it.

| Track variable | Meaning |
|---|---|
| `track_type` | 1 MCS, 2 IDC |
| `idc_source` | 0 MCS, 1 IDC from its Tb, 2 large and long-lived in Tb but failed the radar test of the MCS. Leave out 2 to keep only small or short storms |

## Input

All the variables must be on the same grid. They can be in one file per time, or in separate files:

- **One combined file**: set `clouddata_path`, `databasename`, `time_format` and the variable names.
- **Separate files**: the main file has the Tb and the coordinates; every other set of files is an entry of `input_sources` with its path, `strftime` file name pattern, variables and new names. The example config has both.

| Key | Use |
|---|---|
| `input_convert` | Factor for a variable or coordinate, e.g. heights from m to km |
| `input_fill_missing` | `True`: a precipitation, melting level or additional variable that a file lacks is missing data at that time. Every case is logged and recorded in the attribute `missing_sources`. A name that is in none of the files stops the run |
| `pass_varname` | Additional 2D variables that are copied to the pixel-level files, `{input name: output name}` |

## SL3D classification

All the thresholds are config keys; `sl3d_params` in [`sl3d_func.py`](../pyflextrkr/sl3d_func.py) lists them with their defaults. What matters for a new data set:

- **Grid spacing**: `background_Box` is in km. With `area_method: latlon` the box in pixels follows the grid spacing at every latitude.
- **Vertical levels**: column fractions are weighted by the layer thickness and gradients are per km, so levels can be uneven. `sl3d_heights` selects levels.
- **No echo**: list the flag values in `reflectivity_noecho_values` (-99 in MRMS). They are missing data, not a reflectivity.
- **Weak echo**: a radar that reports echo far below 0 dBZ gets many weak "convective" pixels from the peakedness test. `sl3d_min_reflectivity` leaves out weaker echo in the classification only. The MRMS example uses 0 dBZ: on 1-3 July 2021 this halves the convective pixels (63 % of them have rain > 1 mm/h instead of 32 %), and changes the convective share of the rain from 30.9 to 29.5 % and no MCS.
- **High terrain**: `dbz_lowlevel_fill_height` fills the low-level reflectivity from the next level up where the radar does not observe the level.

Two changes affect existing configs. The background of the peakedness test is now the median of the valid pixels (`sl3d_background_method: nanmedian`), because `scipy.ndimage.median_filter` is undefined with missing data. The box now uses the local grid spacing (`sl3d_window: local`). `scipy` and `uniform` give the old behavior.

## Missing Tb

Missing Tb pixels get the median of the valid pixels in a `medfiltsize` window. The earlier code used `scipy.signal.medfilt2d`, which is undefined with missing data: about a quarter of the missing pixels of the MergedIR data stayed missing, and filled pixels could be several K off. This affects every Tb-based tracking, not only MCS-IDC.

## Monthly maps

`run_monthly_stats: True` writes one file per month, with `mcs_` and `idc_` versions of rain amount and hours (total, convective, stratiform), CCS and PF hours, swath counts, lifetime, speed, CCS and PF statistics.

- **Swath count** (`number_ccs`, `number_pf`): a track counts once at a pixel, however long it stays.
- **Speed**: the mean over the hours that have a speed (`speed_count`), total, eastward and northward. The earlier scripts divided by all PF hours, which made the mean too small.
- **Months**: hours and amounts are those inside the calendar month. A track that lives in two months is counted in both.

## Differences from the IDL version

| Topic | IDL | PyFLEXTRKR |
|---|---|---|
| Pixel area | 16 km² everywhere | True area, 10.5-14.8 km² on the MergedIR grid (`area_method: fixed` for a constant) |
| CCS duration of an MCS | More than 6 h, i.e. 7 hourly times | At least `mcs_tb_duration_thresh`; use 7 for the IDL rule |
| PF of the radar test | Rain area is widened before labeling, so scattered rain becomes one long PF | Not widened |
| No echo (-99) in SL3D | Used as a reflectivity, which changes the convective class near echo edges (2.2 times as many convective pixels on 1-3 July 2021) | Missing data. `sl3d_noecho_as_value: True` reproduces IDL for comparisons |
| Short tracks that merge or split | Folded into MCS, and into IDC; the part of a fragment that does not overlap in time stays a separate track | Folded into MCS. Folding into IDC is an option (`idc_tb_merge_duration`, `idc_tb_split_duration`) |
| Movement | Displacement of the CCS centroid | Cross-correlation of the reflectivity masks, not for features smaller than `min_size_thresh_for_speed` pixels |
| PF hours in the monthly maps | Rain > 0 | Rain > `pcp_thresh` |

## Compare with the IDL data

[`visualization/idl`](../visualization/README.md) draws both data sets with the same code. `make_pyflextrkr_mcsidc_animation_mrms.py` and `make_idl_mcsidc_animation_mrms.py` make the frames, and `stack_mcsidc_animations.py` puts them on top of each other and writes one mp4 per month.
