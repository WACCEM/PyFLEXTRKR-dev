#!/usr/bin/env python
"""
Generate (and submit) the jobs of the CONUS MCS-IDC tracking for many years: one job on one node for every year of a radar data set.

The parameters are those of config_mcs_idc_mrms_example.yml (the recommended settings, docs/tbradar_mcs_idc.md). Only the input is different:
the variables come from separate files on the MergedIR grid (input_sources), and the radar data set is one of SOURCES:

  gridrad_v3   GridRad v3.1 (from 2002), all months, east of 115 W
  gridrad_v4   GridRad v4, April to August, CONUS
  mrms         MRMS, all months, CONUS

The output of every data set and year has its own folder: <root>/<source>/<year>/. A period ends at 23:00 of its last day, so two years share no hour
and no file of the next (maybe absent) month is needed. Tracks that cross the new year are cut there.

NOTHING IS SUBMITTED WITHOUT --submit: the files are written and the jobs are listed.

    python generate_mcs_idc_year_jobs.py --sources gridrad_v3 --years 2004-2017 --root /pscratch/.../prod --account <account> [--submit]
    python generate_mcs_idc_year_jobs.py --sources mrms --period 20210701.0000 20210703.2300 --root /pscratch/.../test --account <account>

Author: Zhe Feng | zhe.feng@pnnl.gov
"""
import argparse
import calendar
import os
import subprocess
import sys

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLE = os.path.join(REPO, "config", "config_mcs_idc_mrms_example.yml")

# The radar data sets: folder and file name of the radar files, and the first and last month of a year with data
SOURCES = {
    "gridrad_v3": {"folder": "Gridradv3.1", "filename_format": "nexrad_3d_v3_1_%Y%m%dT%H%M%SZ.nc", "months": (1, 12)},
    "gridrad_v4": {"folder": "Gridradv4.2", "filename_format": "nexrad_3d_v4_2_%Y%m%dT%H%M%SZ.nc", "months": (4, 8)},
    "mrms": {"folder": "MRMS_radar", "filename_format": "MRMS_3d_%Y%m%dT%H%M%SZ.nc", "months": (1, 12)},
}

JOB = """#!/bin/bash
#SBATCH --account={account}
#SBATCH --job-name={name}
#SBATCH --qos={qos}
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time={wallclock}
#SBATCH --output={log}
# MCS and IDC tracking of one year of one radar data set, all the steps (written by config/generate_mcs_idc_year_jobs.py)
export PYTHONPATH={repo} HDF5_USE_FILE_LOCKING=FALSE OMP_NUM_THREADS=1
ulimit -n 32000     # every Dask worker keeps about 11 files open
# The local Dask scheduler does not answer for about a minute while the results of a year are collected (the default limit is 30 s)
export DASK_DISTRIBUTED__COMM__TIMEOUTS__TCP=600s DASK_DISTRIBUTED__COMM__TIMEOUTS__CONNECT=600s
date
{python} {repo}/runscripts/run_mcs_tbpf_unified.py {config}
status=$?
date
exit $status
"""


def replace_once(text, old, new):
    """
    Replace a part of the config text that must be there exactly once.

    Args:
        text: string
            Config text.
        old, new: string
            The part and its replacement.

    Returns:
        text: string

    Raises:
        SystemExit: the example config has changed and does not have the part exactly once.
    """
    if text.count(old) != 1:
        raise SystemExit(f"ERROR: {EXAMPLE} has {text.count(old)} times: {old!r}")
    return text.replace(old, new)


def make_config(source, start, end, root_path, input_dir, nprocesses, miss_thresh=None):
    """
    The config text of one run: the example config with the input of one radar data set.

    Args:
        source: string
            Key of SOURCES.
        start, end: string
            First and last time, YYYYMMDD.HHMM.
        root_path: string
            Output folder of the run.
        input_dir: string
            Folder with the folders Merged_IR, StageIV, Meltinglevel and those of the radar data.
        nprocesses: int
            Number of Dask workers.
        miss_thresh: float (default: None)
            Hours with a larger fraction of missing Tb are skipped; None: the value of the example config.

    Returns:
        text: string
    """
    radar = SOURCES[source]
    with open(EXAMPLE) as f:
        text = f.read()
    # Loop over the changes: the period, the folders, the main files (MergedIR, half-hourly: the time at minute 0 is used), and the radar
    for old, new in (
            ("startdate: 'STARTDATE'", f"startdate: '{start}'"),
            ("enddate: 'ENDDATE'", f"enddate: '{end}'"),
            ("root_path: 'TRACK_DIR/'", f"root_path: '{root_path.rstrip('/')}/'"),
            ("nprocesses: 64", f"nprocesses: {nprocesses}"),
            ("\nclouddata_path: 'INPUT_DIR/'", f"\nclouddata_path: '{input_dir}/Merged_IR/'"),
            ("\ndatabasename: 'MRMS_MergedIR_'", "\ndatabasename: 'eus_merg_'"),
            ("\ntime_format: 'yyyymodd_hhmmss'", "\ntime_format: 'yyyymoddhh'\nidclouds_hourly: 1\nidclouds_minute: 0"),
            # The heights are in km already, and there are no additional variables
            ("\ninput_convert:\n  heightAboveSea: 0.001         # m to km (SL3D needs km; the melting level MeltingLevelERA5 is in km already)\n", "\n"),
            ("\npass_varname:\n  QPE1h: 'mrms_qpe_1h'\n  Model0degCHeight: 'mrms_0degc_height'\n  LowestAltitudeReflectivity: 'mrms_reflectivity_lowest'\n", "\npass_varname: null\n"),
            ("\nreflectivity_varname: 'Reflectivity3D'", "\nreflectivity_varname: 'Reflectivity'"),
            ("\nradardatasource: 'mrms'", f"\nradardatasource: '{source}'"),
            ("\nz_dimname: 'heightAboveSea'", "\nz_dimname: 'height'"),
            ("\nz_coordname: 'heightAboveSea'", "\nz_coordname: 'height'"),
            # -9999: observed without echo, in all three data sets (not observed is missing data)
            ("\nreflectivity_noecho_values: [-99.]", "\nreflectivity_noecho_values: [-9999.]")):
        text = replace_once(text, old, new)
    if miss_thresh is not None:
        text = replace_once(text, "\nmiss_thresh: 0.5 ", f"\nmiss_thresh: {miss_thresh} ")
    # The separate files; an hour without a file is missing data
    sources = {
        "radar": {"path": f"{input_dir}/{radar['folder']}/", "subdir_format": "%Y%m", "filename_format": radar["filename_format"],
                  "variables": ["Reflectivity"]},
        "stageiv": {"path": f"{input_dir}/StageIV/", "subdir_format": "%Y", "filename_format": "ST4.%Y%m%d%H_4km.nc",
                    "variables": ["PCP_acc1h"], "rename": {"PCP_acc1h": "StageIV"}},
        "meltinglevel": {"path": f"{input_dir}/Meltinglevel/", "subdir_format": "%Y%m", "filename_format": "erai0c_%Y%m%dT%H%M%SZ.nc",
                         "variables": ["ERAI_0C"], "rename": {"ERAI_0C": "MeltingLevelERA5"}}}
    text += "\n# Separate input files on the grid of the MergedIR files\n" + yaml.safe_dump({"input_sources": sources}, sort_keys=False)
    # The text must be a valid config with these sources
    if yaml.safe_load(text)["input_sources"] != sources:
        raise SystemExit("ERROR: the config text is not valid")
    return text


def last_month(folder, year, months):
    """
    The last month of a year that has radar data.

    Args:
        folder: string
            Folder of the radar data with one folder per month (YYYYMM).
        year: int
            Year.
        months: tuple of int
            First and last month to use.

    Returns:
        month: int

    Raises:
        SystemExit: a month before the last one has no folder, or the year has no data.
    """
    have = [m for m in range(months[0], months[1] + 1) if os.path.isdir(os.path.join(folder, f"{year}{m:02d}"))]
    if not have or have != list(range(months[0], have[-1] + 1)):
        raise SystemExit(f"ERROR: {folder}: the months of {year} with data are {have}")
    return have[-1]


def main():
    """Write the config and the job of every source and year, and submit them with --submit."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sources", nargs="+", required=True, choices=list(SOURCES), help="radar data sets")
    parser.add_argument("--years", help="years, e.g. 2004-2017 or 2021")
    parser.add_argument("--period", nargs=2, metavar=("START", "END"), help="one period YYYYMMDD.HHMM instead of years (a test)")
    parser.add_argument("--root", required=True, help="output root; configs, jobs and logs go to its folders config, jobs and log")
    parser.add_argument("--input-dir", default="/global/cfs/projectdirs/m2637/jli628/MCS_IDC_sourcedata", help="folder of the source data")
    parser.add_argument("--account", required=True, help="Slurm account")
    parser.add_argument("--qos", default="regular", help="Slurm QOS (default: regular)")
    parser.add_argument("--time", default="04:00:00", help="wall clock limit (default: 04:00:00)")
    parser.add_argument("--nprocesses", type=int, default=100, help="Dask workers (default: 100)")
    parser.add_argument("--miss-thresh", type=float, help="skip the hours with a larger fraction of missing Tb (default: that of the example config)")
    parser.add_argument("--submit", action="store_true", help="submit the jobs")
    args = parser.parse_args()
    if bool(args.years) == bool(args.period):
        parser.error("give --years or --period")
    root, input_dir = args.root.rstrip("/"), args.input_dir.rstrip("/")
    for name in ("config", "jobs", "log"):
        os.makedirs(f"{root}/{name}", exist_ok=True)

    # The runs: source, name of the output folder, first and last time
    runs = []
    for source in args.sources:
        if args.period:
            runs.append((source, args.period[0][:8], *args.period))
            continue
        first, last = (args.years.split("-") * 2)[:2]
        # Loop over the years: from the first to the last month with radar data
        for year in range(int(first), int(last) + 1):
            months = SOURCES[source]["months"]
            month = last_month(f"{input_dir}/{SOURCES[source]['folder']}", year, months)
            runs.append((source, str(year), f"{year}{months[0]:02d}01.0000",
                         f"{year}{month:02d}{calendar.monthrange(year, month)[1]}.2300"))

    # Loop over the runs: write the config and the job, and submit the job
    for source, name, start, end in runs:
        config_file, job_file = f"{root}/config/config_{source}_{name}.yml", f"{root}/jobs/job_{source}_{name}.sh"
        with open(config_file, "w") as f:
            f.write(make_config(source, start, end, f"{root}/{source}/{name}", input_dir, args.nprocesses, args.miss_thresh))
        with open(job_file, "w") as f:
            f.write(JOB.format(account=args.account, name=f"{source}_{name}", qos=args.qos, wallclock=args.time, repo=REPO, python=sys.executable,
                               log=f"{root}/log/{source}_{name}_%j.log", config=config_file))
        job_id = "not submitted"
        if args.submit:
            job_id = subprocess.run(["sbatch", "--parsable", job_file], check=True, capture_output=True, text=True).stdout.strip()
            with open(f"{root}/jobs/submitted.txt", "a") as f:
                f.write(f"{job_id} {source} {name} {start} {end}\n")
        print(f"{source} {name} {start} {end}: {job_id}")


if __name__ == "__main__":
    main()
