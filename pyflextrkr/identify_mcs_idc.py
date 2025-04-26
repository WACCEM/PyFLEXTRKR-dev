import numpy as np
import time
import os
import sys
import xarray as xr
import logging
from pyflextrkr.ft_utilities import load_sparse_trackstats
from pyflextrkr.smooth_trajectory import smooth_trajectory

def identify_mcs_idc_tb(config):
    """
    Identify MCS and IDC using track Tb features.

    Args:
        config: dictionary
            Dictionary containing config parameters.

    Returns:
        statistics_outfile: string
            MCS track statistics file name.
    """

    mcstbstats_filebase = config["mcstbstats_filebase"]
    trackstats_sparse_filebase = config["trackstats_sparse_filebase"]
    stats_path = config["stats_outpath"]
    startdate = config["startdate"]
    enddate = config["enddate"]
    time_resolution = config["datatimeresolution"]
    duration_range = config["duration_range"]
    mcs_tb_area_thresh = config["mcs_tb_area_thresh"]
    mcs_tb_duration_thresh = config["mcs_tb_duration_thresh"]
    idc_tb_area_thresh = config["idc_tb_area_thresh"]
    idc_tb_duration_thresh = config["idc_tb_duration_thresh"]
    split_duration = config["mcs_tb_split_duration"]
    merge_duration = config["mcs_tb_merge_duration"]
    nmaxmerge = config["nmaxlinks"]
    timegap = config["mcs_tb_gap"]
    tracks_dimname = config["tracks_dimname"]
    times_dimname = config["times_dimname"]
    max_speed_ms = config.get("max_speed_for_trajectory_smoothing", 50)  # m/s
    tracks_idx_varname = f"{tracks_dimname}_indices"
    times_idx_varname = f"{times_dimname}_indices"
    fillval = config["fillval"]
    fillval_f = np.nan
    max_trackduration = int(max(duration_range))

    np.set_printoptions(threshold=np.inf)
    logger = logging.getLogger(__name__)
    logger.info("Identifying MCS and IDC based on Tb statistics")

    # Convert max speed threshold from m/s to km/h
    max_speed_kmh = max_speed_ms * 3.6

    # Output stats file name
    statistics_outfile = f"{stats_path}{mcstbstats_filebase}{startdate}_{enddate}.nc"

    ##########################################################################
    # Load statistics file
    statistics_file = f"{stats_path}{trackstats_sparse_filebase}{startdate}_{enddate}.nc"
    logger.debug(statistics_file)

    # Load sparse tracks statistics file and convert to sparse arrays
    ds_1d, \
    sparse_attrs_dict, \
    sparse_dict = load_sparse_trackstats(max_trackduration, statistics_file,
                                         times_idx_varname, tracks_dimname,
                                         tracks_idx_varname)

    # Get necessary variables
    ntracks_all = ds_1d.sizes[tracks_dimname]
    logger.debug(f"max_trackduration: {max_trackduration}")
    track_duration = ds_1d["track_duration"].values
    end_merge_tracknumber = ds_1d["end_merge_tracknumber"].values
    start_split_tracknumber = ds_1d["start_split_tracknumber"].values
    trackstat_corearea = sparse_dict["core_area"]
    trackstat_coldarea = sparse_dict["cold_area"]
    basetime = sparse_dict["base_time"]
    cloudnumbers = sparse_dict["cloudnumber"]
    track_status = sparse_dict["track_status"]

    logger.info(f"Number of tracks to process: {ntracks_all}")
    logger.debug(f"MCS CCS area threshold: {mcs_tb_area_thresh}")
    logger.debug(f"MCS duration threshold: {mcs_tb_duration_thresh}")
    logger.debug(f"IDC CCS area thresholds: {idc_tb_area_thresh}")
    logger.debug(f"IDC duration thresholds: {idc_tb_duration_thresh}")

    # Convert track duration to physical time unit
    trackstat_lifetime = np.multiply(track_duration, time_resolution)

    ###################################################################
    # Identify MCSs and IDCs
    trackidx_mcs, trackidx_idc, trackid_other, tracktype, trackstatus = identify_mcs_idc_tracks(
        trackstat_corearea, trackstat_coldarea, ntracks_all, mcs_tb_area_thresh,
        timegap, time_resolution, mcs_tb_duration_thresh, idc_tb_area_thresh,
        idc_tb_duration_thresh, max_trackduration, fillval, logger
    )

    ################################################################
    # Get unique track indices and combine MCS and IDC track indices
    trackidx_mcs = np.unique(np.asarray(trackidx_mcs).astype(int))
    nmcs = len(trackidx_mcs)
    trackidx_idc = np.unique(np.asarray(trackidx_idc).astype(int))
    nidc = len(trackidx_idc)

    # Combine MCS and IDC tracks into one array
    trackidx_all = np.unique(np.concatenate([trackidx_mcs, trackidx_idc]))
    nall = len(trackidx_all)

    # Provide warning message and exit if no MCS or IDC identified
    if nall == 0:
        logger.critical("WARNING: No MCS or IDC identified.")
        logger.critical(f"Tracking will now exit.")
        sys.exit()

    ################################################################   
    logger.info(f"Number of Tb defined MCS: {nmcs}")
    logger.info(f"Number of Tb defined IDC: {nidc}")
    logger.info(f"Total number of identified systems: {nall}")

    # Subset MCS and IDC tracks
    track_status = trackstatus[trackidx_all, :]
    track_type = tracktype[trackidx_all]

    # Get track status for MCS tracks only for MCS duration calculation
    # mcs_status = trackstatus[trackidx_mcs, :]
    # track_type = tracktype[trackidx_mcs]

    # Get duration when MCS status is met
    # mcs_duration = np.nansum(mcs_status == 1, axis=1)
    mcs_duration = np.nansum(track_status == 1, axis=1)

    # trackidx_mcs is the index number, want the track number so add one
    mcstracknumbers = np.copy(trackidx_mcs) + 1
    # import pdb; pdb.set_trace()

    ###########################################################################
    # Find small merging and splitting clouds and add to MCS
    (
        merge_cloudnumber,
        merge_status,
        merge_ccsarea,
        split_cloudnumber,
        split_status,
        split_ccsarea,
        idc_merge_with_mcs_idx,
        idc_split_from_mcs_idx
    ) = identify_merge_split_clouds(
        nmcs, 
        mcstracknumbers, 
        end_merge_tracknumber, 
        start_split_tracknumber,
        trackstat_lifetime,
        merge_duration,
        split_duration,
        trackidx_mcs,
        trackidx_idc,
        tracktype,
        cloudnumbers,
        basetime,
        track_status,
        trackstat_corearea,
        trackstat_coldarea,
        max_trackduration,
        nmaxmerge,
        fillval,
        fillval_f,
        logger
    )

    # If needed, add the IDC tracks that interact with MCS to the output
    if len(idc_merge_with_mcs_idx) > 0 or len(idc_split_from_mcs_idx) > 0:
        # Create arrays for IDC tracks that interact with MCS
        idc_mcs_interaction = np.zeros(len(trackidx_all), dtype=np.int16)
        
        # Mark IDC tracks that merge with MCS (value 1)
        idx_in_trackidx_all = np.where(np.isin(trackidx_all, idc_merge_with_mcs_idx))[0]
        idc_mcs_interaction[idx_in_trackidx_all] = 1
        
        # Mark IDC tracks that split from MCS (value 2)
        idx_in_trackidx_all = np.where(np.isin(trackidx_all, idc_split_from_mcs_idx))[0]
        idc_mcs_interaction[idx_in_trackidx_all] = 2
        
        # Mark IDC tracks that both merge with and split from MCS (value 3)
        both_indices = np.intersect1d(idc_merge_with_mcs_idx, idc_split_from_mcs_idx)
        idx_in_trackidx_all = np.where(np.isin(trackidx_all, both_indices))[0]
        idc_mcs_interaction[idx_in_trackidx_all] = 3
        
        # Add to the variable dictionary
        var_dict["idc_mcs_interaction"] = idc_mcs_interaction
        var_attrs["idc_mcs_interaction"] = {
            "long_name": "Flag indicating IDC interaction with MCS",
            "comments": "0: no interaction, 1: merges with MCS, 2: splits from MCS, 3: both",
            "units": "unitless",
        }

    ###########################################################################
    # Prepare output dataset

    # Subset tracks in sparse array dictionary - use combined indices
    for ivar in sparse_dict.keys():
        sparse_dict[ivar] = sparse_dict[ivar][trackidx_all, :]
    # Remove the tracks/times indices variables
    sparse_dict.pop(tracks_idx_varname, None)
    sparse_dict.pop(times_idx_varname, None)

    # Create a dense mask for no clouds
    mask = sparse_dict['base_time'].toarray() == 0
    # Convert sparse dictionary to dataset
    varlist = {}
    # Define output variable dictionary
    for key, value in sparse_dict.items():
        dense_array = value.toarray()
        # Replace missing values based on variable type
        if isinstance(dense_array[0, 0], np.floating):
            dense_array[mask] = fillval_f
        else:
            dense_array[mask] = fillval
        varlist[key] = ([tracks_dimname, times_dimname], dense_array, sparse_attrs_dict[key])
    # Define coordinate
    tracks_coord = np.arange(0, nall)
    times_coord = np.arange(0, max_trackduration)
    coordlist = {
        tracks_dimname: ([tracks_dimname], tracks_coord),
        times_dimname: ([times_dimname], times_coord),
    }
    # Define 2D Xarray dataset
    ds_2d = xr.Dataset(varlist, coords=coordlist)
    # Subset MCS tracks from 1D dataset
    ds_1d = ds_1d.sel({tracks_dimname: trackidx_all})
    # Replace tracks coordinate
    ds_1d[tracks_dimname] = tracks_coord
    # Merge 1D & 2D datasets
    dsout = xr.merge([ds_1d, ds_2d], compat="override", combine_attrs="no_conflicts")
    # Remove no use variables
    drop_vars_list = [
        "merge_tracknumbers", "split_tracknumbers",
        "start_split_tracknumber", "start_split_timeindex",
        "end_merge_tracknumber", "end_merge_timeindex",
    ]
    dsout = dsout.drop_vars(drop_vars_list)


    ###########################################################################
    # Run smoothing on the trajectory
    lon_smooth = np.full((nall, max_trackduration), fillval_f, dtype=np.float32)
    lat_smooth = np.full((nall, max_trackduration), fillval_f, dtype=np.float32)
    for itrack in tracks_coord:
        lon_0 = dsout['meanlon'][itrack].values
        lat_0 = dsout['meanlat'][itrack].values
        lon_s, lat_s = smooth_trajectory(lon_0, lat_0, max_speed_kmh=max_speed_kmh, time_step_h=time_resolution)
        lon_smooth[itrack, :] = lon_s
        lat_smooth[itrack, :] = lat_s

    # Convert to Xarray DataArray
    lon_smooth = xr.DataArray(
        lon_smooth,
        dims=[tracks_dimname, times_dimname],
        coords={tracks_dimname: tracks_coord, times_dimname: times_coord},
    )
    lat_smooth = xr.DataArray(
        lat_smooth,
        dims=[tracks_dimname, times_dimname],
        coords={tracks_dimname: tracks_coord, times_dimname: times_coord},
    )
    # Add smoothed variables to the dataset
    dsout['meanlon_smooth'] = lon_smooth
    dsout['meanlat_smooth'] = lat_smooth
    # Add attributes to the new variables
    dsout['meanlon_smooth'].attrs = {
        "long_name": "Smoothed longitude of a feature",
        "units": "degrees_east",
        "_FillValue": fillval_f,
        "comments": f"Smoothed using a maximum speed threshold of {max_speed_kmh} km/h",
    }
    dsout['meanlat_smooth'].attrs = {
        "long_name": "Smoothed latitude of a feature",
        "units": "degrees_north",
        "_FillValue": fillval_f,
        "comments": f"Smoothed using a maximum speed threshold of {max_speed_kmh} km/h",
    }

    # Create a flag for MCS status
    ccs_area = dsout['core_area'].data + dsout['cold_area'].data
    # mcs_status = np.full(ccs_area.shape, fillval, dtype=np.int16)
    # mcs_status[ccs_area > mcs_tb_area_thresh] = 1
    # mcs_status[(ccs_area <= mcs_tb_area_thresh) & (ccs_area > 0)] = 0
    # import pdb; pdb.set_trace()

    # Define new variables dictionary
    var_dict = {
        "mcs_duration": mcs_duration,
        # "mcs_status": mcs_status,
        "track_type": track_type,
        "mcs_idc_status": track_status,
        "ccs_area": ccs_area,
        "merge_cloudnumber": merge_cloudnumber,
        "split_cloudnumber": split_cloudnumber,
        "merge_ccs_area": merge_ccsarea,
        "split_ccs_area": split_ccsarea,
    }
    var_attrs = {
        "mcs_duration": {
            "long_name": "Duration of MCS stage",
            "units": "unitless",
            "comments": "Multiply by time_resolution_hour to convert to physical units",
        },
        # "mcs_status": {
        #     "long_name": "Flag indicating the status of MCS based on Tb. 1 = Yes, 0 = No",
        #     "units": "unitless",
        #     "_FillValue": fillval,
        # },
        "track_type": {
            "long_name": "Flag indicating the type of track.",
            "comments": "1: MCS, 2: IDC",
            "units": "unitless",
        },
        "mcs_idc_status": {
            "long_name": "Flag indicating the status of MCS/IDC based on Tb.",
            "comments": "0: cloud but not MCS, 1: MCS, 2: IDC",
            "units": "unitless",
            "_FillValue": fillval,
        },
        "ccs_area": {
            "long_name": "Area of cold cloud shield",
            "units": "km^2",
            "_FillValue": fillval_f,
        },
        "merge_cloudnumber": {
            "long_name": "Cloud numbers that merge into MCS",
            "units": "unitless",
            "_FillValue": fillval,
        },
        "split_cloudnumber": {
            "long_name": "Cloud numbers that split from MCS",
            "units": "unitless",
            "_FillValue": fillval,
        },
        "merge_ccs_area": {
            "long_name": "Cold cloud shield area that merge into MCS",
            "units": "km^2",
            "_FillValue": fillval_f,
        },
        "split_ccs_area": {
            "long_name": "Cold cloud shield area that split from MCS",
            "units": "km^2",
            "_FillValue": fillval_f,
        },
        "idc_mcs_interaction": {
            "long_name": "Flag indicating IDC interaction with MCS",
            "comments": "0: no interaction, 1: merges with MCS, 2: splits from MCS, 3: both",
            "units": "unitless",
        },
    }

    # Create mergers/splits coordinates
    mergers_dimname = "mergers"
    mergers_coord = np.arange(0, nmaxmerge)

    # Define output variable dictionary
    varlist = {}
    for key, value in var_dict.items():
        if value.ndim == 1:
            varlist[key] = ([tracks_dimname], value, var_attrs[key])
        if value.ndim == 2:
            varlist[key] = ([tracks_dimname, times_dimname], value, var_attrs[key])
        if value.ndim == 3:
            varlist[key] = ([tracks_dimname, times_dimname, mergers_dimname], value, var_attrs[key])
    # Define coordinate list
    coordlist = {
        tracks_dimname: ([tracks_dimname], tracks_coord),
        times_dimname: ([times_dimname], times_coord),
        mergers_dimname: ([mergers_dimname], mergers_coord),
    }
    # Define extra variable Dataset
    ds_vars = xr.Dataset(varlist, coords=coordlist)

    # Merge Datasets
    dsout = xr.merge([dsout, ds_vars], compat="override", combine_attrs="no_conflicts")
    # Update global attributes
    dsout.attrs["Title"] = "Statistics of each MCS track"
    dsout.attrs["MCS_duration_hr"] = mcs_tb_duration_thresh
    dsout.attrs["MCS_area_km^2"] = mcs_tb_area_thresh
    dsout.attrs["IDC_duration_hr"] = idc_tb_duration_thresh
    dsout.attrs["IDC_area_km^2"] = idc_tb_area_thresh
    dsout.attrs["Created_on"] = time.ctime(time.time())


    ###########################################################################
    # Write statistics to netcdf file

    # Delete file if it already exists
    if os.path.isfile(statistics_outfile):
        os.remove(statistics_outfile)

    # Set encoding/compression for all variables
    comp = dict(zlib=True)
    encoding = {var: comp for var in dsout.data_vars}

    # Write to netcdf file
    dsout.to_netcdf(path=statistics_outfile, mode="w",
                    format="NETCDF4", unlimited_dims=tracks_dimname, encoding=encoding)
    logger.info(f"{statistics_outfile}")

    return statistics_outfile


def identify_mcs_idc_tracks(
        trackstat_corearea, 
        trackstat_coldarea, 
        ntracks_all, 
        mcs_tb_area_thresh,
        timegap,
        time_resolution, 
        mcs_tb_duration_thresh,
        idc_tb_area_thresh,
        idc_tb_duration_thresh,
        max_trackduration,
        fillval, 
        logger,
):
    """
    Identify tracks that meet MCS criteria based on area and duration thresholds.
    For tracks not meeting MCS criteria, check if they meet IDC criteria.
    
    Args:
        trackstat_corearea: numpy sparse array
            Core area for each track and time
        trackstat_coldarea: numpy sparse array
            Cold area for each track and time
        ntracks_all: int
            Total number of tracks to check
        mcs_tb_area_thresh: float
            Area threshold for MCS cold cloud shield
        timegap: float
            Maximum allowed time gap between continuous periods
        time_resolution: float
            Time resolution of the data
        mcs_tb_duration_thresh: float
            Minimum duration required for MCS classification
        idc_tb_area_thresh: list
            Min and max area thresholds for IDC cold cloud shield [min, max]
        idc_tb_duration_thresh: list
            Min and max duration thresholds for IDC [min, max]
        max_trackduration: int
            Maximum track duration
        fillval: int
            Fill value for missing data
        logger: object
            Logger object for messages
        
    Returns:
        tuple: (trackidx_mcs, trackidx_idc, trackid_other, tracktype, trackstatus)
            trackidx_mcs: list
                Indices of tracks classified as MCS
            trackidx_idc: list
                Indices of tracks classified as IDC
            trackid_other: list
                Indices of tracks not classified as either MCS or IDC
            tracktype: ndarray
                Array indicating track type for each track (0=neither, 1=MCS, 2=IDC)
            trackstatus: ndarray
                2D array of track status for each track and time (0=cloud but not MCS/IDC, 1=MCS, 2=IDC)
    """
    trackidx_mcs = []
    trackidx_idc = []
    trackid_other = []

    idc_tb_duration_min = np.min(idc_tb_duration_thresh)
    idc_tb_duration_max = np.max(idc_tb_duration_thresh)
    idc_tb_area_min = np.min(idc_tb_area_thresh)
    idc_tb_area_max = np.max(idc_tb_area_thresh)
    
    # Track type: 0=non-MCS/IDC, 1=MCS, 2=IDC
    tracktype = np.zeros(ntracks_all, dtype=np.int16)
    trackstatus = np.full((ntracks_all, max_trackduration), fillval, dtype=np.int16)

    logger.debug(f"Total number of tracks to check: {ntracks_all}")
    for nt in range(0, ntracks_all):
        # Get data for a given track
        track_corearea = trackstat_corearea[nt, :].data
        # Get CCS area
        track_ccsarea = trackstat_corearea[nt, :].data + trackstat_coldarea[nt, :].data

        # Remove fill values
        track_corearea = track_corearea[
            (~np.isnan(track_corearea)) & (track_corearea != 0)
        ]
        track_ccsarea = track_ccsarea[~np.isnan(track_ccsarea)]

        # First, mark all times where cloud exists as status 0
        # (non-MCS/IDC cloud)
        valid_times = np.where(track_ccsarea > 0)[0]
        if len(valid_times) > 0:
            trackstatus[nt, valid_times] = 0
        
        # Track is already classified as MCS
        is_mcs = False
        
        # Must have a cold core
        if np.shape(track_corearea)[0] != 0 and np.nanmax(track_corearea > 0):
            # Check MCS criteria first
            # Cold cloud shield area requirement
            iccs = np.array(np.where(track_ccsarea > mcs_tb_area_thresh))[0, :]
            nccs = len(iccs)

            # Find continuous times
            groups = np.split(iccs, np.where(np.diff(iccs) > timegap)[0] + 1)
            nbreaks = len(groups)

            # System may have multiple periods satisfying area and duration requirements
            # Loop over each period
            if len(iccs) > 0:
                for t in range(0, nbreaks):
                    # Duration requirement
                    # Duration length should be group's last index - first index + 1
                    duration_group = np.multiply(
                        (groups[t][-1] - groups[t][0] + 1), time_resolution
                    )
                    if duration_group >= mcs_tb_duration_thresh:
                        tracktype[nt] = 1
                        trackstatus[nt, groups[t][:]] = 1  # Use 1 to indicate MCS status
                        trackidx_mcs = np.append(trackidx_mcs, nt)
                        is_mcs = True
                        break  # Once classified as MCS, no need to check other periods
            
            # If not classified as MCS, check IDC criteria
            if not is_mcs:
                # Get track duration in physical units
                track_duration = len(track_ccsarea) * time_resolution
                # Get track maximum area
                max_area = np.nanmax(track_ccsarea)
                
                # Check if track meets IDC criteria:
                # 1. Duration is within IDC duration range
                # 2. Maximum area is within IDC area range
                if (idc_tb_duration_min <= track_duration <= idc_tb_duration_max and
                    idc_tb_area_min <= max_area <= idc_tb_area_max):
                    
                    tracktype[nt] = 2  # Mark as IDC
                    # Set IDC status for all times with valid data
                    trackstatus[nt, valid_times] = 2  # Use 2 to indicate IDC status
                    trackidx_idc = np.append(trackidx_idc, nt)
                else:
                    # Neither MCS nor IDC, but has clouds (already set to 0 above)
                    trackid_other = np.append(trackid_other, nt)
        else:
            # No cold core, so not MCS or IDC
            # Status is either 0 (if cloud exists) or fillval (if no cloud)
            trackid_other = np.append(trackid_other, nt)
                
    return trackidx_mcs, trackidx_idc, trackid_other, tracktype, trackstatus


def identify_merge_split_clouds(
    nmcs, 
    mcstracknumbers, 
    end_merge_tracknumber, 
    start_split_tracknumber,
    trackstat_lifetime,
    merge_duration,
    split_duration,
    trackidx_mcs,
    trackidx_idc,
    tracktype,
    cloudnumbers,
    basetime,
    track_status,
    trackstat_corearea,
    trackstat_coldarea,
    max_trackduration,
    nmaxmerge,
    fillval,
    fillval_f,
    logger
):
    """
    Identify small cloud systems that merge into or split from MCSs,
    and also identify IDC tracks that interact with MCS tracks.
    
    Args:
        nmcs: int
            Number of MCSs identified
        mcstracknumbers: ndarray
            Track numbers of identified MCSs (1-based)
        end_merge_tracknumber: ndarray
            Track numbers that other tracks merge into at their end
        start_split_tracknumber: ndarray
            Track numbers that other tracks split from at their start
        trackstat_lifetime: ndarray
            Lifetime of each track in physical time units
        merge_duration: float
            Maximum duration for merging tracks to be considered "small"
        split_duration: float
            Maximum duration for splitting tracks to be considered "small"
        trackidx_mcs: ndarray
            Indices of tracks classified as MCS (0-based)
        trackidx_idc: ndarray
            Indices of tracks classified as IDC (0-based)
        tracktype: ndarray
            Array indicating track type for each track (0=neither, 1=MCS, 2=IDC)
        cloudnumbers: sparse array
            Cloud numbers for each track and time
        basetime: sparse array
            Base time for each track and time
        track_status: sparse array
            Status for each track and time
        trackstat_corearea: sparse array
            Core area for each track and time
        trackstat_coldarea: sparse array
            Cold area for each track and time
        max_trackduration: int
            Maximum track duration
        nmaxmerge: int
            Maximum number of merging/splitting tracks to store
        fillval: int
            Fill value for integer data
        fillval_f: float
            Fill value for floating-point data
        logger: Logger
            Logger object for messages
            
    Returns:
        tuple: (merge_cloudnumber, merge_status, merge_ccsarea,
                split_cloudnumber, split_status, split_ccsarea,
                idc_merge_with_mcs_idx, idc_split_from_mcs_idx)
            Arrays containing information about merging and splitting clouds
            and indices of IDC tracks that interact with MCS tracks
    """
    # Get the total number of tracks (MCS + IDC)
    ntracks_all = len(trackidx_mcs) + len(trackidx_idc)
    
    # Initialize arrays for merging and splitting clouds
    # Now dimensioned for all tracks, not just MCS
    merge_cloudnumber = np.full((ntracks_all, max_trackduration, nmaxmerge), fillval, dtype=np.int32)
    merge_status = np.full((ntracks_all, max_trackduration, nmaxmerge), fillval, dtype=np.int32)
    merge_ccsarea = np.full((ntracks_all, max_trackduration, nmaxmerge), fillval_f, dtype=np.float32)
    split_cloudnumber = np.full((ntracks_all, max_trackduration, nmaxmerge), fillval, dtype=np.int32)
    split_status = np.full((ntracks_all, max_trackduration, nmaxmerge), fillval, dtype=np.int32)
    split_ccsarea = np.full((ntracks_all, max_trackduration, nmaxmerge), fillval_f, dtype=np.float32)
    
    # Arrays to store IDC tracks that merge with or split from MCS
    idc_merge_with_mcs_idx = []
    idc_split_from_mcs_idx = []

    # Loop through each MCS and link clouds merging in
    for imcs in np.arange(0, nmcs):
        # Find tracks that end as merging with the MCS
        mergetrack_idx = np.where(end_merge_tracknumber == mcstracknumbers[imcs])[0]
        if len(mergetrack_idx) > 0:
            # First identify IDC tracks that merge with this MCS
            # These are tracks in mergetrack_idx that are also in trackidx_idc
            idc_merge_idx = np.intersect1d(mergetrack_idx, trackidx_idc)
            if len(idc_merge_idx) > 0:
                idc_merge_with_mcs_idx.extend(idc_merge_idx)
            
            # Then handle small merging clouds as before (tracks that aren't MCS or IDC)
            # Isolate merge tracks that have short duration
            small_merge_idx = mergetrack_idx[trackstat_lifetime[mergetrack_idx] < merge_duration]
            # Make sure the merge tracks are not MCS or IDC
            small_merge_idx = small_merge_idx[~np.isin(small_merge_idx, trackidx_mcs)]
            small_merge_idx = small_merge_idx[~np.isin(small_merge_idx, trackidx_idc)]
            
            if len(small_merge_idx) > 0:
                # Get data for merging tracks
                mergingcloudnumber = cloudnumbers[small_merge_idx, :].data
                mergingbasetime = basetime[small_merge_idx, :].data
                mergingstatus = track_status[small_merge_idx, :].data
                mergingccsarea = trackstat_corearea[small_merge_idx, :].data +\
                                trackstat_coldarea[small_merge_idx, :].data

                # Get MCS basetime
                imcsbasetime = basetime[int(mcstracknumbers[imcs])-1, :].data

                # Loop through each timestep in the MCS track
                for t in np.arange(0, len(imcsbasetime)):
                    # Find merging cloud times that match current MCS track time
                    timematch = np.where(mergingbasetime == imcsbasetime[int(t)])[0]
                    nmergers = len(timematch)
                    if nmergers > 0:
                        # Find the smaller value between the two
                        # to make sure it fits into the array
                        nmergers_sav = np.min([nmergers, nmaxmerge])
                        # Use index in the combined tracks array
                        track_idx = np.where(trackidx_mcs == mcstracknumbers[imcs]-1)[0][0]
                        merge_cloudnumber[track_idx, int(t), 0:nmergers_sav] = mergingcloudnumber[timematch[0:nmergers_sav]]
                        merge_status[track_idx, int(t), 0:nmergers_sav] = mergingstatus[timematch[0:nmergers_sav]]
                        merge_ccsarea[track_idx, int(t), 0:nmergers_sav] = mergingccsarea[timematch[0:nmergers_sav]]
                        if (nmergers > nmaxmerge):
                            logger.warning(f'WARNING: nmergers ({nmergers}) > nmaxmerge ({nmaxmerge}), ' + \
                                'only partial merge clouds are saved.')
                            logger.warning(f'MCS track index: {imcs}')
                            logger.warning(f'Increase nmaxmerge to avoid this WARNING.')

        # Find tracks that split from the MCS
        splittrack_idx = np.where(start_split_tracknumber == mcstracknumbers[imcs])[0]
        if len(splittrack_idx) > 0:
            # First identify IDC tracks that split from this MCS
            # These are tracks in splittrack_idx that are also in trackidx_idc
            idc_split_idx = np.intersect1d(splittrack_idx, trackidx_idc)
            if len(idc_split_idx) > 0:
                idc_split_from_mcs_idx.extend(idc_split_idx)
            
            # Then handle small splitting clouds as before (tracks that aren't MCS or IDC)
            # Isolate split tracks that have short duration
            small_split_idx = splittrack_idx[trackstat_lifetime[splittrack_idx] < split_duration]
            # Make sure the split tracks are not MCS or IDC
            small_split_idx = small_split_idx[~np.isin(small_split_idx, trackidx_mcs)]
            small_split_idx = small_split_idx[~np.isin(small_split_idx, trackidx_idc)]
            
            if len(small_split_idx) > 0:
                # Get data for split tracks
                splittingcloudnumber = cloudnumbers[small_split_idx, :].data
                splittingbasetime = basetime[small_split_idx, :].data
                splittingstatus = track_status[small_split_idx, :].data
                splittingccsarea = trackstat_corearea[small_split_idx, :].data +\
                                trackstat_coldarea[small_split_idx, :].data

                # Get MCS basetime
                imcsbasetime = basetime[int(mcstracknumbers[imcs]) - 1, :].data

                # Loop through each timestep in the MCS track
                for t in np.arange(0, len(imcsbasetime)):
                    # Find splitting cloud times that match current MCS track time
                    timematch = np.where(splittingbasetime == imcsbasetime[int(t)])[0]
                    nspliters = len(timematch)
                    if nspliters > 0:
                        # Find the smaller value between the two
                        # to make sure it fits into the array
                        nspliters_sav = np.min([nspliters, nmaxmerge])
                        # Use index in the combined tracks array
                        track_idx = np.where(trackidx_mcs == mcstracknumbers[imcs]-1)[0][0]
                        split_cloudnumber[track_idx, int(t), 0:nspliters_sav] = splittingcloudnumber[timematch[0:nspliters_sav]]
                        split_status[track_idx, int(t), 0:nspliters_sav] = splittingstatus[timematch[0:nspliters_sav]]
                        split_ccsarea[track_idx, int(t), 0:nspliters_sav] = splittingccsarea[timematch[0:nspliters_sav]]
                        if (nspliters > nmaxmerge):
                            logger.warning(f'WARNING: nspliters ({nspliters}) > nmaxmerge ({nmaxmerge}), ' + \
                                'only partial split clouds are saved.')
                            logger.warning(f'MCS track index: {imcs}')
                            logger.warning(f'Increase nmaxmerge to avoid this WARNING.')
    
    # Convert to unique arrays and ensure they're integers
    idc_merge_with_mcs_idx = np.unique(np.array(idc_merge_with_mcs_idx)).astype(int)
    idc_split_from_mcs_idx = np.unique(np.array(idc_split_from_mcs_idx)).astype(int)
    
    # Log information about IDC-MCS interactions
    logger.info(f"Number of IDC tracks that merge with MCS: {len(idc_merge_with_mcs_idx)}")
    logger.info(f"Number of IDC tracks that split from MCS: {len(idc_split_from_mcs_idx)}")
    
    return (
        merge_cloudnumber,
        merge_status,
        merge_ccsarea,
        split_cloudnumber,
        split_status,
        split_ccsarea,
        idc_merge_with_mcs_idx,
        idc_split_from_mcs_idx
    )