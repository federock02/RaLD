'''
================================================================================
LIDAR PREPROCESSING SCRIPT — dataset_preprocessor/lidar.py
================================================================================

PURPOSE:
    Preprocesses raw LiDAR point clouds from the ColoRadar dataset into a format
    suitable for training and evaluating the RaLD model. The output is a set of
    LiDAR frames cropped to the single-chip radar's field of view (FOV), expressed
    in the radar sensor's coordinate frame. These preprocessed frames serve as the
    ground truth point clouds that RaLD learns to generate from radar heatmaps.

USAGE:
    python dataset_preprocessor/lidar.py --mode sc
    --mode sc: single-chip radar (IWR1443)
    --mode cc: cascaded radar (AWR2243) — NOT IMPLEMENTED

================================================================================
PIPELINE — ORDER OF OPERATIONS
================================================================================

For each valid sequence in the dataset:

    STEP 1 — DISCOVER LIDAR FILES
        Glob all lidar_pointcloud_<n>.bin files in <seq>/lidar/pointclouds/.
        Sort numerically by frame index extracted from filename stem.
        Each binary file stores a single LiDAR scan as a flat array of float32
        values with NUMBER_RECORDING_ATTRIBUTES=4 values per point: (x, y, z, intensity).
        Only xyz is used; intensity is discarded.

    STEP 2 — TIMESTAMP ALIGNMENT
        LiDAR and radar run at different frequencies (LiDAR ~10Hz, radar ~10Hz
        but with different start times and jitter). To ensure each output LiDAR
        frame corresponds to the temporally nearest radar frame, a precomputed
        index mapping is loaded from lidar/lidar_index_sequence.txt.
        Each line i in this file contains the LiDAR frame index that is closest
        in time to radar frame i. This file was originally provided as
        single_chip/adc_samples/radar_index_sequence.txt in the ColoRadar dataset
        and must be copied to lidar/lidar_index_sequence.txt before running.
        NOTE: the last index in this file (1799) may exceed the number of LiDAR
        frames (1799, indexed 0-1798), which is an off-by-one in the original
        dataset. This is handled by clamping: min(index, len(lidar_files)-1).

    STEP 3 — LOAD AND CLEAN LIDAR POINTS
        load_lidar_data(): reads the binary file as float32, reshapes to
        (N, 4), returns only the xyz columns as (N, 3).
        remove_empty_points(): removes points at the origin (0,0,0), which
        are invalid measurements present in the ColoRadar dataset.

    STEP 4 — COORDINATE FRAME TRANSFORM (LiDAR → Radar)
        transform_lidar_data(): transforms points from the LiDAR sensor frame
        to the single-chip radar sensor frame using the precomputed rigid body
        transform T_RADAR_TO_LIDAR (from constants.py):
            T_radar_to_lidar = T_base_to_radar^{-1} @ T_base_to_lidar
        where both base_to_* transforms are the hand-measured extrinsic
        calibrations from calib/transforms/ expressed as 4x4 homogeneous
        matrices (rotation from quaternion + translation).
        Implementation: points are homogenized to (N,4) with ones appended,
        then left-multiplied by T_RADAR_TO_LIDAR.T, then xyz extracted.
        After this step all points are in the radar sensor's coordinate frame.

    STEP 5 — CONVERT TO SPHERICAL COORDINATES
        cartesian2polar(): converts (x,y,z) to (r, az, el) where:
            r   = sqrt(x^2 + y^2 + z^2)            [meters]
            az  = -arctan2(y, x) in degrees         [note the negation]
            el  = arcsin(z / r) in degrees
        The negation in azimuth reflects the radar's sign convention where
        positive azimuth is to the right (negative y direction).
        Spherical coordinates are used for FOV filtering because the radar's
        sensing volume is naturally described as a frustum in (r, az, el) space.

    STEP 6 — FOV CROPPING
        filter_points_polar(): retains only points within the single-chip
        radar's field of view:
            range:     [0,   15.863] meters
            azimuth:   [-90,    +90] degrees
            elevation: [-20,    +20] degrees
        This crops the LiDAR scan to exactly the volume the radar can sense,
        so the model only needs to learn to generate points in regions where
        radar measurements are actually available.

    STEP 7 — CONVERT BACK TO CARTESIAN AND SAVE
        polar2cartesian(): converts filtered (r, az, el) back to (x,y,z):
            x = r * cos(el) * cos(-az)
            y = r * cos(el) * sin(-az)
            z = r * sin(el)
        save_lidar_data(): writes the (M, 3) float32 array as a flat binary
        file named {i:04d}.bin (zero-padded 4-digit frame index) into:
            <output_dir>/<sequence_name>/lidar_sc/

================================================================================
OUTPUTS
================================================================================
    processed_coloradar/
    └── <sequence_name>/
        └── lidar_sc/
            ├── 0000.bin    # frame 0: (M, 3) float32 xyz in radar frame
            ├── 0001.bin    # frame 1
            └── ...
    Total frames = len(lindex) = number of radar frames (1799 for ec_hallways_run1).
    M varies per frame (typically hundreds to thousands of points after FOV crop).

================================================================================
NOTES AND MODIFICATIONS FROM ORIGINAL
================================================================================
    - sequence_dirs filter: added (d / "lidar" / "timestamps.txt").exists() check
      to skip stub directories created by sequences_idx.tar.gz extraction that
      contain only radar_index_sequence.txt but no actual sensor data.
    - Off-by-one fix: lidar_files[min(index, len(lidar_files)-1)] to handle the
      last entry in lidar_index_sequence.txt being out of bounds by one.
    - get_overlap_index() is defined but NOT used — it is a stub (NotImplemented).
      Timestamp alignment is handled entirely via the precomputed index file.
    - Cascade mode (--mode cc) is not implemented (NotImplemented placeholder).
================================================================================
'''

'''
This script is used to preprocess the lidar data in the Coloradar dataset with the following steps:
    1. Load the lidar data
    2. Transform the lidar data from lidar coord to radar coord
    3. Select the overlapping time stamps of radar and lidar
    3. Crop the lidar data based on the field of view (FOV) of the radar
    4. Save the preprocessed lidar data
'''


import os 
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from pathlib import Path
import numpy as np
import argparse
from tqdm import tqdm
import yaml
from easydict import EasyDict

from dataset_preprocessor.constants import T_RADAR_TO_LIDAR, NUMBER_RECORDING_ATTRIBUTES, EXCLUDE_DIR_NAMES
from utils.utils import ensure_path_exists

def arg_parser():
    parser = argparse.ArgumentParser(description="Preprocessing LiDAR data")
    parser.add_argument("--config", type=str, 
                        default="dataset_preprocessor/config/coloradar_config.yaml",)
    parser.add_argument("--mode", type=str, 
                        default="sc", choices=["sc", "cc"],
                        help="Mode to convert data, sc: single-chip radar, cs: cascade radar")
    return parser.parse_args()

def load_lidar_data(lidar_path:Path, return_xyz=True)->np.array:
    try:
        points = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, NUMBER_RECORDING_ATTRIBUTES)
    except:
        raise IOError
    if return_xyz:
        return points[:, :3]
    else:
        return points

def transform_lidar_data(points:np.array) -> np.array:
    assert points.shape[1] == 3
    points = np.hstack([points, np.ones((points.shape[0], 1))])
    points = points @ T_RADAR_TO_LIDAR.T
    return points[:, :3]

def cartesian2polar(points:np.array) -> np.array:
    assert points.shape[1] == 3
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    r = np.sqrt(x**2 + y**2 + z**2)
    az = - np.rad2deg(np.arctan2(y, x))
    el = np.rad2deg(np.arcsin(z / r))
    return np.stack([r, az, el], axis=1)

def polar2cartesian(points:np.array) -> np.array:
    assert points.shape[1] == 3
    r, az, el = points[:, 0], - np.deg2rad(points[:, 1]), np.deg2rad(points[:, 2])
    x = r * np.cos(el) * np.cos(az)
    y = r * np.cos(el) * np.sin(az)
    z = r * np.sin(el)
    return np.stack([x, y, z], axis=1)

def save_lidar_data(points:np.array, save_path:Path)->None:
    # save as binary file
    points = points.astype(np.float32)
    points.tofile(save_path)
    return

def get_overlap_index(radar_time_stamps:list, lidar_time_stamps:list)->tuple[list[int], list[int]]:
    ''' Get the index of overlapping time stamps of radar and lidar
    Args:
        radar_time_stamps: list of radar time stamps
        lidar_time_stamps: list of lidar time stamps
    Returns:
        list of index of overlapping time stamps of radar and lidar
    '''
    radar_time_stamps = np.array([float(ts) for ts in radar_time_stamps])
    lidar_time_stamps = np.array([float(ts) for ts in lidar_time_stamps])
    diff_rtime = np.diff(radar_time_stamps)
    diff_ltime = np.diff(lidar_time_stamps)
    rfps = 1 / np.mean(diff_rtime)
    lfps = 1 / np.mean(diff_ltime)
    rstart = radar_time_stamps[0]
    lstart = lidar_time_stamps[0]
    rindex = []
    lindex = []
    NotImplemented
    return rindex, lindex

def filter_points_polar(points:np.array, range:list[np.array])->np.array:
    ''' Filter points based on polar coordinates
    Args:
        points: numpy array of shape (N, 3), in polar coordinates
        range: list of numpy arrays of shape (3, ) representing the range of:
            - r: radius, in meters
            - az: azimuth, in degrees
            - el: elevation, in degrees
    Returns:
        numpy array of shape (M, 3)
    '''
    assert points.shape[1] == 3, "Input points must be in polar coordinates"
    mask = np.logical_and.reduce(
        [points[:, 0] >= range[0][0], points[:, 0] <= range[0][1],
         points[:, 1] >= range[1][0], points[:, 1] <= range[1][1],
         points[:, 2] >= range[2][0], points[:, 2] <= range[2][1]]
    )
    return points[mask]

def remove_empty_points(points:np.array)->np.array:
    ''' Remove points with all zero coordinates, in cartesian coordinates
    Coloradar data set has some points with all zero coordinates, which are not valid
    Args:
        points: numpy array of shape (N, 3), in cartesian coordinates
    Returns:
        numpy array of shape (M, 3)
    '''
    xyz = points[:, :3]
    mask = np.linalg.norm(xyz, axis=1) > 0
    return points[mask]

def main():
    args = arg_parser()
    with open(args.config, 'r') as config_file:
        config = yaml.load(config_file, yaml.FullLoader)
    config = EasyDict(config)
    print(config)

    dataset_dir = Path(config.root_dir)
    out_base_dir = Path(config.output_dir)
    # sequence_dirs = [d for d in dataset_dir.iterdir() if d.is_dir() and d.name not in EXCLUDE_DIR_NAMES]
    # Changed because I downloaded only some sequences
    sequence_dirs = [d for d in dataset_dir.iterdir() if d.is_dir() and d.name not in EXCLUDE_DIR_NAMES and (d / "ti" / "lidar" / "timestamps.txt").exists()]
    # sequence_dirs = [Path("/data/ruijiezzz/dataset/coloradar/12_21_2020_ec_hallways_run3")]   #debug
    print(f"Found {len(sequence_dirs)} sequences in {dataset_dir}")

    for seq_dir in tqdm(sequence_dirs):
        lidar_dir = seq_dir / "ti" / "lidar" / "pointclouds"
        lidar_files = list(lidar_dir.glob("*.bin"))
        lidar_files.sort(key=lambda x: int(x.stem.split("_")[-1]))
        if args.mode == "sc":
            out_dir = out_base_dir / seq_dir.name / "ti" / "lidar_sc"
            radar_timestamps_path = Path(seq_dir / "ti" / "single_chip" / "adc_samples" / "timestamps.txt") 
        elif args.mode == "cc":
            out_dir = out_base_dir / seq_dir.name/ "ti" / "lidar_cc"
            radar_timestamps_path = Path(seq_dir / "ti" / "cascade" / "adc_samples" / "timestamps.txt")
        ensure_path_exists(out_dir)
        print(f"Found {len(lidar_files)} lidar files in {seq_dir.name}")

        # load time stamps of lidar and radar
        lidar_time_stamps = Path(seq_dir / "ti" / "lidar" / "timestamps.txt")
        with open(lidar_time_stamps, 'r') as f:
            lidar_time_stamps = f.readlines()
        with open(radar_timestamps_path, 'r') as f:
            radar_time_stamps = f.readlines()
        # get overlap time stamps index of lidar and radar
        # rindex, lindex = get_overlap_index(radar_time_stamps, lidar_time_stamps)
        if args.mode == "sc":
            index_file = Path(seq_dir / "ti" / "lidar" / "lidar_index_sequence.txt")
            with open(index_file, 'r') as f:
                lindex = f.readlines()
            lindex = [int(i) for i in lindex]
            print(f"Found {len(lindex)} overlapping time stamps of lidar and radar")
        elif args.mode == "cc":
            NotImplemented

        # # DEBUG
        # # delete the out dir
        # import shutil
        # if out_dir.exists():
        #     shutil.rmtree(out_dir)

        for i,index in tqdm(enumerate(lindex)):
            # lidar_file = lidar_files[index]
            lidar_file = lidar_files[min(index, len(lidar_files)-1)]
            lidar_points = load_lidar_data(lidar_file)
            lidar_points = remove_empty_points(lidar_points)
            lidar_points = transform_lidar_data(lidar_points)
            polar_lidar_points = cartesian2polar(lidar_points)
            if args.mode == "sc":
                fov = config.single_chip_mode.lidar.FOV
                range_limits = [
                    [0, fov.max_range], # range limits always start from 0
                    [fov.az_range[0], fov.az_range[1]],
                    [fov.el_range[0], fov.el_range[1]]
                ]
                filtered_polar_lidar_points = filter_points_polar(polar_lidar_points, range_limits)
                filtered_lidar_points = polar2cartesian(filtered_polar_lidar_points)
                out_dir_i = out_dir / f"{i:04d}.bin"
                save_lidar_data(filtered_lidar_points, out_dir_i)

            elif args.mode == "cs":
                NotImplemented
            else:
                raise ValueError("Invalid mode")
    return


if __name__ == "__main__":
    main()
    