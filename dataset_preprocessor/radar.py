'''
================================================================================
RADAR PREPROCESSING SCRIPT — dataset_preprocessor/radar.py
================================================================================

PURPOSE:
    Converts raw ADC (Analog-to-Digital Converter) samples from the ColoRadar
    single-chip radar into 4D Range-Azimuth-Elevation (RAE) heatmaps via the
    full FMCW radar signal processing chain. The output heatmaps are the primary
    conditioning input to the RaLD generation model — they represent what the
    radar "sees" and are used to guide the diffusion process toward generating
    a plausible LiDAR-like point cloud.

USAGE:
    python dataset_preprocessor/radar.py --mode sc
    --mode sc: single-chip radar (IWR1443)
    --mode cc: cascaded radar (AWR2243) — NOT IMPLEMENTED

================================================================================
PIPELINE — ORDER OF OPERATIONS
================================================================================

STEP 1 — DISCOVER SEQUENCES AND ADC FILES
    Iterates over all sequence directories in root_dir that contain
    single_chip/adc_samples/data/ (sequences without actual data are skipped —
    this is a modification from the original to handle partial dataset downloads).
    Within each sequence, all frame_<n>.bin ADC files are collected and sorted
    numerically by frame index.

STEP 2 — LOAD RADAR CONFIGURATION
    Reads 1843_coloradar.yml which contains the IWR1443 waveform parameters:
        - numTxChan, numRxChan: number of TX/RX antenna channels (3 TX, 4 RX)
        - numChirpsPerFrame: number of chirps per frame
        - numAdcSamples: number of ADC samples per chirp
        - Fs: ADC sampling rate [Hz]
        - Kr: frequency slope [Hz/s]
        - SamplePerChripUp: samples in the up-chirp ramp
        - range_fftsize, doppler_fftsize, ANGLE_fftsize, ELEVATION_fftsize:
          zero-padding sizes for each FFT stage
    Three derived parameters are computed:
        - chirpRampTime = SamplePerChripUp / Fs          [seconds]
        - chirpBandwidth = Kr * chirpRampTime             [Hz]
        - max_range = (c * chirpRampTime * Fs) / (2 * chirpBandwidth)  [meters]
          This is the standard FMCW unambiguous range formula.

STEP 3 — LOAD ANTENNA ARRAY GEOMETRY
    antenna_array() parses antenna_array.txt which defines the physical positions
    of TX and RX antenna elements on the IWR1443 chip as (x, y) grid coordinates
    in units of half-wavelengths. These positions define the virtual aperture
    geometry used in beamforming (Step 7 below).
    Returns tx_array (3, 2) and rx_array (4, 2).

STEP 4 — TIMESTAMP ALIGNMENT
    Reads single_chip/adc_samples/radar_index_sequence.txt which maps output
    frame index i to ADC file index. This ensures the i-th output heatmap
    corresponds to the same temporal instant as the i-th preprocessed LiDAR
    frame from lidar.py, enabling paired (radar, lidar) training samples.

STEP 5 — LOAD AND PARSE RAW ADC DATA (per frame)
    load_radar_data(): reads frame_<n>.bin as int16, reshapes to
    (Tx, Rx, Chirps, Samples, 2) where the last dimension is (I, Q).
    Constructs complex samples: IQ = I + jQ.
    Subtracts the global mean across all samples — this removes the DC component
    and suppresses static clutter (reflections from stationary objects that
    appear as a constant offset in the ADC signal).

STEP 6 — SIGNAL PROCESSING (RAEIVVmap)
    Calls RAEIVVmap() from dataset_preprocessor/utils/radar_preprocessing.py
    which runs the full FMCW DSP chain on the complex ADC data and returns
    a (Nr, Na, Ne, 3) float32 heatmap. See radar_preprocessing.py for the
    detailed signal processing pipeline.

STEP 7 — SAVE
    save_radarcube(): converts to float32 and writes as flat binary file
    named {i:04d}.bin into:
        processed_coloradar/<sequence_name>/single_chip/radarcube_raw/

================================================================================
PARALLELIZATION
================================================================================
    Processing is parallelized across sequences (not frames) using imap_tqdm
    with num_workers processes from config. Each sequence is processed in a
    separate subprocess via _subproc_process_radar(). With only one sequence
    downloaded, parallelism provides no benefit — all processing runs in a
    single worker.

================================================================================
OUTPUTS
================================================================================
    processed_coloradar/
    └── <sequence_name>/
        └── single_chip/
            └── radarcube_raw/
                ├── 0000.bin    # frame 0: (Nr, Na, Ne, 3) float32 heatmap
                ├── 0001.bin    # frame 1
                └── ...
    Total frames = len(rindex) = 1799 for ec_hallways_run1.
    Each file size = Nr * Na * Ne * 3 * 4 bytes (float32).

================================================================================
NOTES AND MODIFICATIONS FROM ORIGINAL
================================================================================
    - sequence_dirs filter: added (d / "single_chip" / "adc_samples" / "data").exists()
      check to skip stub directories, same rationale as lidar.py modification.
    - Cascade mode (--mode cc) is not implemented (NotImplemented placeholder).
    - matplotlib is imported but never used — likely a leftover from development.
    - T_RADAR_TO_LIDAR and NUMBER_RECORDING_ATTRIBUTES are imported from constants
      but not used in this script — also development leftovers.
================================================================================
'''

'''
This script is used to preprocess the radar data in the Coloradar dataset with the following steps:
    1. Load the radar data
    2. Transform the lidar data from lidar coord to radar coord
    3. Select the overlapping time stamps of radar and lidar
    3. Crop the lidar data based on the field of view (FOV) of the radar
    4. Save the preprocessed radar data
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
from constants import T_RADAR_TO_LIDAR, NUMBER_RECORDING_ATTRIBUTES, EXCLUDE_DIR_NAMES
from utils.utils import ensure_path_exists
from utils.concurrent import imap_tqdm

from dataset_preprocessor.utils.radar_preprocessing import RAEIVVmap
import torch as th
import torch.nn.functional as F
import matplotlib.pyplot as plt

def arg_parser():
    parser = argparse.ArgumentParser(description="Preprocessing Radar data")
    parser.add_argument("--config", type=str, 
                        default="dataset_preprocessor/config/coloradar_config.yaml",)
    parser.add_argument("--mode", type=str, 
                        default="sc", choices=["sc", "cc"],
                        help="Mode to convert data, sc: single-chip radar, cs: cascade radar")
    return parser.parse_args()

def antenna_array(file_path):
    rxl = []    # RX layout
    txl = []    # TX layout
    with open(os.path.join(file_path), "r") as fh:
        for line in fh:
            if line.startswith("# "):
                continue
            else:
                chunks = line.strip().split(" ")
                if chunks[0] == "rx":
                    rxl.append([int(x) for x in chunks[1:]])
                elif chunks[0] == "tx":
                    txl.append([int(x) for x in chunks[1:]])
                else:
                    continue

    txl = np.array(txl)
    rxl = np.array(rxl)
    return txl, rxl

def save_radarcube(radarcube:np.array, save_path:Path)->None:
    # save as binary file
    if isinstance(radarcube, th.Tensor):
        radarcube = radarcube.detach().cpu().numpy()
    radarcube = radarcube.astype(np.float32)
    radarcube.tofile(save_path)
    return

def load_radar_data(radar_config, radar_path:Path):
    loaded_data = np.fromfile(radar_path, dtype = "int16")
    # print("loaded_data", loaded_data.shape)
    # print(radar_config.numTxChan, radar_config.numRxChan,radar_config.numChirpsPerFrame, radar_config.numAdcSamples)
    # loaded_data_numpy_adc = loaded_data.reshape((radar_config.numTxChan, radar_config.numRxChan, 
    #                                              radar_config.numChirpsPerFrame, radar_config.numAdcSamples, 2))
    # I = loaded_data_numpy_adc[:, :, :, :, 0]
    # Q = loaded_data_numpy_adc[:, :, :, :, 1]
    loaded_data_numpy_adc = loaded_data.reshape((
        radar_config.numChirpsPerFrame,
        radar_config.numTxChan,
        radar_config.numRxChan,
        radar_config.numAdcSamples,
        2
    ))
    Q = loaded_data_numpy_adc[:, :, :, :, 0]
    I = loaded_data_numpy_adc[:, :, :, :, 1]
    loaded_data_numpy_adc= I + 1j * Q
    loaded_data_numpy_adc = loaded_data_numpy_adc.transpose(1, 2, 0, 3)  # (Tx, Rx, Chirp, Sample)
    loaded_data_numpy_adc -= np.mean(loaded_data_numpy_adc)

    return loaded_data_numpy_adc

def _subproc_process_radar(params):
    """
    Process the radar data in a subprocess.
    Args:
        params (EasyDict): Parameters for processing the radar data.
    Returns:
        None
    """
    adc_files = params.adc_files
    out_dir = params.out_dir
    seq_dir = params.seq_dir
    radar_config = params.radar_config
    tx_array = params.tx_array
    rx_array = params.rx_array

    # get radar index
    index_file = Path(seq_dir / "single_chip" / "adc_samples" / "radar_index_sequence.txt")
    with open(index_file, 'r') as f:
        rindex = f.readlines()
    rindex = [int(i) for i in rindex]
    print(f"Found {len(rindex)} overlapping time stamps of lidar and radar")

    # ####### debug #######
    # import shutil
    # print(f"Delete the out dir {out_dir}")
    # if out_dir.exists():
    #     shutil.rmtree(out_dir)
    #     print(f"Delete the out dir {out_dir}")
    # ######## debug #######

    for i, index in tqdm(enumerate(rindex)):
        adc_file = adc_files[index]
        adc_data = load_radar_data(radar_config, adc_file)     # (Tx, Rx, Chirp, Sample)
        RAEmap = RAEIVVmap(adc_data, radar_config, tx_array, rx_array)  #(range, azimuth, elevation, 3)
        # print(f"Processed radar file {adc_file.name} with shape {RAEmap.shape}")

        # save radarcube
        out_dir_i = out_dir / f"{i:04d}.bin"
        save_radarcube(RAEmap, out_dir_i)


def main():
    args = arg_parser()
    with open(args.config, 'r') as config_file:
        config = yaml.load(config_file, yaml.FullLoader)
    config = EasyDict(config)
    print(config)

    dataset_dir = Path(config.root_dir)
    out_base_dir = Path(config.output_dir)
    # sequence_dirs = [d for d in dataset_dir.iterdir() if d.is_dir() and d.name not in EXCLUDE_DIR_NAMES]
    sequence_dirs = [d for d in dataset_dir.iterdir() if d.is_dir() and d.name not in EXCLUDE_DIR_NAMES and (d / "single_chip" / "adc_samples" / "data").exists()]
    print(f"Found {len(sequence_dirs)} sequences in {dataset_dir}")

    params_list = []
    for seq_dir in (sequence_dirs):
        if args.mode == "sc":
            adc_dir = seq_dir / "single_chip" / "adc_samples" / "data"
            adc_files = list(adc_dir.glob("*.bin"))
            adc_files.sort(key=lambda x: int(x.stem.split("_")[-1]))
            # out_dir = out_base_dir / seq_dir.name / "single_chip" / "radarcube_upsample"
            out_dir = out_base_dir / seq_dir.name / "single_chip" / "radarcube_raw"
            ensure_path_exists(out_dir)
            print(f"Found {len(adc_files)} radar files in {seq_dir.name}")

            # read radar config
            radar_config_file_path = config.single_chip_mode.radar.config
            with open(radar_config_file_path, 'r', encoding="utf-8") as fid:
                radar_config = EasyDict(yaml.load(fid, Loader=yaml.FullLoader))  
            radar_config.chirpRampTime = radar_config.SamplePerChripUp / radar_config.Fs
            radar_config.chirpBandwidth = radar_config.Kr * radar_config.chirpRampTime
            radar_config.max_range = (3e8 * radar_config.chirpRampTime * radar_config.Fs) / (2 * radar_config.chirpBandwidth)
            print(f"Radar config: {radar_config}")

            # get antenna array
            antenna_file_path = config.single_chip_mode.radar.antenna_file_path
            tx_array, rx_array = antenna_array(antenna_file_path)


            # init params
            params = EasyDict()
            params.adc_files = adc_files
            params.out_dir = out_dir
            params.seq_dir = seq_dir
            params.radar_config = radar_config
            params.tx_array = tx_array
            params.rx_array = rx_array
            params_list.append(params)

        elif args.mode == "cc":
            NotImplemented  
        
    imap_tqdm(
        _subproc_process_radar,
        params_list,
        processes=config.num_workers,
        desc="Processing radar data",
    )

if __name__ == "__main__":
    main()
    