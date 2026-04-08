#!/usr/bin/env python3
import rclpy
from rclpy.serialization import deserialize_message
import rosbag2_py
from radar_common_ros_msgs.msg import XWRRadarRawFrame
from sensor_msgs.msg import PointCloud2
import sensor_msgs_py.point_cloud2 as pc2
from array import array
import os
import sys
import bisect
import tqdm
import numpy as np

# RFBeam waveform parameters (mode 7)
N_TX      = 3
N_RX      = 4
N_CHIRPS  = 32
N_SAMPLES = 128

bag_path  = sys.argv[1]
out_dir   = sys.argv[2]
max_frames = int(sys.argv[3]) if len(sys.argv) > 3 else None

folder_name = os.path.basename(bag_path).replace('.mcap', '')
out_dir = os.path.join(out_dir, folder_name)

os.makedirs(out_dir + '/single_chip/adc_samples/data', exist_ok=True)
os.makedirs(out_dir + '/lidar/pointclouds', exist_ok=True)

reader = rosbag2_py.SequentialReader()
storage_options = rosbag2_py.StorageOptions(uri=bag_path, storage_id='mcap')
converter_options = rosbag2_py.ConverterOptions('', '')
reader.open(storage_options, converter_options)

# First pass: collect all messages separated by topic
radar_frames = []
lidar_frames = []

while reader.has_next():
    topic, data, t = reader.read_next()
    if topic == '/radar_rf_beam/frames':  # update topic name if different
        radar_frames.append((t, data))
    elif topic == '/lidar_3d_points':
        lidar_frames.append((t, data))

print(f'Found {len(radar_frames)} radar frames and {len(lidar_frames)} lidar frames')

if max_frames is not None:
    radar_frames = radar_frames[:max_frames]
    print(f'Limiting to {max_frames} frames')

# Write lidar frames
lidar_timestamps = []
lidar_ts_file = open(out_dir + '/lidar/timestamps.txt', 'w')
for lidar_idx, (t, data) in enumerate(tqdm.tqdm(lidar_frames, desc='Lidar')):
    msg = deserialize_message(data, PointCloud2)
    ts = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
    lidar_timestamps.append(ts)
    lidar_ts_file.write('%6f\n' % ts)

    points = pc2.read_points(msg, skip_nans=True, field_names=('x', 'y', 'z', 'intensity'))
    cloud_file = open(out_dir + '/lidar/pointclouds/lidar_pointcloud_' + str(lidar_idx) + '.bin', 'wb')
    for point in points:
        arr = array('f', point)
        arr.tofile(cloud_file)
    cloud_file.close()

lidar_ts_file.close()

# Compute radar timestamps
radar_timestamps = [
    (deserialize_message(data, XWRRadarRawFrame).header.stamp.sec +
     deserialize_message(data, XWRRadarRawFrame).header.stamp.nanosec * 1e-9)
    for _, data in radar_frames
]

# radar_index_sequence.txt: one entry per radar frame pointing to itself
radar_index_seq_file = open(out_dir + '/single_chip/adc_samples/radar_index_sequence.txt', 'w')
for i in range(len(radar_frames)):
    radar_index_seq_file.write('%d\n' % i)
radar_index_seq_file.close()

# Write radar frames and nearest lidar index
radar_ts_file = open(out_dir + '/single_chip/adc_samples/timestamps.txt', 'w')
lidar_index_seq_file = open(out_dir + '/lidar/lidar_index_sequence.txt', 'w')

for radar_idx, (t, data) in enumerate(tqdm.tqdm(radar_frames, desc='Radar')):
    msg = deserialize_message(data, XWRRadarRawFrame)
    ts = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
    radar_ts_file.write('%6f\n' % ts)

    # Find nearest lidar frame
    pos = bisect.bisect_left(lidar_timestamps, ts)
    if pos == 0:
        nearest_lidar_idx = 0
    elif pos >= len(lidar_timestamps):
        nearest_lidar_idx = len(lidar_timestamps) - 1
    else:
        before = lidar_timestamps[pos - 1]
        after  = lidar_timestamps[pos]
        nearest_lidar_idx = pos - 1 if abs(ts - before) <= abs(ts - after) else pos
    lidar_index_seq_file.write('%d\n' % nearest_lidar_idx)

    # RFBeam ADC shape: (n_chirps, n_tx, n_rx, n_samples, 2)
    # Transpose to TI convention: (n_tx, n_rx, n_chirps, n_samples, 2)
    frame = np.frombuffer(bytes(msg.data), dtype=np.int16)
    frame = frame.reshape(N_CHIRPS, N_TX, N_RX, N_SAMPLES, 2)
    frame = frame.transpose(1, 2, 0, 3, 4)  # → (n_tx, n_rx, n_chirps, n_samples, 2)
    frame = np.ascontiguousarray(frame)

    raw_file = open(out_dir + '/single_chip/adc_samples/data/frame_' + str(radar_idx) + '.bin', 'wb')
    frame.tofile(raw_file)
    raw_file.close()

radar_ts_file.close()
lidar_index_seq_file.close()
print(f'Extracted {len(radar_frames)} radar frames and {len(lidar_frames)} lidar frames')