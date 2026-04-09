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

bag_paths = sys.argv[1]
out_dir_parent = sys.argv[2]
max_frames = int(sys.argv[3]) if len(sys.argv) > 3 else None

for subfolder in os.listdir(bag_paths):
    if subfolder.endswith('.mcap'):
        bag_path = os.path.join(bag_paths, subfolder)
        break
    else:
        for nested_subfolder in os.listdir(os.path.join(bag_paths, subfolder)):
            if nested_subfolder.endswith('.mcap'):
                bag_path = os.path.join(bag_paths, subfolder, nested_subfolder)
                break

    folder_name = os.path.basename(bag_path).replace('.mcap', '')[:-2]
    out_dir = os.path.join(out_dir_parent, folder_name.split('/')[-1])

    print(f'Processing bag: {bag_path}')
    print(f'Output directory: {out_dir}')

    os.makedirs(out_dir + '/single_chip/adc_samples/data', exist_ok=True)
    os.makedirs(out_dir + '/lidar/pointclouds', exist_ok=True)

    reader = rosbag2_py.SequentialReader()
    storage_options = rosbag2_py.StorageOptions(uri=bag_path, storage_id='mcap')
    converter_options = rosbag2_py.ConverterOptions('', '')
    reader.open(storage_options, converter_options)

    # First pass: collect all messages
    radar_frames = []
    lidar_frames = []

    while reader.has_next():
        topic, data, t = reader.read_next()
        if topic == '/radar_front/frames':
            radar_frames.append((t, data))
        elif topic == '/lidar_3d_points':
            lidar_frames.append((t, data))

    if max_frames is not None:
        radar_frames = radar_frames[:max_frames]

    # Deserialize lidar timestamps upfront for matching
    lidar_timestamps = [
        deserialize_message(data, PointCloud2).header.stamp.sec +
        deserialize_message(data, PointCloud2).header.stamp.nanosec * 1e-9
        for _, data in lidar_frames
    ]

    def nearest_idx(timestamps, query_ts):
        pos = bisect.bisect_left(timestamps, query_ts)
        if pos == 0:
            return 0
        if pos >= len(timestamps):
            return len(timestamps) - 1
        before, after = timestamps[pos - 1], timestamps[pos]
        return pos - 1 if abs(query_ts - before) <= abs(query_ts - after) else pos

    # Write radar frames and matched lidar frames with the same index
    radar_ts_file = open(out_dir + '/single_chip/adc_samples/timestamps.txt', 'w')
    lidar_ts_file = open(out_dir + '/lidar/timestamps.txt', 'w')
    radar_index_seq_file = open(out_dir + '/single_chip/adc_samples/radar_index_sequence.txt', 'w')
    lidar_index_seq_file = open(out_dir + '/lidar/lidar_index_sequence.txt', 'w')

    for idx, (t, data) in enumerate(tqdm.tqdm(radar_frames)):
        # --- Radar ---
        radar_msg = deserialize_message(data, XWRRadarRawFrame)
        ts = radar_msg.header.stamp.sec + radar_msg.header.stamp.nanosec * 1e-9
        radar_ts_file.write('%6f\n' % ts)
        radar_index_seq_file.write('%d\n' % idx)

        raw_file = open(out_dir + '/single_chip/adc_samples/data/frame_' + str(idx) + '.bin', 'wb')
        reordered = np.frombuffer(bytes(radar_msg.data), dtype=np.int16).reshape(-1, 4)[:, [0, 2, 1, 3]].tobytes()
        raw_file.write(reordered)
        raw_file.close()

        # --- Matched lidar ---
        lidar_idx = nearest_idx(lidar_timestamps, ts)
        lidar_msg = deserialize_message(lidar_frames[lidar_idx][1], PointCloud2)
        lidar_ts = lidar_msg.header.stamp.sec + lidar_msg.header.stamp.nanosec * 1e-9
        lidar_ts_file.write('%6f\n' % lidar_ts)
        lidar_index_seq_file.write('%d\n' % idx)  # output index == radar index

        points = pc2.read_points(lidar_msg, skip_nans=True, field_names=('x', 'y', 'z', 'intensity'))
        cloud_file = open(out_dir + '/lidar/pointclouds/lidar_pointcloud_' + str(idx) + '.bin', 'wb')
        for point in points:
            array('f', point).tofile(cloud_file)
        cloud_file.close()

    radar_ts_file.close()
    lidar_ts_file.close()
    radar_index_seq_file.close()
    lidar_index_seq_file.close()
    print(f'Extracted {len(radar_frames)} radar frames and {len(lidar_frames)} lidar frames')