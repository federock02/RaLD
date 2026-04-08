from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore, get_types_from_msg
from array import array
import math
import os
import sys
import bisect
import struct
import tqdm
import argparse

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='Convert ROS2 mcap bag to ColoRadar dataset format')
    parser.add_argument('bag_path', type=str, help='Path to input .mcap file')
    parser.add_argument('out_dir', type=str, help='Base output directory')
    parser.add_argument('--max-frames', type=int, default=None)
    parser.add_argument('--radar-topic', type=str, default='/dca_node/data_cube')
    parser.add_argument('--lidar-topic', type=str, default='/os1_cloud_node/points')
    args = parser.parse_args()

    folder_name = os.path.basename(args.bag_path).replace('.mcap', '')
    out_dir = os.path.join(args.out_dir, folder_name)

    os.makedirs(out_dir + '/single_chip/adc_samples/data', exist_ok=True)
    os.makedirs(out_dir + '/lidar/pointclouds', exist_ok=True)

    typestore = get_typestore(Stores.LATEST)

    with Reader(args.bag_path) as reader:

        # Register custom message types from definitions embedded in the bag
        custom_types = {}
        for conn in reader.connections:
            try:
                custom_types.update(get_types_from_msg(conn.msgdef.data, conn.msgtype))
            except Exception:
                pass
        if custom_types:
            typestore.register(custom_types)

        radar_conns = [c for c in reader.connections if c.topic == args.radar_topic]
        lidar_conns = [c for c in reader.connections if c.topic == args.lidar_topic]

        if not radar_conns:
            print(f'ERROR: radar topic {args.radar_topic} not found in bag')
            sys.exit(1)
        if not lidar_conns:
            print(f'ERROR: lidar topic {args.lidar_topic} not found in bag')
            sys.exit(1)

        radar_frames = []  # (timestamp_sec, msg)
        lidar_frames = []  # (timestamp_sec, msg)

        print('Reading bag...')
        for conn, t, rawdata in tqdm.tqdm(reader.messages(connections=radar_conns + lidar_conns)):
            msg = typestore.deserialize_cdr(rawdata, conn.msgtype)
            ts = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            if conn.topic == args.radar_topic:
                radar_frames.append((ts, msg))
            else:
                lidar_frames.append((ts, msg))

    print(f'Found {len(radar_frames)} radar frames and {len(lidar_frames)} lidar frames')

    if args.max_frames is not None:
        radar_frames = radar_frames[:args.max_frames]
        print(f'Limiting to {args.max_frames} radar frames')

    # Write lidar frames
    lidar_timestamps = []
    lidar_ts_file = open(out_dir + '/lidar/timestamps.txt', 'w')
    for lidar_idx, (ts, msg) in enumerate(tqdm.tqdm(lidar_frames, desc='Writing lidar')):
        lidar_timestamps.append(ts)
        lidar_ts_file.write('%6f\n' % ts)

        field_offsets = {f.name: f.offset for f in msg.fields}
        point_step = msg.point_step
        n_points = msg.width * msg.height

        cloud_file = open(out_dir + '/lidar/pointclouds/lidar_pointcloud_' + str(lidar_idx) + '.bin', 'wb')
        raw = bytes(msg.data)
        for i in range(n_points):
            base = i * point_step
            x = struct.unpack_from('f', raw, base + field_offsets['x'])[0]
            y = struct.unpack_from('f', raw, base + field_offsets['y'])[0]
            z = struct.unpack_from('f', raw, base + field_offsets['z'])[0]
            intensity = struct.unpack_from('f', raw, base + field_offsets['intensity'])[0]
            if math.isnan(x) or math.isnan(y) or math.isnan(z):
                continue
            array('f', [x, y, z, intensity]).tofile(cloud_file)
        cloud_file.close()

    lidar_ts_file.close()

    # Radar index sequence (identity mapping)
    with open(out_dir + '/single_chip/adc_samples/radar_index_sequence.txt', 'w') as f:
        for i in range(len(radar_frames)):
            f.write('%d\n' % i)

    # Write radar frames and nearest lidar index per radar frame
    radar_ts_file = open(out_dir + '/single_chip/adc_samples/timestamps.txt', 'w')
    lidar_index_seq_file = open(out_dir + '/lidar/lidar_index_sequence.txt', 'w')

    for radar_idx, (ts, msg) in enumerate(tqdm.tqdm(radar_frames, desc='Writing radar')):
        radar_ts_file.write('%6f\n' % ts)

        pos = bisect.bisect_left(lidar_timestamps, ts)
        if pos == 0:
            nearest_lidar_idx = 0
        elif pos >= len(lidar_timestamps):
            nearest_lidar_idx = len(lidar_timestamps) - 1
        else:
            before = lidar_timestamps[pos - 1]
            after = lidar_timestamps[pos]
            nearest_lidar_idx = pos - 1 if abs(ts - before) <= abs(ts - after) else pos

        lidar_index_seq_file.write('%d\n' % nearest_lidar_idx)

        raw_file = open(out_dir + '/single_chip/adc_samples/data/frame_' + str(radar_idx) + '.bin', 'wb')
        array('h', msg.samples).tofile(raw_file)
        raw_file.close()

    radar_ts_file.close()
    lidar_index_seq_file.close()

    print(f'Done. Wrote {len(radar_frames)} radar frames and {len(lidar_frames)} lidar frames to {out_dir}')