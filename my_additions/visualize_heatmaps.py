import sys

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from mpl_toolkits.mplot3d import Axes3D  # noqa

SEQ_DIR = Path('/home/federico/WayOut/RaLD/processed_coloradar/13_03_26_office_1')
SEQ_DIR = Path('/home/federico/WayOut/RaLD/processed_coloradar/13_03_26_ground_floor_2')
# SEQ_DIR = Path('/home/federico/WayOut/RaLD/processed_coloradar/12_21_2020_ec_hallways_run1')
SEQ_DIR = Path('/home/federico/WayOut/RaLD/processed_coloradar/13_03_26_ground_floor')
# SEQ_DIR = Path('/home/federico/WayOut/RaLD/processed_coloradar/ec_hallways_run1')
SEQ_DIR = Path('/home/federico/WayOut/RaLD/processed_rfbeam/rf_beam_rec_0')

# SEQ_DIR2 = Path('/home/federico/WayOut/RaLD/processed_coloradar/ec_hallways_run1')

if len(sys.argv) > 1:
    SEQ_DIR = Path(sys.argv[1])
    print(f'Using radar data from: {SEQ_DIR}')


RADAR_DIR = SEQ_DIR / 'single_chip/radarcube_high_res'
SHAPE = (128, 32, 16, 3)
# RADAR_DIR = SEQ_DIR / 'single_chip/radarcube_raw'
# SHAPE = (128, 8, 2, 3)
LIDAR_DIR = SEQ_DIR / 'lidar_sc'
# LIDAR_DIR = SEQ_DIR / 'single_chip/radar_cfar_low_thrd'
ELEVATION_SLICE = 0

radar_files = sorted(RADAR_DIR.glob('*.bin'), key=lambda x: int(x.stem))
# radar_files2 = sorted(RADAR_DIR2.glob('*.bin'), key=lambda x: int(x.stem))
lidar_files = sorted(LIDAR_DIR.glob('*.bin'), key=lambda x: int(x.stem))    
assert len(radar_files) == len(lidar_files), f'Mismatch: {len(radar_files)} radar vs {len(lidar_files)} lidar'

state = {'idx': 0}

fig = plt.figure(figsize=(18, 7))
ax_radar = fig.add_subplot(1, 2, 1)
ax_lidar = fig.add_subplot(1, 2, 2, projection='3d')

cb_radar = [None]

def polar_to_cartesian(pts):
    """pts: (N, 3) — (r, az_deg, el_deg) → (x, y, z)"""
    r   = pts[:, 0]
    az  = np.deg2rad(pts[:, 1])
    el  = np.deg2rad(pts[:, 2])
    x = r * np.cos(el) * np.sin(az)
    y = r * np.cos(el) * np.cos(az)
    z = r * np.sin(el)
    return x, y, z

def load_and_plot(idx):
    # --- radar heatmap ---
    print(f'Loading radar data from: {radar_files[idx]}')
    print(f"Radar file: {radar_files[idx]}")
    data = np.fromfile(radar_files[idx], dtype=np.float32).reshape(SHAPE)
    # data2 = np.fromfile(radar_files2[idx], dtype=np.float32).reshape(SHAPE)
    ra = data[:, :, ELEVATION_SLICE, 0]
    # ra2 = data2[:, :, ELEVATION_SLICE, 0]
    # ra = ra - ra2  # simple background subtraction to highlight dynamic objects
    ax_radar.clear()
    im = ax_radar.imshow(ra, aspect='auto', origin='lower', vmin=-2.5, vmax=45)
    ax_radar.set_title(f'Radar R-A slice  [{idx+1}/{len(radar_files)}]  {radar_files[idx].name}')
    ax_radar.set_xlabel('Azimuth bin')
    ax_radar.set_ylabel('Range bin')
    if cb_radar[0] is None:
        cb_radar[0] = fig.colorbar(im, ax=ax_radar, fraction=0.046, pad=0.04)
    else:
        cb_radar[0].update_normal(im)

    # --- lidar 3d ---
    pts = np.fromfile(lidar_files[idx], dtype=np.float32).reshape(-1, 3)
    # Rotate LiDAR points 90° ccw around z-axis to match radar's perspective
    rotation_matrix = np.array([[0, -1, 0],
                                [1,  0, 0],
                                [0,  0, 1]])
    pts = pts @ rotation_matrix.T
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    ax_lidar.clear()
    ax_lidar.scatter(x, y, z, s=0.5, c=z, cmap='RdYlGn', alpha=0.7)
    ax_lidar.set_title(f'LiDAR 3D  {lidar_files[idx].name}')
    ax_lidar.set_xlabel('x [m]')
    ax_lidar.set_ylabel('y [m]')
    ax_lidar.set_zlabel('z [m]')

    fig.canvas.draw()

def on_key(event):
    if event.key == 'right':
        state['idx'] = (state['idx'] + 1) % len(radar_files)
    elif event.key == 'left':
        state['idx'] = (state['idx'] - 1) % len(radar_files)
    else:
        return
    load_and_plot(state['idx'])

fig.canvas.mpl_connect('key_press_event', on_key)
load_and_plot(0)
plt.tight_layout()
plt.show()