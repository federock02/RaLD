import numpy as np
from pathlib import Path

# --- Config ---
RANGE_MAX  = 15.999   # m
NR, NA, NE = 128, 8, 2
SHAPE      = (NR, NA, NE, 3)
range_res  = RANGE_MAX / NR
cfar_density = 100

az_bins_deg = np.linspace(-90, 90, NA)
el_bins_deg = np.linspace(-20, 20, NE)

BASE = Path('/home/federico/WayOut/RaLD/synthetic_data/synthetic_1')
RADAR_DIR = BASE / 'single_chip/radarcube_raw'
CFAR_DIR  = BASE / 'single_chip/radar_cfar_low_thrd'
LIDAR_DIR = BASE / 'lidar_sc'
ADC_DIR   = BASE / 'single_chip/adc_samples'

for d in [RADAR_DIR, CFAR_DIR, LIDAR_DIR, ADC_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ============================================================
# Helpers — radar
# ============================================================

def make_empty_cube():
    return np.zeros(SHAPE, dtype=np.float32)


def place_peak(cube, r_m, az_deg, el_deg, intensity=40.0,
               r_sigma=1.5, a_sigma=1.0, e_sigma=0.5):
    r_bin = r_m / range_res
    a_bin = (az_deg + 90) / 180 * (NA - 1)
    e_bin = (el_deg + 20) / 40  * (NE - 1)
    gr = np.exp(-0.5 * ((np.arange(NR) - r_bin) / r_sigma) ** 2)
    ga = np.exp(-0.5 * ((np.arange(NA) - a_bin) / a_sigma) ** 2)
    ge = np.exp(-0.5 * ((np.arange(NE) - e_bin) / e_sigma) ** 2)
    cube[:, :, :, 0] += intensity * np.einsum('r,a,e->rae', gr, ga, ge)
    return cube


def make_dense_cfar(scene_pts, n_background=5000):
    """Add background CFAR points across full FOV to match ColoRadar density."""
    bg = []
    for _ in range(n_background):
        r  = np.random.uniform(0.75, 15.0)
        az = np.random.uniform(-89, 89)
        el = np.random.uniform(-19, 19)
        bg.append((r, az, el))
    return scene_pts + bg


def save_cube(cube, path):
    cube = add_realistic_noise(cube)
    cube = add_realistic_mask(cube)
    crop_low_bins  = int(NR * 0.05)  # = 6 bins
    crop_high_bins = int(NR * 0.05)  # = 6 bins
    cube[:crop_low_bins,  :, :, 0] = 0
    cube[-crop_high_bins:, :, :, 0] = 0
    cube.astype(np.float32).tofile(path)


def save_cfar(points_rae, path):
    """points_rae: list of (r_m, az_deg, el_deg)"""
    np.array(points_rae, dtype=np.float32).tofile(path)


# ============================================================
# Helpers — lidar (cartesian, saved as (N,3) float32)
# ============================================================

def polar_to_cart(r, az_deg, el_deg):
    az  = np.deg2rad(az_deg)
    el  = np.deg2rad(el_deg)
    x = r * np.cos(el) * np.cos(az)
    y = r * np.cos(el) * np.sin(az)
    z = r * np.sin(el)
    return x, y, z


def make_wall_points(r_m, az_range, el_range, n_az=40, n_el=20):
    """Flat wall at fixed range, spanning az_range and el_range in degrees."""
    pts = []
    for az in np.linspace(az_range[0], az_range[1], n_az):
        for el in np.linspace(el_range[0], el_range[1], n_el):
            x, y, z = polar_to_cart(r_m, az, el)
            pts.append([x, y, z])
    return pts


def make_side_wall_points(az_deg, r_range, el_range, n_r=40, n_el=20):
    """Vertical wall at fixed azimuth, spanning r_range and el_range."""
    pts = []
    for r in np.linspace(r_range[0], r_range[1], n_r):
        for el in np.linspace(el_range[0], el_range[1], n_el):
            x, y, z = polar_to_cart(r, az_deg, el)
            pts.append([x, y, z])
    return pts


def save_lidar(points, path):
    np.array(points, dtype=np.float32).tofile(path)


def add_noise(cube, noise_mean=1.0, noise_std=0.6):
    """Add realistic background clutter matching ColoRadar statistics."""
    noise = np.random.normal(noise_mean, noise_std, cube[:,:,:,0].shape)
    noise = np.clip(noise, 0, None)
    cube[:,:,:,0] += noise
    return cube

def add_realistic_noise(cube, target_mean=9.619, target_std=8.383):
    """Add noise matching ColoRadar's intensity statistics."""
    # ColoRadar distribution is roughly half-normal (clipped at 0)
    # Use lognormal to approximate it
    noise = np.random.normal(target_mean * 0.7, target_std * 0.5, cube[:,:,:,0].shape)
    noise = np.clip(noise, 0, None)
    cube[:,:,:,0] += noise
    return cube

def add_realistic_mask(cube, frac_valid=0.858):
    """Add validity mask matching ColoRadar statistics."""
    mask = (np.random.random(cube[:,:,:,2].shape) < frac_valid).astype(np.float32)
    cube[:,:,:,2] = mask
    return cube

# ============================================================
# SCENE 0: Infinite vertical wall at 9m, all azimuths
# ============================================================
cube = make_empty_cube()
for az in az_bins_deg:
    for el in el_bins_deg:
        place_peak(cube, r_m=9.0, az_deg=az, el_deg=el,
                   intensity=40.0, a_sigma=0.6)
save_cube(cube, RADAR_DIR / '0000.bin')

scene_cfar = [(5.0, az, el)
        for az in np.linspace(-80, 80, cfar_density)
        for el in np.linspace(-18, 18, cfar_density)]
cfar = make_dense_cfar(scene_cfar)
save_cfar(cfar, CFAR_DIR / '0000.bin')

lidar_pts = make_wall_points(r_m=9.0, az_range=(-85, 85),
                              el_range=(-18, 18), n_az=60, n_el=30)
save_lidar(lidar_pts, LIDAR_DIR / '0000.bin')

print('Scene 0 done — wall at 9m')


# ============================================================
# SCENE 1: Box at 3m, ±20° azimuth, all elevations
# ============================================================
cube = make_empty_cube()
for az in np.linspace(-20, 20, 5):
    for el in el_bins_deg:
        place_peak(cube, r_m=3.0, az_deg=az, el_deg=el,
                   intensity=40.0, a_sigma=0.8)
save_cube(cube, RADAR_DIR / '0001.bin')

scene_cfar = [(3.0, az, el)
        for az in np.linspace(-20, 20, cfar_density)
        for el in np.linspace(-18, 18, cfar_density)]
cfar = make_dense_cfar(scene_cfar)
save_cfar(cfar, CFAR_DIR / '0001.bin')

lidar_pts = make_wall_points(r_m=3.0, az_range=(-20, 20),
                              el_range=(-18, 18), n_az=30, n_el=20)
save_lidar(lidar_pts, LIDAR_DIR / '0001.bin')

print('Scene 1 done — box face at 3m')


# ============================================================
# SCENE 2: End of corridor
#           front wall at 4m (±15° az), side walls at ±30°
# ============================================================
cube = make_empty_cube()
# Front wall
for az in np.linspace(-15, 15, 4):
    for el in el_bins_deg:
        place_peak(cube, r_m=4.0, az_deg=az, el_deg=el, intensity=40.0)
# Left wall
for r in np.linspace(1.0, 4.0, 10):
    for el in el_bins_deg:
        place_peak(cube, r_m=r, az_deg=-30.0, el_deg=el,
                   intensity=35.0, r_sigma=1.0, a_sigma=0.6)
# Right wall
for r in np.linspace(1.0, 4.0, 10):
    for el in el_bins_deg:
        place_peak(cube, r_m=r, az_deg=30.0, el_deg=el,
                   intensity=35.0, r_sigma=1.0, a_sigma=0.6)
save_cube(cube, RADAR_DIR / '0002.bin')

scene_cfar = (
    [(4.0, az, el) for az in np.linspace(-15, 15, cfar_density)  for el in np.linspace(-18, 18, cfar_density)] +
    [(r, -30.0, el) for r in np.linspace(1.0, 4.0, cfar_density) for el in np.linspace(-18, 18, cfar_density)] +
    [(r,  30.0, el) for r in np.linspace(1.0, 4.0, cfar_density) for el in np.linspace(-18, 18, cfar_density)]
)
cfar = make_dense_cfar(scene_cfar)
save_cfar(cfar, CFAR_DIR / '0002.bin')

lidar_pts = (
    make_wall_points(r_m=4.0, az_range=(-15, 15),
                     el_range=(-18, 18), n_az=20, n_el=20) +
    make_side_wall_points(az_deg=-30.0, r_range=(1.0, 4.0),
                          el_range=(-18, 18), n_r=30, n_el=20) +
    make_side_wall_points(az_deg=30.0,  r_range=(1.0, 4.0),
                          el_range=(-18, 18), n_r=30, n_el=20)
)
save_lidar(lidar_pts, LIDAR_DIR / '0002.bin')

print('Scene 2 done — corridor end')


# ============================================================
# SCENE 3: Two parallel walls (open corridor, no end)
#           side walls at ±25°, full range
# ============================================================
cube = make_empty_cube()
for r in np.linspace(0.5, 9.5, 20):
    for el in el_bins_deg:
        place_peak(cube, r_m=r, az_deg=-25.0, el_deg=el,
                   intensity=35.0, r_sigma=1.0, a_sigma=0.6)
        place_peak(cube, r_m=r, az_deg=25.0,  el_deg=el,
                   intensity=35.0, r_sigma=1.0, a_sigma=0.6)
save_cube(cube, RADAR_DIR / '0003.bin')

scene_cfar = (
    [(r, -25.0, el) for r in np.linspace(0.5, 9.5, cfar_density) for el in np.linspace(-18, 18, cfar_density)] +
    [(r,  25.0, el) for r in np.linspace(0.5, 9.5, cfar_density) for el in np.linspace(-18, 18, cfar_density)]
)
cfar = make_dense_cfar(scene_cfar)
save_cfar(cfar, CFAR_DIR / '0003.bin')

lidar_pts = (
    make_side_wall_points(az_deg=-25.0, r_range=(0.5, 9.5),
                          el_range=(-18, 18), n_r=50, n_el=20) +
    make_side_wall_points(az_deg=25.0,  r_range=(0.5, 9.5),
                          el_range=(-18, 18), n_r=50, n_el=20)
)
save_lidar(lidar_pts, LIDAR_DIR / '0003.bin')

print('Scene 3 done — open corridor')


# ============================================================
# SCENE 4: Single point target at (3m, 0°, 0°)
# ============================================================
cube = make_empty_cube()
place_peak(cube, r_m=3.0, az_deg=0.0, el_deg=0.0,
           intensity=45.0, r_sigma=1.0, a_sigma=0.8, e_sigma=0.5)
save_cube(cube, RADAR_DIR / '0004.bin')

scene_cfar = [(3.0, 0.0, 0.0)]
cfar = make_dense_cfar(scene_cfar)
save_cfar(cfar, CFAR_DIR / '0004.bin')

lidar_pts = [(3.0, 0.0, 0.0)]  # single point
save_lidar(lidar_pts, LIDAR_DIR / '0004.bin')

print('Scene 4 done — single point target')


# ============================================================
# SCENE 5: Empty scene (noise only)
# ============================================================
cube = make_empty_cube()
save_cube(cube, RADAR_DIR / '0005.bin')

# Need at least one point to avoid aug_query_helper crash
scene_cfar = [(7.5, 0.0, 0.0)]  # single dummy point straight ahead
cfar = make_dense_cfar(scene_cfar)
save_cfar(cfar, CFAR_DIR / '0005.bin')

lidar_pts = [(7.5, 0.0, 0.0)]  # single dummy lidar point
save_lidar(lidar_pts, LIDAR_DIR / '0005.bin')

print('Scene 5 done — empty scene with noise only')


# ============================================================
# Index files
# ============================================================
n_frames = 5

with open(ADC_DIR / 'radar_index_sequence.txt', 'w') as f:
    for i in range(n_frames):
        f.write(f'{i}\n')

with open(ADC_DIR / 'timestamps.txt', 'w') as f:
    for i in range(n_frames):
        f.write(f'{i * 0.130000}\n')

# lidar index sequence — each radar frame maps to same index lidar frame
lidar_adc_dir = BASE / 'lidar'
lidar_adc_dir.mkdir(parents=True, exist_ok=True)
with open(lidar_adc_dir / 'lidar_index_sequence.txt', 'w') as f:
    for i in range(n_frames):
        f.write(f'{i}\n')

with open(lidar_adc_dir / 'timestamps.txt', 'w') as f:
    for i in range(n_frames):
        f.write(f'{i * 0.130000}\n')

# ============================================================
# Also generate radarcube_high_res (128, 32, 16, 3)
# upsampled version of the same scenes
# ============================================================
from scipy.ndimage import zoom

NR_H, NA_H, NE_H = 128, 32, 16
SHAPE_H = (NR_H, NA_H, NE_H, 3)

RADAR_HIGH_DIR = BASE / 'single_chip/radarcube_high_res'
RADAR_HIGH_DIR.mkdir(parents=True, exist_ok=True)

def upsample_cube(cube_low):
    """Upsample (128,8,2,3) → (128,32,16,3) using trilinear zoom per channel."""
    cube_high = np.zeros(SHAPE_H, dtype=np.float32)
    zoom_factors = (
        NR_H / NR,
        NA_H / NA,
        NE_H / NE,
    )
    for ch in range(3):
        cube_high[:, :, :, ch] = zoom(cube_low[:, :, :, ch],
                                      zoom_factors, order=1)  # bilinear
    return cube_high

raw_files = sorted(RADAR_DIR.glob('*.bin'), key=lambda x: int(x.stem))
for f in raw_files:
    cube_low  = np.fromfile(f, dtype=np.float32).reshape(NR, NA, NE, 3)
    cube_high = upsample_cube(cube_low)
    cube_high.astype(np.float32).tofile(RADAR_HIGH_DIR / f.name)
    print(f'Upsampled {f.name}: {cube_low.shape} → {cube_high.shape}')

print(f'\nHigh-res cubes saved to {RADAR_HIGH_DIR}')

print(f'\nAll done. {n_frames} synthetic scenes generated at:')
print(f'  {BASE}')