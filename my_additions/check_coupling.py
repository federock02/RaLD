import numpy as np
from pathlib import Path

for seq, label in [
    ('/home/federico/WayOut/RaLD/processed_coloradar/12_21_2020_ec_hallways_run1/single_chip/radarcube_raw', 'ColoRadar'),
    ('/home/federico/WayOut/RaLD/processed_coloradar/ec_hallways_run1/single_chip/radarcube_raw', 'ColoRadar_pure'),
    ('/home/federico/WayOut/RaLD/processed_coloradar/13_03_26_ground_floor_1/single_chip/radarcube_raw', 'Yours'),
]:
    files = sorted(Path(seq).glob('*.bin'), key=lambda x: int(x.stem))[:100]
    shape = (128, 8, 2, 3)
    stack = np.stack([np.fromfile(f, dtype=np.float32).reshape(shape)[:, :, :, 0] for f in files])
    # stack shape: (100, 128, 8, 2) — intensity only

    mean_per_bin = stack.mean(axis=0)   # (128, 8, 2) — static component
    std_per_bin  = stack.std(axis=0)    # (128, 8, 2) — dynamic component

    # ratio: high value = bin is dominated by static artifact
    ratio = mean_per_bin / (std_per_bin + 1e-6)

    print(f'\n{label}:')
    print(f'  mean intensity (avg over bins): {mean_per_bin.mean():.3f}')
    print(f'  std  intensity (avg over bins): {std_per_bin.mean():.3f}')
    print(f'  static/dynamic ratio: mean={ratio.mean():.2f} max={ratio.max():.2f}')
    print(f'  top 5 most static range bins: {np.argsort(mean_per_bin.mean(axis=(1,2)))[-5:][::-1]}')