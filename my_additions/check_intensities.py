import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt


files_paths = [
    "floor0",
    "floor1",
    "floor2",
    "floor3",
    "parking1",
    "parking21",
    "parking22",
    "parkingoutdoor",
    ]

# Store per-file stats
all_max = {}
all_min = {}
all_mean = {}
sum_max = 0
sum_min = 0
sum_mean = 0
count = 0

for file in files_paths:
    cube_dir = Path(f'/home/federico/WayOut/RaLD_clean/processed/{file}/single_chip/radarcube_raw')
    files = sorted(cube_dir.glob('*.bin'), key=lambda x: int(x.stem.split('_')[-1]) if '_' in x.stem else int(x.stem))[:200]

    print(f"Considering file {file}")

    max_intensities = np.array([])
    min_intensities = np.array([])
    mean_intensities = np.array([])
    for f in files:
        cube = np.fromfile(f, dtype=np.float32)
        max_intensities = np.append(max_intensities, cube.max())
        min_intensities = np.append(min_intensities, cube.min())
        mean_intensities = np.append(mean_intensities, cube.mean())

    all_max[file] = max_intensities
    all_min[file] = min_intensities
    all_mean[file] = mean_intensities

    print(f"Max intensities: {max_intensities.mean()}")
    sum_max += max_intensities.sum()
    print(f"Min intensities: {min_intensities.mean()}")
    sum_min += min_intensities.sum()
    print(f"Mean intensities: {mean_intensities.mean()}")
    sum_mean += mean_intensities.sum()
    count += len(max_intensities)

# Plot the results
color_map = plt.cm.get_cmap('tab10', len(files_paths))

fig, axes = plt.subplots(1, 3, figsize=(12, 6))
titles = ['Max Intensities', 'Min Intensities', 'Mean Intensities']
data_dicts = [all_max, all_min, all_mean]

for ax, title, data_dict in zip(axes, titles, data_dicts):
    for i, file in enumerate(files_paths):
        ax.hist(data_dict[file], bins=20, color=color_map(i), alpha=0.7, label=file)
        ax.axvline(data_dict[file].mean(), color=color_map(i), linestyle='dashed', linewidth=3)
    ax.set_title(title)

# print average max, min, mean across all files
print(f"Average max intensity across all files: {sum_max / count}")
print(f"Average min intensity across all files: {sum_min / count}")
print(f"Average mean intensity across all files: {sum_mean / count}")

axes[0].legend(fontsize=6, loc='upper right')
plt.tight_layout()
plt.show()