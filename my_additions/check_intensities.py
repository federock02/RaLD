import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

# files_paths = ["12_21_2020_ec_hallways_run1",
#                 "2_23_2021_edgar_army_run5",
#                 "13_03_26_ground_floor_1",
#                 "13_03_26_ground_floor_2",
#                 "13_03_26_office",
#                 "13_03_26_office_1"
#             ]

files_paths = ["2_radars_test_18_03_0/rf",
              "2_radars_test_18_03_1/rf"
            ]

# files_paths = ["12_21_2020_ec_hallways_run1",
#                 "2_23_2021_edgar_army_run5"]

# Store per-file stats
all_max = {}
all_min = {}
all_mean = {}

for file in files_paths:
    # cube_dir = Path(f'/home/federico/WayOut/RaLD/processed_coloradar/{file}/single_chip/radarcube_raw')
    cube_dir = Path(f'/home/federico/WayOut/RaLD/processed_rfbeam/{file}/single_chip/radarcube_raw')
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
    print(f"Min intensities: {min_intensities.mean()}")
    print(f"Mean intensities: {mean_intensities.mean()}")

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

axes[0].legend(fontsize=6, loc='upper right')
plt.tight_layout()
plt.show()