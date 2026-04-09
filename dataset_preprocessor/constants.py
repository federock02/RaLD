from scipy.spatial.transform import Rotation
from scipy.spatial.transform import Slerp
import numpy as np

EXCLUDE_DIR_NAMES = ['calib']

BASED_TO_RADAR = {
    "translation": [0.423, -0.034, 0.465],
    "quaternion": [0.0, 0.0, 0.0, 1.0]
}
BASED_TO_LIDAR = {
    "translation": [0.265, 0.0, 0.537],
    "quaternion": [0.0, 0.0, 0.0, 1.0]
}

WAVELENGTH_TO_APERTURE_RATIO = 0.4972  # degrees
T_BASED_TO_RADAR = np.eye(4)
T_BASED_TO_RADAR[:3, :3] = Rotation.from_quat(BASED_TO_RADAR["quaternion"]).as_matrix()
T_BASED_TO_RADAR[:3, 3] = BASED_TO_RADAR["translation"]

T_BASED_TO_LIDAR = np.eye(4)
T_BASED_TO_LIDAR[:3, :3] = Rotation.from_quat(BASED_TO_LIDAR["quaternion"]).as_matrix()
T_BASED_TO_LIDAR[:3, 3] = BASED_TO_LIDAR["translation"]

# 4x4 rigid body transformation matrix from single-chip radar frame to lidar frame, obtained by T_radar_to_lidar = np.linalg.inv(T_based_to_radar) @ T_based_to_lidar
T_RADAR_TO_LIDAR = np.linalg.inv(T_BASED_TO_RADAR) @ T_BASED_TO_LIDAR

# The recorded attributes of lidar are:
# x, y, z, I (Intensity of the reflections)
NUMBER_RECORDING_ATTRIBUTES = 4