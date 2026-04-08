import sys
import os
import glob
import open3d as o3d
import numpy as np

CONFIGURATION = 3  # 0: side-by-side (X); 1: stack Y; 2: stack Z; 3: overlay

# Colors for each dataset
COLOR_A_PRED = None   # by_height
COLOR_A_GT   = [0.2, 0.8, 0.3]   # green
COLOR_B_PRED = None   # by_height
COLOR_B_GT   = [0.8, 0.4, 0.0]   # orange


def load_sorted_plys(folder, suffix=''):
    """Load all .ply files from folder, excluding _gt files, sorted numerically."""
    files = [f for f in glob.glob(os.path.join(folder, '*.ply'))
             if not f.endswith('_gt.ply')]
    files.sort(key=lambda x: int(''.join(filter(str.isdigit, os.path.basename(x))) or '0'))
    return files


def load_sorted_ply_pairs(folder):
    pred_files = load_sorted_plys(folder)
    pairs = []
    for pred in pred_files:
        stem = pred[:-4]
        gt = stem + '_gt.ply'
        pairs.append((pred, gt if os.path.exists(gt) else None))
    return pairs


def colorize(pcd, color=None, by_height=False):
    points = np.asarray(pcd.points)
    if len(points) == 0:
        return pcd
    if by_height:
        z = points[:, 2]
        t = np.clip((z - z.min()) / (np.ptp(z) + 1e-9), 0, 1)
        colors = np.zeros((len(t), 3))
        m = (t >= 0.00) & (t < 0.25)
        s = (t[m] - 0.00) / 0.25
        colors[m] = np.stack([np.zeros_like(s), s, np.ones_like(s)], axis=1)
        m = (t >= 0.25) & (t < 0.50)
        s = (t[m] - 0.25) / 0.25
        colors[m] = np.stack([np.zeros_like(s), np.ones_like(s), 1.0 - s], axis=1)
        m = (t >= 0.50) & (t < 0.75)
        s = (t[m] - 0.50) / 0.25
        colors[m] = np.stack([s, np.ones_like(s), np.zeros_like(s)], axis=1)
        m = (t >= 0.75) & (t <= 1.00)
        s = (t[m] - 0.75) / 0.25
        colors[m] = np.stack([np.ones_like(s), 1.0 - s, np.zeros_like(s)], axis=1)
        pcd.colors = o3d.utility.Vector3dVector(colors)
    elif color is not None:
        pcd.paint_uniform_color(color)
    return pcd


def apply_rotation(pcd):
    R = o3d.geometry.get_rotation_matrix_from_xyz((0, 0, np.pi / 2))
    pcd.rotate(R, center=(0, 0, 0))
    return pcd


def compute_offset(pairs_a, pairs_b, axis):
    """Compute separation offset from first frames of both datasets."""
    all_pts = []
    for path in [pairs_a[0][0], pairs_a[0][1], pairs_b[0][0], pairs_b[0][1]]:
        if path and os.path.exists(path):
            pts = np.asarray(o3d.io.read_point_cloud(path).points)
            if len(pts):
                all_pts.append(pts)
    if all_pts:
        pts = np.concatenate(all_pts, axis=0)
        return (pts[:, axis].max() - pts[:, axis].min()) * 1.2
    return 15.0


def separate(pcd, axis, shift):
    """Shift a point cloud along axis by shift amount."""
    result = o3d.geometry.PointCloud(pcd)
    pts = np.asarray(result.points).copy()
    if len(pts):
        pts[:, axis] += shift
        result.points = o3d.utility.Vector3dVector(pts)
    return result


def main():
    global CONFIGURATION

    if len(sys.argv) < 3:
        print('Usage: python compare_two_datasets.py /path/to/folder_a /path/to/folder_b [config]')
        print('  config: 0=side-by-side X, 1=stack Y, 2=stack Z, 3=overlay (default)')
        sys.exit(1)

    folder_a = sys.argv[1]
    folder_b = sys.argv[2]

    if len(sys.argv) >= 4:
        CONFIGURATION = int(sys.argv[3])

    LIDAR = False
    if len(sys.argv) == 5:
        LIDAR = True

    pairs_a = load_sorted_ply_pairs(folder_a)
    pairs_b = load_sorted_ply_pairs(folder_b)

    if not pairs_a:
        print(f'No .ply files in {folder_a}'); sys.exit(1)
    if not pairs_b:
        print(f'No .ply files in {folder_b}'); sys.exit(1)

    n_frames = min(len(pairs_a), len(pairs_b))
    print(f'Dataset A: {len(pairs_a)} frames  |  Dataset B: {len(pairs_b)} frames')
    print(f'Navigating {n_frames} frames (minimum of the two).')
    print('Arrow keys to navigate, Q to quit.')
    print('Layout:')
    print('  Dataset A pred — height colormap (blue→red)')
    print('  Dataset A gt   — green')
    print('  Dataset B pred — height colormap (blue→red), shifted')
    print('  Dataset B gt   — orange, shifted')

    # Compute separation between A and B
    sep_axis = CONFIGURATION if CONFIGURATION in (0, 1, 2) else None
    if sep_axis is not None:
        offset = compute_offset(pairs_a, pairs_b, sep_axis)
    else:
        offset = 0.0

    state = {'idx': 0}

    vis = o3d.visualization.VisualizerWithKeyCallback()
    titles = {
        0: 'Compare — A (left) | B (right)',
        1: 'Compare — A (bottom) | B (top)',
        2: 'Compare — A (near) | B (far)',
        3: 'Compare — A & B overlay',
    }
    sizes = {0: (1800, 800), 1: (1200, 1000), 2: (1000, 900), 3: (1200, 1000)}
    w, h = sizes[CONFIGURATION]
    vis.create_window(window_name=titles[CONFIGURATION], width=w, height=h)

    render_opt = vis.get_render_option()
    render_opt.point_size = 2.0
    render_opt.background_color = np.array([0.05, 0.05, 0.05])

    # Four persistent point clouds
    pcd_a_pred = o3d.geometry.PointCloud()
    pcd_a_gt   = o3d.geometry.PointCloud()
    pcd_b_pred = o3d.geometry.PointCloud()
    pcd_b_gt   = o3d.geometry.PointCloud()

    def load_frame(idx):
        pred_a_path, gt_a_path = pairs_a[idx]
        pred_b_path, gt_b_path = pairs_b[idx]

        # Load and colorize
        pa = apply_rotation(colorize(o3d.io.read_point_cloud(pred_a_path), by_height=True))
        ga = apply_rotation(colorize(o3d.io.read_point_cloud(gt_a_path) if gt_a_path else o3d.geometry.PointCloud(),
                                     color=COLOR_A_GT))
        pb = apply_rotation(colorize(o3d.io.read_point_cloud(pred_b_path), by_height=True))
        gb = apply_rotation(colorize(o3d.io.read_point_cloud(gt_b_path) if gt_b_path else o3d.geometry.PointCloud(),
                                     color=COLOR_B_GT))

        # Separate A and B along chosen axis
        if sep_axis is not None:
            pa = separate(pa, sep_axis, -offset / 2)
            ga = separate(ga, sep_axis, -offset / 2)
            pb = separate(pb, sep_axis, +offset / 2)
            gb = separate(gb, sep_axis, +offset / 2)

        return pa, ga, pb, gb

    # Load first frame
    pa0, ga0, pb0, gb0 = load_frame(0)
    pcd_a_pred.points = pa0.points; pcd_a_pred.colors = pa0.colors
    pcd_a_gt.points   = ga0.points; pcd_a_gt.colors   = ga0.colors
    pcd_b_pred.points = pb0.points; pcd_b_pred.colors = pb0.colors
    pcd_b_gt.points   = gb0.points; pcd_b_gt.colors   = gb0.colors

    # vis.add_geometry(pcd_a_pred)
    # if LIDAR:
    #     vis.add_geometry(pcd_a_gt)
    # vis.add_geometry(pcd_b_pred)
    # if LIDAR:
    #     vis.add_geometry(pcd_b_gt)
    vis.add_geometry(pcd_a_pred)
    vis.add_geometry(pcd_b_pred)
    if LIDAR:
        vis.add_geometry(pcd_a_gt)
        vis.add_geometry(pcd_b_gt)

    def update_frame(vis, delta):
        state['idx'] = (state['idx'] + delta) % n_frames
        pa, ga, pb, gb = load_frame(state['idx'])
        pcd_a_pred.points = pa.points; pcd_a_pred.colors = pa.colors
        pcd_a_gt.points   = ga.points; pcd_a_gt.colors   = ga.colors
        pcd_b_pred.points = pb.points; pcd_b_pred.colors = pb.colors
        pcd_b_gt.points   = gb.points; pcd_b_gt.colors   = gb.colors
        # vis.update_geometry(pcd_a_pred)
        # if LIDAR:
        #     vis.update_geometry(pcd_a_gt)
        # vis.update_geometry(pcd_b_pred)
        # if LIDAR:
        #     vis.update_geometry(pcd_b_gt)

        vis.add_geometry(pcd_a_pred)
        vis.add_geometry(pcd_b_pred)
        if LIDAR:
            vis.add_geometry(pcd_a_gt)
            vis.add_geometry(pcd_b_gt)

        print(f'Frame {state["idx"]:04d}/{n_frames-1:04d}'
              f'  A_pred={len(np.asarray(pcd_a_pred.points))}pts'
              f'  A_gt={len(np.asarray(pcd_a_gt.points))}pts'
              f'  B_pred={len(np.asarray(pcd_b_pred.points))}pts'
              f'  B_gt={len(np.asarray(pcd_b_gt.points))}pts')
        return False

    vis.register_key_callback(262, lambda v: update_frame(v, +1))
    vis.register_key_callback(263, lambda v: update_frame(v, -1))

    print(f'Frame 0000/{n_frames-1:04d}'
          f'  A_pred={len(np.asarray(pcd_a_pred.points))}pts'
          f'  A_gt={len(np.asarray(pcd_a_gt.points))}pts'
          f'  B_pred={len(np.asarray(pcd_b_pred.points))}pts'
          f'  B_gt={len(np.asarray(pcd_b_gt.points))}pts')

    vis.run()
    vis.destroy_window()


if __name__ == '__main__':
    main()