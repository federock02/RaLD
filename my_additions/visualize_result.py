import sys
import os
import glob
import open3d as o3d
import numpy as np

CONFIGURATION = 3  # 0: side-by-side (X); 1: stack Y; 2: stack Z; 3: overlay


def load_sorted_ply_pairs(folder):
    pred_files = [f for f in glob.glob(os.path.join(folder, '*.ply'))
                  if not f.endswith('_gt.ply')]
    pred_files.sort(key=lambda x: int(''.join(filter(str.isdigit, os.path.basename(x))) or '0'))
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
        # blue -> cyan -> green -> yellow -> red
        colors = np.zeros((len(t), 3))
        # blue to cyan (t: 0.00 - 0.25)
        m = (t >= 0.00) & (t < 0.25)
        s = (t[m] - 0.00) / 0.25
        colors[m] = np.stack([np.zeros_like(s), s, np.ones_like(s)], axis=1)
        # cyan to green (t: 0.25 - 0.50)
        m = (t >= 0.25) & (t < 0.50)
        s = (t[m] - 0.25) / 0.25
        colors[m] = np.stack([np.zeros_like(s), np.ones_like(s), 1.0 - s], axis=1)
        # green to yellow (t: 0.50 - 0.75)
        m = (t >= 0.50) & (t < 0.75)
        s = (t[m] - 0.50) / 0.25
        colors[m] = np.stack([s, np.ones_like(s), np.zeros_like(s)], axis=1)
        # yellow to red (t: 0.75 - 1.00)
        m = (t >= 0.75) & (t <= 1.00)
        s = (t[m] - 0.75) / 0.25
        colors[m] = np.stack([np.ones_like(s), 1.0 - s, np.zeros_like(s)], axis=1)
        pcd.colors = o3d.utility.Vector3dVector(colors)
    elif color is not None:
        pcd.paint_uniform_color(color)
    return pcd


def make_robot_markers(offset):
    def make_box():
        box = o3d.geometry.TriangleMesh.create_box(width=0.8, height=1.6, depth=0.5)
        box.translate([-0.4, -1.6, -0.25])
        box.paint_uniform_color([0.0, 0.0, 1.0])
        box.compute_vertex_normals()
        return box

    pred_box = make_box()
    gt_box = make_box()

    axis = {0: 0, 1: 1, 2: 2}.get(CONFIGURATION, None)
    if axis is not None:
        shift = [0.0, 0.0, 0.0]
        shift[axis] = -offset / 2
        pred_box.translate(shift)
        shift[axis] = offset / 2
        gt_box.translate(shift)
    # CONFIGURATION == 3: both markers at origin

    return pred_box, gt_box


def separate(pred_pcd, gt_pcd, axis, offset):
    pred_shifted = o3d.geometry.PointCloud(pred_pcd)
    gt_shifted = o3d.geometry.PointCloud(gt_pcd)
    pred_pts = np.asarray(pred_shifted.points).copy()
    gt_pts = np.asarray(gt_shifted.points).copy()
    if len(pred_pts) > 0:
        pred_pts[:, axis] -= offset / 2
        pred_shifted.points = o3d.utility.Vector3dVector(pred_pts)
    if len(gt_pts) > 0:
        gt_pts[:, axis] += offset / 2
        gt_shifted.points = o3d.utility.Vector3dVector(gt_pts)
    return pred_shifted, gt_shifted


def main():
    global CONFIGURATION

    if len(sys.argv) < 2:
        print('Usage: python view_ply_frames.py /path/to/ply/folder')
        sys.exit(1)

    folder = sys.argv[1]
    pairs = load_sorted_ply_pairs(folder)
    if not pairs:
        print(f'No .ply files found in {folder}')
        sys.exit(1)

    if len(sys.argv) == 3:
        CONFIGURATION = int(sys.argv[2])
        if CONFIGURATION not in (0, 1, 2, 3):
            print('Invalid configuration. Use 0 (side-by-side X), 1 (stack Y), 2 (stack Z), or 3 (overlay).')
            sys.exit(1)
        print(f'Using configuration {CONFIGURATION}.')

    has_gt = any(gt is not None for _, gt in pairs)
    print(f'Found {len(pairs)} frames. Ground truth: {"yes" if has_gt else "no"}.')
    print('Arrow keys to navigate, Q to quit.')

    state = {'idx': 0}

    vis = o3d.visualization.VisualizerWithKeyCallback()
    titles = {
        0: 'PLY Viewer — pred (left) | gt (right)',
        1: 'PLY Viewer — pred (bottom) | gt (top)',
        2: 'PLY Viewer — pred (near) | gt (far)',
        3: 'PLY Viewer — overlay',
    }
    sizes = {0: (1600, 800), 1: (1200, 900), 2: (1000, 900), 3: (1000, 1000)}
    w, h = sizes[CONFIGURATION]
    vis.create_window(window_name=titles[CONFIGURATION], width=w, height=h)

    render_opt = vis.get_render_option()
    render_opt.point_size = 2.0
    render_opt.background_color = np.array([0.05, 0.05, 0.05])

    pred_pcd = o3d.geometry.PointCloud()
    gt_pcd = o3d.geometry.PointCloud()

    # compute separation offset from raw first frame along the relevant axis
    axis = CONFIGURATION if CONFIGURATION in (0, 1, 2) else None
    if axis is not None:
        p0_raw = o3d.io.read_point_cloud(pairs[0][0])
        g0_raw = o3d.io.read_point_cloud(pairs[0][1]) if pairs[0][1] else o3d.geometry.PointCloud()
        pts_raw = np.concatenate([np.asarray(p0_raw.points), np.asarray(g0_raw.points)], axis=0)
        span = pts_raw[:, axis].max() - pts_raw[:, axis].min() if len(pts_raw) else 15.0
        offset = span * 1.2
    else:
        offset = 0.0

    def load_frame(idx):
        pred_path, gt_path = pairs[idx]
        p = o3d.io.read_point_cloud(pred_path)
        # colorize(p, color=[1.0, 0.1, 0.1])
        colorize(p, by_height=True)
        g = o3d.io.read_point_cloud(gt_path) if gt_path else o3d.geometry.PointCloud()
        # colorize(g, color=[0.1, 1.0, 0.1])
        colorize(g, by_height=True)
        R = o3d.geometry.get_rotation_matrix_from_xyz((0, 0, np.pi / 2))
        p.rotate(R, center=(0, 0, 0))
        g.rotate(R, center=(0, 0, 0))
        if has_gt and axis is not None:
            p, g = separate(p, g, axis, offset)
        return p, g

    pred_marker, gt_marker = make_robot_markers(offset)
    # vis.add_geometry(pred_marker)
    # if CONFIGURATION != 3:
    #     vis.add_geometry(gt_marker)

    p0, g0 = load_frame(0)
    pred_pcd.points = p0.points
    pred_pcd.colors = p0.colors
    gt_pcd.points = g0.points
    gt_pcd.colors = g0.colors

    vis.add_geometry(pred_pcd)
    if has_gt:
        vis.add_geometry(gt_pcd)

    def update_frame(vis, delta):
        state['idx'] = (state['idx'] + delta) % len(pairs)
        p, g = load_frame(state['idx'])
        pred_pcd.points = p.points
        pred_pcd.colors = p.colors
        gt_pcd.points = g.points
        gt_pcd.colors = g.colors
        vis.update_geometry(pred_pcd)
        vis.update_geometry(gt_pcd)
        pred_path = pairs[state['idx']][0]
        npts_pred = len(np.asarray(pred_pcd.points))
        npts_gt = len(np.asarray(gt_pcd.points))
        print(f'Frame {state["idx"]:04d} / {len(pairs)-1:04d}  —  {os.path.basename(pred_path)}'
              f'  pred: {npts_pred} pts  gt: {npts_gt} pts')
        return False

    vis.register_key_callback(262, lambda v: update_frame(v, +1))
    vis.register_key_callback(263, lambda v: update_frame(v, -1))

    npts_pred = len(np.asarray(pred_pcd.points))
    npts_gt = len(np.asarray(gt_pcd.points))
    print(f'Frame 0000 / {len(pairs)-1:04d}  —  {os.path.basename(pairs[0][0])}'
          f'  pred: {npts_pred} pts  gt: {npts_gt} pts')

    vis.run()
    vis.destroy_window()


if __name__ == '__main__':
    main()