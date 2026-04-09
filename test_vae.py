import argparse
import os
from pathlib import Path
import yaml
import torch
import numpy as np
import open3d as o3d
from tqdm import tqdm
from easydict import EasyDict as edict

from model import models_ae
from datasets import build_dataset
from utils.utils import ensure_path_exists, inverse_norm_points, generate_query_points
from dataset_preprocessor.lidar import polar2cartesian

def get_args_parser():
    parser = argparse.ArgumentParser('Test VAE Reconstruction', add_help=False)
    parser.add_argument('--config', default='retrain_config.yaml', help='config file path')
    return parser

def main(args):
    print("=== Testing VAE Reconstruction ===")
    device = torch.device(args.system.device if torch.cuda.is_available() else "cpu")
    
    # 1. Setup Output Directory
    output_dir = Path("result/vae_test_outputs")
    ensure_path_exists(output_dir)
    print(f"Saving PLY files to: {output_dir}")

    # 2. Build Dataset (Use Validation set to see how it handles unseen data)
    args.dataset.use_cache_latent = False
    dataset_val = build_dataset.get_dataset(args.dataset, 'test' if args.eval.get('use_test_set', False) else 'val')
    dataset_val.set_load_query(False)
    dataset_val.set_load_radar(False)

    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, batch_size=1, # Process 1 at a time for easy saving
        num_workers=args.dataset.eval_num_workers, shuffle=False
    )

    # 3. Load the VAE
    print(f"Loading VAE from {args.lidar_ae.ckpt}...")
    vae = models_ae.__dict__[args.lidar_ae.name](N=args.dataset.lidar.num_samples)
    vae.eval()
    vae.load_state_dict(torch.load(args.lidar_ae.ckpt, map_location='cpu')['model'], strict=True)
    vae.to(device)

    # 4. Generate the Dense Query Grid (Same logic as engine_generation.py)
    # We query the VAE on a dense grid to find where it thinks the shape is
    print("Generating dense query grid...")
    grid_np = generate_query_points(args)
    grid_np = np.expand_dims(grid_np, axis=0) # [1, M, 3]
    grid = torch.from_numpy(grid_np).float().to(device)

    # 5. Run the Test Loop
    frames_to_test = 5  # Just test the first 5 frames
    
    with torch.no_grad():
        for i, data_dict in enumerate(tqdm(data_loader_val, total=frames_to_test)):
            if i >= frames_to_test:
                break
                
            lidar_pts = data_dict['lidar_points'].to(device)
            lidar_path = Path(data_dict['lidar_path'][0][0]).stem
            
            # --- THE EXPERIMENT ---
            # Step A: Encode raw LiDAR into compressed latent
            kl, latents = vae.encode(lidar_pts)
            
            # Step B: Decode latent back into 3D space by querying the dense grid
            outputs = vae.decode(latents, grid).squeeze(-1)
            outputs_np = outputs[0].cpu().numpy()
            
            # Step C: Filter the output (Find points where VAE predicts occupancy > 0)
            ind_pos = np.where(outputs_np > args.eval.get('occupancy_threshold', 0.0))[0]
            pred_points = grid_np[0][ind_pos]
            
            # Un-normalize Ground Truth and Prediction back to real-world meters
            gt_points = data_dict['lidar_points'][0].cpu().numpy()
            
            gt_real = inverse_norm_points(gt_points, args.dataset.lidar.pc_range, 
                                          args.dataset.lidar.norm_anisotropy, args.dataset.lidar.norm_isotropy)
            pred_real = inverse_norm_points(pred_points, args.dataset.lidar.pc_range, 
                                            args.dataset.lidar.norm_anisotropy, args.dataset.lidar.norm_isotropy)
            
            # Handle polar/view-cone coordinate conversion if enabled
            if args.dataset.lidar.get('view_cone_mode', False):
                gt_real = polar2cartesian(gt_real)
                pred_real = polar2cartesian(pred_real)

            # --- SAVE THE FILES ---
            # Save Ground Truth
            gt_o3d = o3d.geometry.PointCloud()
            gt_o3d.points = o3d.utility.Vector3dVector(gt_real)
            o3d.io.write_point_cloud(str(output_dir / f"{lidar_path}_GT.ply"), gt_o3d)
            
            # Save VAE Reconstruction
            pred_o3d = o3d.geometry.PointCloud()
            pred_o3d.points = o3d.utility.Vector3dVector(pred_real)
            o3d.io.write_point_cloud(str(output_dir / f"{lidar_path}_VAE_RECONSTRUCTED.ply"), pred_o3d)

    print("\nExperiment finished! The PLY files are in result/vae_test_outputs/ and can be viewed!")

if __name__ == '__main__':
    print("=== Starting VAE Reconstruction Test ===")
    args_parser = get_args_parser().parse_args()
    configs = yaml.safe_load(open(args_parser.config))
    configs = edict(configs)
    main(configs)