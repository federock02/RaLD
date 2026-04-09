import argparse
import os
from pathlib import Path
import yaml
import torch
from easydict import EasyDict as edict

from model import models_ae
from datasets import build_dataset
from engine_generation import cache_latents

def get_args_parser():
    parser = argparse.ArgumentParser('Cache Latents', add_help=False)
    parser.add_argument('--config', default='retrain_config.yaml', help='config file path')
    return parser

def main(args):
    print("=== Starting Official Latent Caching ===")
    device = torch.device(args.system.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Setup the cache directory (Make sure you changed this in your config!)
    base_dir = Path(args.dataset.cache_latent_base_dir)
    sub_dir = Path(args.dataset.cache_latent_sub_dir)
    cache_base_path = base_dir / sub_dir
    os.makedirs(cache_base_path, exist_ok=True)
    print(f"Latents will be saved to: {cache_base_path}")

    # Force dataset to load raw LiDAR, not look for a cache that doesn't exist yet!
    args.dataset.use_cache_latent = False

    # 2. Build Datasets
    print("Building datasets...")
    dataset_train = build_dataset.get_dataset(args.dataset, 'train')
    dataset_val = build_dataset.get_dataset(args.dataset, 'test' if args.eval.get('use_test_set', False) else 'val')

    # We MUST load query points because their cache_latents function uses them to calculate an IoU sanity check!
    dataset_train.set_load_query(True)
    dataset_val.set_load_query(True)
    
    # We don't need radar to encode LiDAR, so save some memory/time loading it
    dataset_train.set_load_radar(False)
    dataset_val.set_load_radar(False)

    # 3. Build DataLoaders (drop_last=False ensures no files are left behind)
    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, batch_size=args.dataset.batch_size,
        num_workers=args.dataset.num_workers, drop_last=False, shuffle=False
    )
    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, batch_size=args.dataset.eval_batch_size,
        num_workers=args.dataset.eval_num_workers, drop_last=False, shuffle=False
    )

    # 4. Load the Autoencoder
    print(f"Loading VAE from {args.lidar_ae.ckpt}...")
    vae = models_ae.__dict__[args.lidar_ae.name](N=args.dataset.lidar.num_samples)
    for param in vae.parameters():
        param.requires_grad = False
    vae.eval()
    vae.load_state_dict(torch.load(args.lidar_ae.ckpt, map_location='cpu')['model'], strict=True)
    vae.to(device)

    # 5. Run the Author's Extraction Function!
    print("\n--- Caching TRAIN set ---")
    cache_latents(vae, data_loader_train, device, cache_base_path)
    
    print("\n--- Caching VAL set ---")
    cache_latents(vae, data_loader_val, device, cache_base_path)

    print("\nAll latents successfully cached!")

if __name__ == '__main__':
    args_parser = get_args_parser().parse_args()
    configs = yaml.safe_load(open(args_parser.config))
    configs = edict(configs)
    main(configs)