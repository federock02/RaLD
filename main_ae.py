'''
================================================================================
AUTOENCODER TRAINING AND EVALUATION ENTRY POINT — main_ae.py
================================================================================

PURPOSE:
    Entry point for Stage 1 of the RaLD pipeline: training and evaluating the
    LiDAR point cloud autoencoder (AE). The AE learns a compact latent
    representation of voxelized LiDAR point clouds that is subsequently used
    by the Stage 2 diffusion model (main_generation.py) as training targets
    and as the decoding backbone during inference.
    Radar data is explicitly disabled in this script — the AE trains purely
    on LiDAR geometry with no radar conditioning.

================================================================================
DIFFERENCES FROM main_generation.py
================================================================================

    - No radar encoder, no diffusion model, no EDMLoss.
    - Criterion is BCEWithLogitsLoss: the AE reconstructs a binary occupancy
      voxel grid, so each output logit is trained against a binary occupancy
      label. IoU over the voxel grid is the primary evaluation metric.
    - set_load_radar(False) on both train and val datasets — radar heatmaps
      are not loaded, reducing memory and I/O overhead.
    - EMA is only initialized during training (ema=args.system.mode=='train').
      During eval, model_without_ddp uses the raw (non-EMA) weights loaded
      directly from the checkpoint.
    - Checkpoint saving is hardcoded to every 10 epochs (epoch % 10 == 0),
      independent of any config parameter, unlike main_generation.py which
      uses save_ckpt_freq.
    - torch.set_num_threads(8) is set globally to limit CPU parallelism,
      relevant when running multiple DataLoader workers on a shared machine.

================================================================================
INITIALIZATION — ORDER OF OPERATIONS
================================================================================

    1. DISTRIBUTED SETUP
       Same pattern as main_generation.py. Single-GPU runs use global_rank=0,
       RandomSampler for training, SequentialSampler for validation.

    2. DATASET CONSTRUCTION
       dataset_train: 'train' split, radar loading disabled.
       dataset_val: 'val' split by default, 'test' if eval.use_test_set=True,
       radar loading disabled. Each sample contains a voxelized LiDAR occupancy
       grid of shape (X, Y, Z) as the reconstruction target.

    3. DATALOADER CONSTRUCTION
       Training: RandomSampler, batch_size from config, drop_last=True,
       prefetch_factor=2.
       Validation: SequentialSampler, eval_batch_size, drop_last=False.
       Both use pin_memory=args.dataset.pin_mem (unlike main_generation.py
       which disables pin_memory for the val loader).

    4. MODEL CONSTRUCTION
       Instantiates kl_d512_m512_l32_mix (or other name from lidar_ae.name)
       with N=lidar_ae.point_cloud_size query points for the decoder.
       The AE architecture is a transformer-based encoder-decoder with a
       KL-regularized bottleneck producing 512 latent tokens of dimension 32.

    5. LEARNING RATE SCALING
       Same linear scaling rule as main_generation.py:
           lr = blr * (batch_size * accum_iter * world_size) / 256

    6. OPTIMIZER AND LOSS
       AdamW optimizer on all model parameters.
       BCEWithLogitsLoss: numerically stable combination of sigmoid + BCE,
       applied elementwise over the voxel occupancy prediction logits vs
       binary ground truth occupancy labels.

    7. CHECKPOINT LOADING
       misc.load_model() loads from train.resume if provided.
       EMA parameters are initialized only when mode='train' — during eval
       the EMA state is not needed since evaluate() uses model_without_ddp
       directly (the checkpoint already contains the final model weights).

================================================================================
EVAL MODE
================================================================================

    Calls evaluate() from engine_ae.py on the full validation dataloader.
    evaluate() decodes the latent using a set of spatial query points and
    computes voxel IoU between the reconstructed occupancy grid and ground
    truth. No radar input is used at any point.
    Prints aggregate IoU and returns immediately.

================================================================================
TRAIN MODE — TRAINING LOOP
================================================================================

    For each epoch:
        1. train_one_epoch(): for each batch:
               - Encodes LiDAR voxel grid to latent via transformer encoder
                 with KL regularization loss on the latent distribution
               - Decodes latent at spatial query point locations
               - Computes BCEWithLogitsLoss between predicted occupancy
                 logits and binary ground truth voxel labels
               - Backward pass + gradient clipping (clip_grad) + AdamW step
               - Updates EMA parameters

        2. CHECKPOINT SAVING every 10 epochs and at the final epoch.
           Saves both model weights and EMA parameters to output_dir.
           The checkpoint saved here is the one loaded as lidar_ae.ckpt
           in Stage 2 (main_generation.py).

        3. ONLINE EVALUATION every eval_freq epochs, skipping epoch 0.
           Logs IoU and loss to TensorBoard and log.txt.

================================================================================
MULTI-SCENE TRAINING
================================================================================

    Identical logic to main_generation.py: if split_file is a dict mapping
    scene_name → split_file_path, main() is called once per scene with
    separate output_dir and log_dir subdirectories per scene.

================================================================================
KEY CONFIGURATION PARAMETERS
================================================================================

    lidar_ae.name:              model class name in models_ae (e.g. kl_d512_m512_l32_mix)
    lidar_ae.point_cloud_size:  N query points passed to the AE decoder
    system.mode:                'train' or 'eval'
    train.resume:               checkpoint path to resume training or load for eval
    eval.use_test_set:          True = evaluate on test split
    dataset.cache_voxel:        False = voxelize LiDAR on-the-fly (True requires
                                precomputed voxel cache on disk)
    train.eval_freq:            frequency of online evaluation during training
    train.clip_grad:            gradient norm clipping threshold (typically 10)

================================================================================
SINGLE-GPU MODIFICATIONS REQUIRED FROM ORIGINAL CONFIG
================================================================================

    system.device:        cuda:0
    system.distributed:   false
    system.dist_eval:     false
    dataset.batch_size:   reduce to 1-4 for 8GB VRAM
    dataset.num_workers:  reduce to 4
================================================================================
'''

import argparse
import datetime
import json
import numpy as np
import os
import time
from pathlib import Path
import yaml
from easydict import EasyDict as edict

import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter

torch.set_num_threads(8)

import utils.misc as misc
from utils.misc import NativeScalerWithGradNormCount as NativeScaler
from utils.utils import ensure_path_exists

from model import models_ae
from datasets import build_dataset

from engine_ae import train_one_epoch, evaluate

def get_args_parser():
    parser = argparse.ArgumentParser('Autoencoder', add_help=False)
    parser.add_argument('--config', default='configs/ae_cfg_base.yaml', help='config file path')

    return parser

def main(args):
    misc.init_distributed_mode(args.train)

    print('job dir: {}'.format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(', ', ',\n'))

    device = torch.device(args.system.device)

    # fix the seed for reproducibility
    seed = args.system.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)

    cudnn.benchmark = True


    dataset_train = build_dataset.get_dataset(args.dataset, 'train')
    if args.eval.get('use_test_set', False):
        dataset_val = build_dataset.get_dataset(args.dataset, 'test')
    else:
        dataset_val = build_dataset.get_dataset(args.dataset, 'val')
    dataset_train.set_load_radar(False)
    dataset_val.set_load_radar(False)

    # if True:  # args.distributed:
    if args.train.distributed:
        num_tasks = misc.get_world_size()
        global_rank = misc.get_rank()
        sampler_train = torch.utils.data.DistributedSampler(
            dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
        )
        print("Sampler_train = %s" % str(sampler_train))
        if args.system.dist_eval:
            if len(dataset_val) % num_tasks != 0:
                print('Warning: Enabling distributed evaluation with an eval dataset not divisible by process number. '
                      'This will slightly alter validation results as extra duplicate entries are added to achieve '
                      'equal num of samples per-process.')
            sampler_val = torch.utils.data.DistributedSampler(
                dataset_val, num_replicas=num_tasks, rank=global_rank, shuffle=True)  # shuffle=True to reduce monitor bias
        else:
            sampler_val = torch.utils.data.SequentialSampler(dataset_val)
    else:
        global_rank = 0
        sampler_train = torch.utils.data.RandomSampler(dataset_train)
        sampler_val = torch.utils.data.SequentialSampler(dataset_val)

    if global_rank == 0 and args.system.log_dir is not None and args.system.mode != 'eval':
    # if global_rank == 0 and args.system.log_dir is not None and not args.train.eval:
        os.makedirs(args.system.log_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=args.system.log_dir)
    else:
        log_writer = None

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=args.dataset.batch_size,
        num_workers=args.dataset.num_workers,
        pin_memory=args.dataset.pin_mem,
        drop_last=True,
        prefetch_factor=2,
    )

    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, sampler=sampler_val,
        batch_size=args.dataset.eval_batch_size,
        num_workers=args.dataset.eval_num_workers,
        pin_memory=args.dataset.pin_mem,
        drop_last=False
    )

    model = models_ae.__dict__[args.lidar_ae.name](N=args.lidar_ae.point_cloud_size)
    model.to(device)

    model_without_ddp = model
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("Model = %s" % str(model_without_ddp))
    print('number of params (M): %.2f' % (n_parameters / 1.e6))

    eff_batch_size = args.dataset.batch_size * args.train.accum_iter * misc.get_world_size()
    
    if args.train.lr is None:  # only base_lr is specified
        args.train.lr = float(args.train.blr) * eff_batch_size / 256

    print("base lr: %.2e" % (args.train.lr * 256 / eff_batch_size))
    print("actual lr: %.2e" % args.train.lr)

    print("accumulate grad iterations: %d" % args.train.accum_iter)
    print("effective batch size: %d" % eff_batch_size)

    if args.train.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.train.gpu], find_unused_parameters=False)
        model_without_ddp = model.module

    optimizer = torch.optim.AdamW(model_without_ddp.parameters(), lr=args.train.lr)
    loss_scaler = NativeScaler()

    criterion = torch.nn.BCEWithLogitsLoss()

    print("criterion = %s" % str(criterion))

    model_params, ema_params = misc.load_model(args=args, 
                                               model_without_ddp=model_without_ddp, 
                                               optimizer=optimizer, loss_scaler=loss_scaler,
                                               ema=args.system.mode == 'train',device=device)

    if args.system.mode == 'eval':
        test_stats = evaluate(data_loader_val, model_without_ddp, device,args=args)
        print(f"iou of the network on the {len(dataset_val)} test images: {test_stats['iou']:.3f}")
        return

    print(f"Start training for {args.train.epochs} epochs")
    start_time = time.time()
    max_iou = 0.0
    for epoch in range(args.train.start_epoch, args.train.epochs):
        if args.train.distributed:
            data_loader_train.sampler.set_epoch(epoch)
        train_stats = train_one_epoch(
            model, criterion, 
            model_params, ema_params,
            data_loader_train,
            optimizer, device, epoch, loss_scaler,
            args.train.clip_grad,
            log_writer=log_writer,
            args=args
        )
        # save checkpoint
        if args.system.output_dir and (epoch % 10 == 0 or epoch + 1 == args.train.epochs):
            misc.save_model(
                args=args.system, model=model, model_without_ddp=model_without_ddp, optimizer=optimizer,
                loss_scaler=loss_scaler,ema_params=ema_params, epoch=epoch)

        # online evaluation
        if epoch % args.train.eval_freq == 0 or epoch + 1 == args.train.epochs:
            if epoch == 0:
                continue
            test_stats = evaluate(data_loader_val, model_without_ddp, device,args=args)
            print(f"iou of the network on the {len(dataset_val)} test images: {test_stats['iou']:.3f}")
            max_iou = max(max_iou, test_stats["iou"])
            print(f'Max iou: {max_iou:.2f}%')

            if log_writer is not None:
                log_writer.add_scalar('perf/test_iou', test_stats['iou'], epoch)
                log_writer.add_scalar('perf/test_loss', test_stats['loss'], epoch)

            log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                            **{f'test_{k}': v for k, v in test_stats.items()},
                            'epoch': epoch,
                            'n_parameters': n_parameters}
        else:
            log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                            'epoch': epoch,
                            'n_parameters': n_parameters}

        if args.system.output_dir and misc.is_main_process():
            if log_writer is not None:
                log_writer.flush()
            with open(os.path.join(args.system.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))

if __name__ == '__main__':
    args = get_args_parser().parse_args()
    configs = yaml.safe_load(open(args.config))
    configs = edict(configs)
    configs.system.output_dir = os.path.join(configs.system.output_dir, configs.system.expname)
    configs.system.log_dir = os.path.join(configs.system.log_dir, configs.system.expname)
    if configs.dataset.split_file and isinstance(configs.dataset.split_file, dict):
        scene = configs.dataset.split_file
        for key, value in scene.items():
            configs.dataset.split_file = value
            configs.system.output_dir = os.path.join(configs.system.output_dir, key)
            configs.system.log_dir = os.path.join(configs.system.log_dir, key)
            if configs.system.output_dir:
                ensure_path_exists(Path(configs.system.output_dir))
                with open(os.path.join(configs.system.output_dir, Path(args.config).name), 'w') as f:
                    yaml.dump(configs, f)
            main(configs)
    else:
        if configs.system.output_dir:
            ensure_path_exists(Path(configs.system.output_dir))
            with open(os.path.join(configs.system.output_dir, Path(args.config).name), 'w') as f:
                yaml.dump(configs, f)
        main(configs)