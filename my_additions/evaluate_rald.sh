#!/bin/bash
set -e

cd ~/WayOut/RaLD
source .rald_venv/bin/activate
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# change the config file to point to the new dataset
echo "----------------------------"
echo "Running lidar preprocessing"
python dataset_preprocessor/lidar.py --mode sc
echo "----------------------------"
echo "Running radar preprocessing"
python dataset_preprocessor/radar.py --mode sc
echo "----------------------------"
echo "Running radar test set preprocessing"
python dataset_preprocessor/radar_test_set.py --mode sc
echo "----------------------------"
echo "Running cache test set for cfar"
python dataset_preprocessor/cache_test_cfar.py --mode sc
echo "----------------------------"
scripts/dist_train_generation.sh