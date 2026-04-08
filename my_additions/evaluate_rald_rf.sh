#!/bin/bash
set -e

cd ~/WayOut/RaLD
source .rald_venv/bin/activate
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

data_folder="my_data"
bag="my_data/2_radars_test/2_radars_test_0.mcap"
frames=300

python3 my_additions/bag_to_dataset.py $bag $data_folder

# change the config file to point to the new dataset
echo "----------------------------"
echo "Running lidar preprocessing"
python dataset_preprocessor/lidar.py
echo "----------------------------"
echo "Running radar preprocessing"
python dataset_preprocessor/radar.py --mode sc
echo "----------------------------"
echo "Running radar test set preprocessing"
python dataset_preprocessor/radar_test_set.py
echo "----------------------------"
echo "Running cache test set for cfar"
python dataset_preprocessor/cache_test_cfar.py --mode sc
echo "----------------------------"
scripts/dist_train_generation.sh