#!/bin/bash
set -e

cd ~/WayOut/RaLD_clean
source ../.bashwo

bags_folder="raw"


for subfolder in "$bags_folder"/*/; do
    if [ ! -d "$subfolder" ]; then
        continue
    fi

    echo "Processing subfolder: $subfolder"

    if [ -f "$subfolder/skip.txt" ]; then
        echo "Skipping $subfolder (skip.txt found)"
        continue
    fi

    for bag in "$subfolder"*.mcap; do
        if [ ! -f "$bag" ]; then
            echo "No .mcap files in $subfolder"
            continue
        fi
        echo "Processing $bag"
        python dataset_preprocessor/bag_to_dataset.py "$bag" "processed/$(basename "$subfolder")"
    done
done
