# !/bin/bash
cd /home/federico/WayOut/RaLD

export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# if you want to eval the model, just change config file to version for eval

config=configs/generation/ge_indoor_cfg_aniso_mix_view_cone_unfreeze_enc_ints_only_eval.yml
# config=configs/generation/synth_generation_eval.yml
n_gpus=1

main_script=main_generation.py

echo "running $main_script with config $config"

torchrun \
    --nproc_per_node=$n_gpus \
    --nnodes=1 \
    --master_port=29500 \
    $main_script \
    --config $config 
