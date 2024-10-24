#!/bin/bash
#SBATCH --mail-user=sotaro.takeshita@uni-mannheim.de
#SBATCH --partition=gpu-single
#SBATCH --ntasks=1
#SBATCH --time=00:30:00
#SBATCH --mem=240gb
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --mail-type=ALL
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err

export PYTHONPATH="./src/"

export PYTHONPATH="."
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HOME="./.cache/huggingface/"
module load devel/cuda

srun ./env/bin/python -m roberta_pretrain.commands.train \
    --seed 1122 \
    --config ./configs/phi3/debug.toml \
    --tokenizer "FacebookAI/roberta-base" \
    --datasets "./datasets/202410/1" \
    --checkpoint ./outputs/202410/debug/phi3/checkpoint \
    --output ./outputs/202410/debug/phi3/model \
    --is-phi3
