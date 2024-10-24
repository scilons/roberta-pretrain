#!/bin/bash
#SBATCH --mail-user=sotaro.takeshita@uni-mannheim.de
#SBATCH --partition=gpu-single
#SBATCH --ntasks=1
#SBATCH --time=24:00:00
#SBATCH --mem=240gb
#SBATCH --gres=gpu:A100:2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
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
    --config ./configs/phi3/03B.toml \
    --tokenizer "FacebookAI/roberta-base" \
    --datasets "./datasets/202410/1" "./datasets/202410/2" "./datasets/202410/3" "./datasets/202410/4" "./datasets/202410/5" \
    --checkpoint ./outputs/202410/phi3/03B/checkpoint \
    --output ./outputs/202410/phi3/03B/model \
    --is-phi3
