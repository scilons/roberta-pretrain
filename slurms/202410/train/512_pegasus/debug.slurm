#!/bin/bash
#SBATCH --mail-user=lufo02@dfki.de
#SBATCH --partition=A100-80GB,H100,H200
#SBATCH --ntasks=1
#SBATCH --time=05:00:00
#SBATCH --mem=240gb
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --mail-type=ALL
#SBATCH --output=logs/train_debug.out
#SBATCH --error=logs/train_debug.err

export PYTHONPATH="."
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HOME="./.cache/huggingface/"
module load devel/cuda

srun ./.venv/bin/python -m roberta_pretrain.commands.train \
    --seed 1122 \
    --config ./configs/3-layer-roberta.toml \
    --tokenizer "scilons/sciroberta" \
    --datasets "./datasets/202506/no_truncation_sciroberta_tokenizer/1" \
    --checkpoint ./outputs/202506/debug/checkpoint \
    --output ./outputs/202506/debug/model \
