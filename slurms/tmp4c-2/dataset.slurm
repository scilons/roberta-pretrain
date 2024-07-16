#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --time=48:00:00
#SBATCH --mem=32gb
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
#SBATCH --partition=single
#SBATCH --ntasks=1

export PYTHONPATH="."
export CUBLAS_WORKSPACE_CONFIG=:4096:8

python -m roberta_pretrain.commands.dataset \
    --dataset "malteos/tmp4c-2" \
    --tokenizer "FacebookAI/roberta-base" \
    --output-dir ./datasets/tmp4c-2/ \
    --max-length 125
