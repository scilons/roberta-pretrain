#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --time=12:00:00
#SBATCH --mem=32gb
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err

export PYTHONPATH="."
export CUBLAS_WORKSPACE_CONFIG=:4096:8

srun ./env/bin/python -m roberta_pretrain.commands.dataset \
    --dataset "malteos/tmp4b" \
    --tokenizer "FacebookAI/roberta-base" \
    --output-dir ./datasets/tmp4b/ \
    --max-length 125
