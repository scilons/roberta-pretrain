#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --time=5:00:00
#SBATCH --mem=32gb
#SBATCH --mail-type=ALL
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err

export PYTHONPATH="."
export CUBLAS_WORKSPACE_CONFIG=:4096:8

srun ./env/bin/python -m roberta_pretrain.commands.dataset \
    --dataset "rahular/simple-wikipedia" \
    --tokenizer "FacebookAI/roberta-base" \
    --output-dir ./datasets/test-run/ \
    --max-length 64
