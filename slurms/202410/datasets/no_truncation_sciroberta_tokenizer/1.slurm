#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --time=20:00:00
#SBATCH --partition=cpu
#SBATCH --mem=64gb
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err

export PYTHONPATH="./src/"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HOME="./.cache/huggingface/"

srun .venv/bin/python -m roberta_pretrain.commands.dataset \
    --dataset "scilons/texts_pq_3-deduped-Eng_Latn:0-20" \
    --tokenizer "scilons/sciroberta" \
    --output-dir ./datasets/202410/no_truncation_sciroberta_tokenizer/1/
