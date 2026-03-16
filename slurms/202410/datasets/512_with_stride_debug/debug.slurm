#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --time=20:00:00
#SBATCH --partition=cpu-single
#SBATCH --mem=32gb
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err

export PYTHONPATH="."
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HOME="./.cache/huggingface/"

srun ./env/bin/python -m roberta_pretrain.commands.dataset \
  --dataset "scilons/texts_pq_3-deduped-Eng_Latn:0-1" \
  --tokenizer "scilons/sciroberta-tokenizer-v2" \
  --output-dir ./datasets/512_with_stride_debug/ \
  --max-length 512 \
  --stride 128
