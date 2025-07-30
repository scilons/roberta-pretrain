#!/bin/bash
#SBATCH --mail-user=lufo02@dfki.de
#SBATCH --partition=batch
#SBATCH --ntasks=8
#SBATCH --time=05:00:00
#SBATCH --mem=32gb
#SBATCH --mail-type=ALL
#SBATCH --output=logs/validation.out
#SBATCH --error=logs/validation.err

export PYTHONPATH="."
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HOME="./.cache/huggingface/"
module load devel/cuda

srun --container-image=/netscratch/$USER/enroot/nvcr.io_nvidia_pytorch_24.06-py3-pretrain_with_sotaro.sqsh \
    --container-mounts=/netscratch:/netscratch,$HOME:$HOME \
    --container-workdir=/netscratch/lfoppiano/scilons/roberta-pretrain \
    --export=ALL \
    ./.venv/bin/python -m roberta_pretrain.commands.validate_tokenization \
    --dataset-path "./datasets/202506/no_truncation_sciroberta_tokenizer/1" \
    --max_samples 2000 \
    --num-workers 8 \
    --verbose
