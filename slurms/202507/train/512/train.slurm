#!/bin/bash
#SBATCH --mail-user=lufo02@dfki.de
#SBATCH --partition=A100-80GB,H100,H200
#SBATCH --ntasks=1
#SBATCH --time=72:00:00
#SBATCH --mem=240gb
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mail-type=ALL
#SBATCH --output=logs/train.out
#SBATCH --error=logs/train.err

export PYTHONPATH="."
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HOME="./.cache/huggingface/"
module load devel/cuda
export OMP_NUM_THREADS=8

srun --container-image=/netscratch/$USER/enroot/nvcr.io_nvidia_pytorch_24.06-py3-pretrain_with_sotaro.sqsh \
    --container-mounts=/netscratch:/netscratch,$HOME:$HOME \
    --container-workdir=/netscratch/lfoppiano/scilons/roberta-pretrain \
    --export=ALL \
    ./.venv/bin/python -m roberta_pretrain.commands.train \
    --seed 1122 \
    --config ./configs/training.toml \
    --tokenizer "scilons/sciroberta-tokenizer-v3" \
    --datasets "./datasets/202507/512_sciroberta" \
    --checkpoint ./outputs/202507/checkpoint \
    --output ./outputs/202507/model

