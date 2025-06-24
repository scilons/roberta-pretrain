#!/bin/bash
#SBATCH --mail-user=lufo02@dfki.de
#SBATCH --partition=A100-80GB,H100,H200
#SBATCH --ntasks=1
#SBATCH --time=24:00:00
#SBATCH --mem=240gb
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --mail-type=ALL
#SBATCH --output=logs/train.out
#SBATCH --error=logs/train.err

export PYTHONPATH="."
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HOME="./.cache/huggingface/"
module load devel/cuda

srun --container-image=/netscratch/$USER/enroot/nvcr.io_nvidia_pytorch_24.06-py3-pretrain_with_sotaro.sqsh \
    --container-mounts=/netscratch:/netscratch,$HOME:$HOME \
    --container-workdir=/netscratch/lfoppiano/scilons/roberta-pretrain \
    --export=ALL \
    ./.venv/bin/python -m roberta_pretrain.commands.train \
    --seed 1122 \
    --config ./configs/training.toml \
    --tokenizer "scilons/sciroberta" \
    --datasets "./datasets/202506/512_sciroberta_tokenizer/1" "./datasets/202506/512_sciroberta_tokenizer/2" "./datasets/202506/512_sciroberta_tokenizer/3" "./datasets/202506/512_sciroberta_tokenizer/4" "./datasets/202506/512_sciroberta_tokenizer/5" \
    --checkpoint ./outputs/202506/checkpoint \
    --output ./outputs/202506/model
