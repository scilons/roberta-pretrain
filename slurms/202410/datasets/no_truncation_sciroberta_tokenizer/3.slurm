#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --time=3-00:00:00
#SBATCH --partition=batch,V100-16GB
#SBATCH --mem=100gb
#SBATCH --cpus-per-task=12
#SBATCH --output=logs/slurm3.out
#SBATCH --error=logs/slurm3.err

export PYTHONPATH="."
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HOME="./.cache/huggingface/"

srun --container-image=/netscratch/$USER/enroot/nvcr.io_nvidia_pytorch_24.06-py3.sqsh-pretrain.sqsh \
    --container-mounts=/netscratch:/netscratch,$HOME:$HOME \
    --container-workdir=/netscratch/lfoppiano/scilons/roberta-pretrain \
    ./.venv/bin/python -m roberta_pretrain.commands.dataset \
    --dataset "scilons/texts_pq_3-deduped-Eng_Latn:40-60" \
    --tokenizer "scilons/sciroberta" \
    --output-dir ./datasets/202506/no_truncation_sciroberta_tokenizer/3/
