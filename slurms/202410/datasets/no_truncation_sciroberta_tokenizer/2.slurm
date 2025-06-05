#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --time=3-00:00:00
#SBATCH --partition=batch,V100-16GB
#SBATCH --mem=100gb
#SBATCH --cpus-per-task=12
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err

export PYTHONPATH="."
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HOME="./.cache/huggingface/"

srun --container-image=/netscratch/$USER/enroot/python-3.10.17-bookworm-huggingface.sqsh \
    --container-mounts=/netscratch:/netscratch,$HOME:$HOME \
    --container-workdir=/netscratch/lfoppiano/scilons/roberta-pretrain \
    ./env/bin/python -m roberta_pretrain.commands.dataset \
    --dataset "scilons/texts_pq_3-deduped-Eng_Latn:20-40" \
    --tokenizer "scilons/sciroberta" \
    --output-dir ./datasets/202506/no_truncation_sciroberta_tokenizer/2/
