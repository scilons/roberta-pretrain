#!/bin/bash
#SBATCH --mail-user=lufo02@dfki.de
#SBATCH --mail-type=ALL
#SBATCH --ntasks=1
#SBATCH --time=3-00:00:00
#SBATCH --partition=batch,V100-16GB,V100-32GB
#SBATCH --mem=100gb
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/slurm5.out
#SBATCH --error=logs/slurm5.err

export PYTHONPATH="."
export CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p /netscratch/$USER/.cache/huggingface
cp $HOME/.cache/huggingface/token /netscratch/$USER/.cache/huggingface
export HF_HOME="/netscratch/$USER/.cache/huggingface"
#export HUGGINGFACE_HUB_TOKEN=$(cat ~/.cache/huggingface/token)
#$read -r HF_TOKEN < ~/.cache/huggingface/token

srun --container-image=/netscratch/$USER/enroot/nvcr.io_nvidia_pytorch_24.06-py3-pretrain_with_sotaro.sqsh \
    --container-mounts=/netscratch:/netscratch,$HOME:$HOME \
    --container-workdir=/netscratch/$USER/scilons/roberta-pretrain \
    --export=ALL \
    ./.venv/bin/python -m roberta_pretrain.commands.dataset \
    --dataset "scilons/texts_pq_4-deduped-Eng_Latn:80-100" \
    --tokenizer "scilons/sciroberta-tokenizer-v2" \
    --output-dir ./datasets/202507/no_truncation_sciroberta_tokenizer/5/
