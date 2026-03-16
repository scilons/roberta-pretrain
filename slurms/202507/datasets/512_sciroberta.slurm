#!/bin/bash
#SBATCH --mail-user=lufo02@dfki.de
#SBATCH --mail-type=ALL
#SBATCH --ntasks=1
#SBATCH --time=3-00:00:00
#SBATCH --partition=batch,V100-16GB,V100-32GB
#SBATCH --mem=300gb
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/slurm1_512.out
#SBATCH --error=logs/slurm1_512.err

export PYTHONPATH="."
export CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p /netscratch/$USER/.cache/huggingface
cp $HOME/.cache/huggingface/token /netscratch/$USER/.cache/huggingface
export HF_HOME="/netscratch/$USER/.cache/huggingface"

srun --container-image=/netscratch/$USER/enroot/nvcr.io_nvidia_pytorch_24.06-py3-pretrain_with_sotaro.sqsh \
    --container-mounts=/netscratch:/netscratch,$HOME:$HOME \
    --container-workdir=/netscratch/$USER/scilons/roberta-pretrain \
    --export=ALL \
    ./.venv/bin/python src/roberta_pretrain/commands/dataset \
    --dataset-with-range "scilons/texts_pq_4-deduped-Eng_Latn" \
    --tokenizer "scilons/sciroberta-tokenizer-v3" \
    --output-dir ./datasets/202507/512_sciroberta_tokenizer/1/ \
    --max-length 512
