#!/bin/bash
#SBATCH --job-name=train_tokenizer_sciroberta
#SBATCH --output=/netscratch/$USER/logs/train_tokenizer_%j.out
#SBATCH --error=/netscratch/$USER/logs/train_tokenizer_%j.err
#SBATCH --time=3-00:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --partition=batch

# Activate your environment
source ~/.bashrc
conda activate train_tokenizer  # or module load python && source venv/bin/activate

# Run the training script
python train_tokenizer.py
