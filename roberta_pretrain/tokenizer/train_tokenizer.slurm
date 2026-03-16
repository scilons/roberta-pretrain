#!/bin/bash
#SBATCH --mail-user=lufo02@dfki.de
#SBATCH --partition=batch,V100-16GB,V100-32GB
#SBATCH --time=3-00:00:00
#SBATCH --mem=100G
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mail-type=ALL
#SBATCH --output=/netscratch/$USER/logs/train_tokenizer_%j.out
#SBATCH --error=/netscratch/$USER/logs/train_tokenizer_%j.err

