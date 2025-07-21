# roberta-pretrain

## Requirements

- Python 3.11+

## Setup

Install UV (Assuming bash): 
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
```

Create the virtual env and sync with the requirements: 

```bash
cd roberta-pretrain
uv venv --python 3.11
source .venv/bin/activate
uv sync
```

## Pegasus images / commands

Before running this job, you need to spin the container and create the virtualenv, 
which should point to the right python commands. 

The container image is the following: 
```
/netscratch/lfoppiano/enroot/nvcr.io_nvidia_pytorch_24.06-py3-pretrain_with_sotaro.sqsh
``` 


The command to run the container is: 
```
srun     
    --container-mounts=/netscratch:/netscratch,$HOME:$HOME     
    --container-workdir=/netscratch/lfoppiano/scilons/roberta-pretrain     
    --container-image=/netscratch/lfoppiano/enroot/nvcr.io_nvidia_pytorch_24.06-py3-pretrain_with_sotaro.sqsh     
    --mem=100G     
    --time 04:00:00     
    --immediate=3600     
    --pty /bin/bash
```

Once the container is running you can create the enviromnet and run `uv sync`, as explained just above. 

## Usage

### [WIP] Data preprocessing

```bash
python -m roberta_pretrain.commands.dataset \
    --datasets <dataset-name A> <dataset-name B> \
    --tokenizer "FacebookAI/roberta-base" \
    --output-dir ./dataset \
    --max-length 510
```

Notes

- `--max-length` needs to be smaller than `max_position_embeddings` in training.toml by 2 at least.

### Pre-training

```bash
python -m roberta_pretrain.commands.train \
    --seed 0 \
    --config configs/training.toml \
    --tokenizer "FacebookAI/roberta-base" \
    --dataset ./dataset \
    --checkpoint checkpoints \
    --output model
```

Notes

- Customize `configs/training.toml` to change training configurations

## DFKI Pegasus

### Datset tokenization

Use the scripts that are located in `slurms/202410/datasets/no_truncation_sciroberta_tokenizer_pegasus`

```bash
sbatch slurms/202410/datasets/no_truncation_sciroberta_tokenizer_pegasus/1.slurm
```

### model training (debug)

```bash
srun  \
  --container-mounts=/netscratch:/netscratch,$HOME:$HOME  \
  --container-workdir=/netscratch/lfoppiano/scilons/harvesting \
  --container-image=/netscratch/lfoppiano/enroot/python-3.10.17-bookworm-huggingface.sqsh \
  python -m tokenizer.train_tokenizer \
  —data-dir /netscratch/lfoppiano/scilons/datasets/texts_pq_3-deduped-Eng_Latn/data —vocab-size 32000 —output-dir sciroberta-tokenizer
 ```