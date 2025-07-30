# roberta-pretrain

## Requirements

- Python 3.11+

## Setup

Execute the commands below:

```bash
cd roberta-pretrain
uv venv --python 3.11
uv pip install pip
source .venv/bin/activate
./.venv/bin/pip install -e ".[dev]"
./.venv/bin/pip install torch==2.6
```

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

```bash
python -m roberta_pretrain.commands.train \
    --seed 0 \
    --config configs/training.toml \
    --tokenizer "scilons/sciroberta-tokenizer-v3" \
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
  --container-image=/netscratch/fbarth/enroot/roberta-image.sqsh \
  python -m tokenizer.train_tokenizer \
  —data-dir /netscratch/lfoppiano/scilons/datasets/texts_pq_3-deduped-Eng_Latn/data —vocab-size 32000 —output-dir sciroberta-tokenizer
 ```