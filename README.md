# roberta-pretrain

## Requirements

- Python 3.11+

## Setup

Execute the commands below:

```bash
cd roberta-pretrain
python -m venv env
source env/bin/activate
pip install -e ".[dev]"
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

### [WIP] Pre-training

```bash
python -m roberta_pretrain.commands.train \
    --seed 0 \
    --config configs/training.toml \
    --tokenizer "FacebookAI/roberta-base" \
    --dataset ./dataset \
    --checkpoint checkpoints \
    --output model
```
