# Pegasus DFKI guide 

## Spawn a container

srun --container-image=/netscratch/fbarth/enroot/roberta-image.sqsh \
    --container-mounts=/netscratch:/netscratch,$HOME:$HOME \
    --container-workdir=/netscratch/$USER/scilons/roberta-pretrain \
    --partition=A100-80GB,H100,H200 \
    --export=ALL \
    --mem=100G \
    --time 04:00:00 \
    --immediate=3600 \
    --pty /bin/bash

To activate uv, run 
```
source /home/$USER/.local/bin/env
```


## Weight and Biases

In order to use Wandb, it's necessary to set the environment variable WANDB_API_KEY. and to install the proper version of wandb 

Pegasus DFKI - Train tokenizer

srun  --container-mounts=/netscratch:/netscratch,$HOME:$HOME \
    --container-image=/netscratch/$USER/enroot/python-3.10.17-bookworm-huggingface.sqsh   --container-save=/netscratch/$USER/enroot/python-3.10.17-bookworm-huggingface.sqsh   --mem=100G   --time 04:00:00 --immediate=3600  --pty /bin/bash


srun  --container-mounts=/netscratch:/netscratch,$HOME:$HOME  --container-workdir=/netscratch/lfoppiano/scilons/harvesting --container-image=/netscratch/lfoppiano/enroot/python-3.10.17-bookworm-huggingface.sqsh  	--mem=100G  	-p batch,V100-16GB  	--nodes=1 	--ntasks=1 --nodes=1 --cpus-per-task=24
 --time=3-00:00 	--cpus-per-task=8 	python -m tokenizer.train_tokenizer —data-dir /netscratch/lfoppiano/scilons/datasets/texts_pq_3-deduped-Eng_Latn/data —vocab-size 32000 —output-dir sciroberta-tokenizer


Pegasus DFKI - Train Roberta - Tokenise dataset

srun \
  enroot import \
  -o /netscratch/$USER/python-3.11.13-bookworm.sqsh \
  docker://python:3.11.13-bookworm


srun  --container-mounts=/netscratch:/netscratch,$HOME:$HOME  --container-image=/netscratch/enroot/nvcr.io_nvidia_pytorch_24.06-py3.sqsh   --container-save=/netscratch/$USER/enroot/nvcr.io_nvidia_pytorch_24.06-py3.sqsh-pretrain.sqsh  --mem=100G   --time 04:00:00 --immediate=3600  --pty /bin/bash

srun  --container-mounts=/netscratch:/netscratch,$HOME:$HOME  --container-image=/netscratch/$USER/enroot/nvcr.io_nvidia_pytorch_24.06-py3.sqsh-pretrain.sqsh    --mem=100G   --time 04:00:00 --immediate=3600  --pty /bin/bash

In the README.MD: 

sbatch slurms/202410/datasets/no_truncation_sciroberta_tokenizer_pegasus/1.slurm


Pegasus DFKI - Train Roberta - Debug

sbatch slurms/202410/train/512_pegasus/debug.slurm


srun  --container-mounts=/netscratch:/netscratch,$HOME:$HOME  --container-image=/netscratch/enroot/nvcr.io_nvidia_pytorch_24.06-py3.sqsh  --container-save=/netscratch/$USER/enroot/nvcr.io_nvidia_pytorch_24.06-py3-pretrain_with_sotaro.sqsh  --mem=100G   --time 04:00:00 --immediate=3600  --pty /bin/bash

curl -LsSf https://astral.sh/uv/install.sh | sh


