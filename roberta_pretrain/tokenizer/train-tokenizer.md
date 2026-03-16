srun \
    --container-mounts=/netscratch:/netscratch,$HOME:$HOME \
    --container-workdir=/netscratch/lfoppiano/scilons/harvesting \
    --container-image=/netscratch/lfoppiano/enroot/python-3.11.13-bookworm.sqsh \
    --container-save=/netscratch/lfoppiano/enroot/python-3.11.13-bookworm-uv.sqsh \
    --mem=100G \
    --time 04:00:00 \
    --immediate=3600 \
    --pty /bin/bash

srun \
    --container-mounts=/netscratch:/netscratch,$HOME:$HOME \
    --container-workdir=/netscratch/lfoppiano/scilons/harvesting \
    --container-image=/netscratch/lfoppiano/enroot/python-3.11.13-bookworm-uv.sqsh \
    --container-save=/netscratch/lfoppiano/enroot/python-3.11.13-bookworm-uv-tokenizer.sqsh \
    --mem=100G \
    --time 04:00:00 \
    --immediate=3600 \
    --pty /bin/bash

srun \
    --container-mounts=/netscratch:/netscratch,$HOME:$HOME \
    --container-workdir=/netscratch/lfoppiano/scilons/harvesting \
    --container-image=/netscratch/lfoppiano/enroot/python-3.11.13-bookworm-uv.sqsh \
    --mem=100G \
    --time 04:00:00 \
    --immediate=3600 \
    --pty /bin/bash


srun -K \
    --container-mounts=/netscratch:/netscratch,$HOME:$HOME \
    --container-workdir=/netscratch/lfoppiano/scilons/roberta-pretrain \
    --container-image=/netscratch/lfoppiano/enroot/python-3.11.13-bookworm-uv.sqsh \
    --mem=100G \
    -p batch,V100-16GB \
    --nodes=1 \
    --ntasks=1 \
    --cpus-per-task=32 \
    --time=3-00:00 \
    ./.venv/bin/python \
    -m roberta_pretrain.tokenizer.train_tokenizer \
    --data-dir /netscratch/lfoppiano/scilons/datasets/texts_pq_4-deduped-Eng_Latn \
    --vocab-size 50265 \
    --output-dir /netscratch/lfoppiano/scilons/tokenizers/sciroberta-tokenizer-50k