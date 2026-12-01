#!/usr/bin/env bash
# push_t1 architecture/scale queue (80k cosine steps, no dropout), results under runs/push_t2_arch
cd "$(dirname "$0")/.." || exit 1
COMMON="--task push_t --dataset runs/push_t1/dataset.pt --out runs/push_t2_arch --lr-schedule cosine --max-steps 80000 --patience 1000000000"
.venv/bin/python scripts/compare_encoders.py $COMMON --encoders bicross_transformer
.venv/bin/python scripts/compare_encoders.py $COMMON --encoders joint_transformer --tf-layers 6 --ffn-mult 4
.venv/bin/python scripts/compare_encoders.py $COMMON --encoders joint_transformer --sizes 256x512x3 --ffn-mult 4
