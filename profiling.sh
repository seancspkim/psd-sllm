#!/bin/bash
set -euo pipefail

n=$1
dataset="eval_datasets/mini_bench.jsonl"
requests=$(wc -l < "$dataset")
mkdir -p profiles/batched

out="profiles/batched/n${n}_g${n}"

nsys profile \
    --trace=cuda,nvtx \
    --sample=none \
    --cuda-graph-trace=graph \
    --capture-range=cudaProfilerApi \
    --capture-range-end=stop \
    -o "$out" \
    python bench.py \
        --targets "$n" \
        --group-size "$n" \
        --dataset "$dataset" \
        --requests "$requests" \
        --max-new-tokens 512 \
        --profile

nsys export \
    --type sqlite \
    --output "${out}.sqlite" \
    "${out}.nsys-rep"