#!/bin/bash
set -euo pipefail

n=$1
mkdir -p profiles/independent

out="profiles/independent/n${n}_g1"

nsys profile \
    --trace=cuda,nvtx \
    --sample=none \
    --cuda-graph-trace=graph \
    --capture-range=cudaProfilerApi \
    --capture-range-end=stop \
    -o "$out" \
    python bench_indep.py \
        --targets "$n" \
        --dataset eval_datasets/mini_bench.jsonl \
        --max-new-tokens 512

nsys export \
    --type sqlite \
    --output "${out}.sqlite" \
    "${out}.nsys-rep"