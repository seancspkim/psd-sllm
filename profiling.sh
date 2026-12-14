#!/bin/bash
set -e

n=$1
mkdir -p profiles

nsys profile \
    --trace=cuda,nvtx \
    --sample=none \
    --cuda-graph-trace=graph \
    --capture-range=cudaProfilerApi \
    --capture-range-end=stop \
    -o "profiles/psd_${n}x1" \
    python bench.py \
        --targets "$n" --group-size "$n" \
        --prompt "Explain quantum mechanics." \
        --requests $((2*n)) --max-new-tokens 512 \
        --profile

nsys export \
    --type sqlite \
    --output "profiles/psd_${n}x1.sqlite" \
    "profiles/psd_${n}x1.nsys-rep"