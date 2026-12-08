# Scaling Parallel Speculative Decoding

Repository for Scaling LLMs: Systems, Optimizations, and Emerging Paradigms. 

## install

```bash
pip install -r requirements.txt
```

## quick start

Download the M-DFlash draft model:

```bash
pip install modelscope
modelscope download --model fvliang/Qwen3-8B-MDFlash --local_dir checkpoints/mdflash
```

Run parallel speculative decoding:

```bash
python engine.py --prompt "What is quantum mechanics."
```

## goal

Test how many target forward GPUs a single parallel draft GPU can support without slowing down the target forwards (relative to 1 to 1 setup):
- one may want to maximize speed on a subset of inference requests (eg by using DPara style which reports fastest speedups); in this case, the question of how many target forwards a single parallel draft GPU supports can be a useful result to find out
- if this number is large, and larger than the count at which DPara-style PSD would beat DSpark in per-gpu end-to-end throughput, this can be a useful result

## todos

- Implement multi-GPU setup: 1 GPU dedicated to drafting and all other GPUs dedicated to target 
- Optimize so that per GPU target forward pass latency is unchanged
- Schedule backbone computations (launching one each time it is required or possibly combining a few and performing them in parallel, eg by communicating where all target forward passes stand)
- Benchmark on ~8x GPUs against all GPUs dedicated to DSpark (fast non-parallel SD framework), and against baseline (without SD)
- Benchmark 1 to 1 setup on same hardware
- Profile ~8x GPU setup to estimate how many target GPUs a single draft GPU can support without slowing down any target GPU

## acknowledgments

This repository builds on [DeepSpec](https://github.com/deepseek-ai/DeepSpec). The implementation of parallel speculative decoding is based on [DPara: When Parallel Drafter Meets Parallel Speculative Decoding](https://arxiv.org/abs/2609.27396)
(Liu et al., 2026).