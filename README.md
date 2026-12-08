# Scaling Parallel Speculative Decoding

Repository for Scaling LLMs: Systems, Optimizations, and Emerging Paradigms. 

## install

```bash
pip install -r requirements.txt
```

## quick start

Download the M-DFlash draft model:

```bash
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

- Implement 1 to 7 GPU setup
- Schedule backbone computations for best efficiency
- Run benchmarks against 8X non-parallel SD setups
- Profile against 1 to 1 GPU setup vs 1 to 7 and estimate the num of target GPUs a single draft GPU can handle without slowing them down

## acknowledgments

This repository builds on [DeepSpec](https://github.com/deepseek-ai/DeepSpec). The implementation of parallel speculative decoding is based on [DPara: When Parallel Drafter Meets Parallel Speculative Decoding](https://arxiv.org/abs/2609.27396)
(Liu et al., 2026).