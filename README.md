# Parallel, Parallel, Parallel Speculative Decoding

Course project for Scaling LLMs: Systems, Optimizations, and Emerging Paradigms.

## Setup

To install dependencies:

```bash
pip install -r requirements.txt
```

Our framework uses [MDFlash](https://huggingface.co/seankim42/Qwen3-8B-MDFlash) as the drafter for parallel speculative decoding. To download:

```bash
hf download seankim42/Qwen3-8B-MDFlash --local-dir checkpoints/mdflash
```

To generate with parallel speculative decoding on 2 GPUs:

```bash
CUDA_VISIBLE_DEVICES=0,1 python engine.py --prompt "Explain quantum mechanics."
```

## Profiling

Prepare the benchmark dataset:

```bash
python prepare.py
```

This creates `eval_datasets/mini_bench.jsonl` containing about 150 requests (5% of the benchmarks specified in `TASKS` inside `eval.py`).

Profile parallel speculative decoding with batched draft computations, e.g. on 8 GPUs (7 target GPUs and 1 draft GPU):

```bash
bash profiling.sh 7
```

For independent concurrent draft computations (still shared draft GPU), e.g. on 8 GPUs:

```bash
bash profiling_indep.sh 7
```

Both scripts run profiling using NVIDIA Nsight Systems and generate reports (`.nsys-rep`) and exported SQLite databases (`.sqlite`) in `profiles/batched/` and `profiles/independent/`.

For profiling multiple configurations, e.g. from 2 to 8 GPUs:

```bash
for n in {1..7}; do
    bash profiling.sh "$n"
done

for n in {1..7}; do
    bash profiling_indep.sh "$n"
done
```

## File structure

```
.
├── LICENSE
├── NOTICE
├── README.md
├── bench.py                      # Benchmark with batched drafting
├── bench_indep.py                # Benchmark with independent drafting
├── deepspec
│   ├── eval
│   │   ├── base_evaluator.py     # Evaluation framework
│   │   ├── dspark                # Evaluator: DSpark, DFlash
│   │   └── eagle3                # Evaluator: EAGLE-3
│   └── ...
├── deliverables                  # Final project paper and presentation
├── engine.py                     # Inference engine
├── eval.py                       # Evaluate
├── eval_ar.py                    # Evaluate autoregressive baseline
├── eval_datasets                 # Benchmark datasets
├── model.py                      # Parallel speculative decoding framework
├── prepare.py                    # Prepare benchmark dataset
├── profiling.sh                  # Profile batched drafting
├── profiling_indep.sh            # Profile independent drafting
├── psd_evaluator.py              # Evaluator: parallel speculative decoding
├── requirements.txt
└── profiles
    ├── batched                   # Batched drafting profiles
    ├── independent               # Independent drafting profiles
    ├── environment.txt           # Hardware and software config
    └── summary.txt               # Profiling results
```

## Team Information

T14 — Sean Kim (dk3058)

## AI use

- Implementing and debugging profiling (`bench.py`, `bench_indep.py`).

## Acknowledgements

- This repository builds on [DeepSpec](https://github.com/deepseek-ai/DeepSpec).
- The implementation of parallel speculative decoding is based on [DPara: When Parallel Drafter Meets Parallel Speculative Decoding](https://arxiv.org/abs/2609.27396) (Liu et al., 2026).

## License

MIT