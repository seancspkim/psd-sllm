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

## Evaluation

Prepare the benchmark dataset:

```bash
python prepare.py
```

This creates `eval_datasets/mini_bench.jsonl` containing 303 requests (10% of the benchmarks specified in `TASKS` inside `eval.py`).

Evaluate parallel speculative decoding with a shared drafter, e.g. on 8 GPUs:

```bash
python bench.py \
    --targets 7 --group-size 7 \
    --dataset eval_datasets/mini_bench.jsonl \
    --requests 303 --max-new-tokens 512
```

This uses `--targets` target GPUs and batches their draft into groups of size `--group-size` or smaller. Different groups execute independently on the shared draft GPU using separate CUDA streams. For evaluating across multiple configurations, e.g. 2 to 8 GPUs without batched drafting:

```bash
for n in {1..7}; do
    python bench.py \
        --targets "$n" --group-size 1 \
        --dataset eval_datasets/mini_bench.jsonl \
        --requests 303 --max-new-tokens 512
done
```

## Profiling

To run profiling, e.g. on 8 GPUs (1 draft GPU, 7 target GPUs):

```bash
bash profiling.sh 7
```

This profiles parallel speculative decoding with a shared drafter using NVIDIA Nsight Systems and generates:

1. `profiles/psd_7x1.nsys-rep`
2. `profiles/psd_7x1.sqlite`

## File structure

```
.
├── LICENSE
├── NOTICE
├── README.md
├── bench.py                      # Evaluate parallel speculative decoding with a shared drafter
├── deepspec
│   ├── eval
│   │   ├── base_evaluator.py     # Evaluation framework
│   │   ├── dspark                # Evaluator: DSpark, DFlash
│   │   └── eagle3                # Evaluator: EAGLE-3
│   └── ...
├── engine.py                     # Inference engine
├── eval.py                       # Evaluate
├── eval_ar.py                    # Evaluate autoregressive baseline
├── eval_datasets                 # Benchmark datasets
├── model.py                      # Parallel speculative decoding framework
├── prepare.py                    # Prepare benchmark dataset
├── profiling.sh                  # Profile parallel speculative decoding with a shared drafter
├── psd_evaluator.py              # Evaluator: parallel speculative decoding
├── requirements.txt
└── results
    ├── benchmarks                # Benchmark results
    ├── profiles                  # Nsight Systems reports and SQLite traces
    ├── contention_summary.txt    # Draft execution overlap and contention stats
    ├── environment.txt           # Hardware and software config
    ├── profile_summary.txt       # CUDA graph execution latency stats
    └── run.log                   # Run log
```

## AI use

- Debugging (`bench.py`), profiling execution, and organizing results (`results/`).

## Acknowledgements

- This repository builds on [DeepSpec](https://github.com/deepseek-ai/DeepSpec).
- The implementation of parallel speculative decoding is based on [DPara: When Parallel Drafter Meets Parallel Speculative Decoding](https://arxiv.org/abs/2609.27396) (Liu et al., 2026).

## License

MIT