"""
Prepare benchmark dataset (1/10 of DeepSpec full benchmark).
"""

from eval import TASKS

with open("eval_datasets/mini_bench.jsonl", "w") as out:
    for task, n in TASKS:
        with open(f"eval_datasets/{task}.jsonl") as f:
            rows = [line for line in f if line.strip()]

        rows = rows[:round(n / 10)]
        out.writelines(rows)