"""
Benchmark serial (DSpark) speculative decoding with replicas across GPUs.
"""

import argparse
import json
import time
import torch
import torch.multiprocessing as mp
from deepspec.eval.dspark import Qwen3DSparkEvaluator
from deepspec.eval.base_evaluator import resolve_stop_token_ids
from engine import encode

TARGET_ID = "Qwen/Qwen3-8B"

# the "main()" for each GPU
@torch.inference_mode()
def worker(rank, args, prompts, ready, start, results):
    # ----------------------------------------------------------------------
    # setup
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed + rank)
    evaluator = Qwen3DSparkEvaluator.__new__(Qwen3DSparkEvaluator)
    evaluator.device = device
    evaluator.global_rank = rank
    evaluator.world_size = 1
    evaluator.args = argparse.Namespace(
        target_name_or_path=TARGET_ID,
        draft_name_or_path=args.draft,
        max_new_tokens=args.max_new_tokens,
        temperature=1.0,
        confidence_threshold=0.0,
        tensorboard_dir=None,
        step=None,
    )
    evaluator.target_model, evaluator.draft_model, evaluator.tokenizer = (evaluator.build_models())
    evaluator.confidence_head_recorder = None
    eos_ids = resolve_stop_token_ids(evaluator.target_model, evaluator.tokenizer)
    inputs = [encode(evaluator.tokenizer, text).to(device) for text in prompts]
    ntokens = 0 # number of tokens generated

    # ----------------------------------------------------------------------
    # warmup

    evaluator.generate_one_sample(input_ids=inputs[0],stop_token_ids=eos_ids)
    torch.cuda.synchronize(device)
    ready.put(rank)
    start.wait() # wait until all workers are ready

    # ----------------------------------------------------------------------
    # generate

    # for all prompts assigned to this worker
    for prompt in inputs:
        # generate and update output token count
        response = evaluator.generate_one_sample(input_ids=prompt, stop_token_ids=eos_ids)
        ntokens += response.num_output_tokens
    torch.cuda.synchronize(device)
    t = time.perf_counter() # timestamp
    results.put((rank, ntokens, t))

# main main()
def main():
    # ----------------------------------------------------------------------
    # setup

    p = argparse.ArgumentParser()
    p.add_argument("--draft", default="deepseek-ai/dspark_qwen3_8b_block7") # dspark
    p.add_argument("--prompt", default="Explain quantum mechanics.")
    p.add_argument("--dataset", default=None)
    p.add_argument("--requests", type=int, default=56) # total number of inference requests
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    ngpus = torch.cuda.device_count() # number of GPUs

    # use benchmark dataset (as priority over prompt)
    if args.dataset:
        with open(args.dataset) as f:
            prompts = [json.loads(line)["turns"][0] for line in f if line.strip()][:args.requests]
    # else, use supplied or default prompt
    else:
        prompts = [args.prompt] * args.requests

    ctx = mp.get_context("spawn") # launch worker processes
    ready = ctx.Queue() # to signal that workers are ready after warmup
    results = ctx.Queue() # to collect results from workers
    start = ctx.Event() # to signal start of generation

    # create and launch one process per GPU and assign prompts to them
    processes = [ctx.Process(target=worker, args=(i, args, prompts[i::ngpus], ready, start, results)) for i in range(ngpus)]
    for process in processes:
        process.start()

    # wait for all workers to get ready
    for _ in processes:
        rank = ready.get()
        print(f"Ready GPU: {rank}", flush=True)
    t0 = time.perf_counter()

    # ----------------------------------------------------------------------
    # generate

    start.set() # signal start to all workers
    rows = [results.get() for _ in processes] # collect results from all workers (rank, ntokens, completion time)
    elapsed = max(row[2] for row in rows) - t0 # time until last worker finishes generation

    # ----------------------------------------------------------------------
    # stats

    # wait for all workers to exit
    for process in processes:
        process.join()

    tokens = sum(row[1] for row in rows) # total number of generated tokens across all workers
    print(f"\nNumber of GPUs: {ngpus}")
    print(f"Number of generated tokens: {tokens}")
    print(f"Time elapsed: {elapsed:.3f}s")
    print(f"Aggregate throughput: {tokens/elapsed:.2f} tok/s")
    print(f"Throughput per GPU: {tokens/elapsed/ngpus:.2f} tok/s")


if __name__ == "__main__":
    main()