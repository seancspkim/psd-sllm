"""
Benchmark parallel speculative decoding with one GPU dedicated to draft, and all others for individual targets.
Batched drafting version.
"""

import argparse
import json
import queue
import time
import threading
from concurrent.futures import ThreadPoolExecutor
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3ForCausalLM
from deepspec.modeling.dspark.qwen3 import Qwen3DSparkModel
from model import PSD, BLOCK
from engine import encode, get_cache

TARGET_ID = "Qwen/Qwen3-8B"
DRAFT_ID = "checkpoints/mdflash"
DTYPE = torch.bfloat16

# draft model for multiple target GPUs
class BatchedDraft:

    def __init__(self, draft, batch, capacity, device):
        self.draft = draft
        self.batch = batch
        self.capacity = capacity
        self.device = device
        self.stream = torch.cuda.Stream(device=device)
        self.backbone_graph = None
        self.refine_graph = None
        self.context_kv = None
        self.rows = torch.arange(batch, device=device)
        offsets = list(range(BLOCK + 1)) # offsets relative to start of verification block
        for a in range(BLOCK + 1):
            offsets.extend(range(a + 1, a + 1 + BLOCK))
        self.offsets = torch.tensor(offsets, device=device)[None]
        self.placeholders = torch.full((batch, (BLOCK + 1) * BLOCK), draft.mask_token_id, device=device, dtype=torch.long) # draft placeholders
        self.offsets_kv_update = torch.arange(BLOCK + 1, device=device) # offsets for potential kv cache update
        nqueries = BLOCK + 1 + (BLOCK + 1) * BLOCK # verification block + all draft placeholders
        self.q_indices = torch.arange(nqueries, device=device)[None, :, None] 
        self.kv_indices = torch.arange(capacity + nqueries, device=device)[None, None, :] 

    # parallel draft backbone for all requests that this drafter serves
    def backbone(self):
        # update kv cache from previous round
        kv = self.draft.project_context(self.update_h, self.update_pos)
        for (sk, sv), (k, v) in zip(self.context_kv, kv):
            idx = self.update_pos[:, None, :, None].expand_as(k)
            sk.scatter_(2, idx, k)
            sv.scatter_(2, idx.expand_as(v), v)
        q, kv = self.q_indices, self.kv_indices
        branch = ((q - BLOCK - 1) // BLOCK).clamp(max=BLOCK)
        branch_start = BLOCK + 1 + branch * BLOCK
        c = self.capacity
        
        # attention mask
        mask = (
            (kv < self.verify_idx[:, None, None])
            | ((q < BLOCK + 1) & (kv >= c) & (kv <= c + q))
            | ((q >= BLOCK + 1) & (kv >= c + branch_start)
               & (kv < c + branch_start + BLOCK))
            | ((q >= BLOCK + 1) & (kv >= c) & (kv <= c + branch))
        )

        tokens = torch.cat([self.spine, self.placeholders], dim=1)
        h = self.draft._forward_backbone(
            position_ids=self.offsets + self.verify_idx[:, None],
            attention_mask=mask[:, None],
            noise_embedding=self.draft.embed_tokens(tokens),
            context_kv=self.context_kv
        )[:, BLOCK + 1:]
        logits = self.draft.compute_logits(h)

        return (h.reshape(self.batch, BLOCK + 1, BLOCK, -1), logits.reshape(self.batch, BLOCK + 1, BLOCK, -1))

    # refinement module
    def refine(self):
        target_probs = self.target_probs
        draft_probs = self.draft_probs
        draft_tokens = self.spine[:, 1:]
        p = target_probs[:, :BLOCK].gather(-1, draft_tokens.unsqueeze(-1)).squeeze(-1)
        q = draft_probs.gather(-1, draft_tokens.unsqueeze(-1)).squeeze(-1)
        a = (p / q.clamp_min(1e-30)).clamp(max=1.0)
        accept_outcomes = torch.rand_like(a) < a
        accept_count = accept_outcomes.long().cumprod(dim=1).sum(dim=1)
        p = target_probs[self.rows, accept_count]
        q = draft_probs[self.rows, accept_count.clamp_max(BLOCK - 1)]
        r = torch.clamp(p - q, min=0.0) # residual distribution
        r_sum = r.sum(dim=-1, keepdim=True)
        r = torch.where(r_sum > 0, r / r_sum.clamp_min(1e-30), p)
        probs = torch.where((accept_count == BLOCK)[:, None], p, r)
        bonus_or_replacement = torch.multinomial(probs, 1)

        # refinement on selected branches
        draft_tokens, draft_logits = self.draft.sample_draft_tokens(
            self.logits[self.rows, accept_count],
            first_prev_token_ids=bonus_or_replacement.reshape(-1),
            hidden_states=self.h[self.rows, accept_count],
            temperature=1.0
        )
        draft_probs = torch.softmax(draft_logits.float(), dim=-1)
        info = torch.cat([accept_count[:, None], self.spine[:, 1:], bonus_or_replacement],dim=1)

        return accept_count, bonus_or_replacement, draft_tokens, draft_probs, info

    # capture CUDA graphs
    def capture(self):
        if self.backbone_graph is not None:
            return
        self.backbone()
        self.stream.synchronize()
        self.backbone_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.backbone_graph, stream=self.stream):
            self.h, self.logits = self.backbone()
        self.backbone_graph.replay()
        self.refine()
        self.stream.synchronize()

        self.refine_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.refine_graph, stream=self.stream):
            self.accept, self.bonus, self.tok, self.probs, self.info = self.refine()
        self.stream.synchronize()

        self.active_mask = torch.ones(self.batch, device=self.device, dtype=torch.long)
        self.advance_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.advance_graph, stream=self.stream):
            self.update_h.copy_(self.incoming_h)
            self.update_pos.copy_(self.verify_idx[:, None] + self.offsets_kv_update)
            self.verify_idx.add_((self.accept + 1) * self.active_mask)
            self.spine.copy_(torch.cat([self.bonus, self.tok], dim=1))
            self.draft_probs.copy_(self.probs)
        self.stream.synchronize()


# initialize a request on a target GPU and the corresponding slot on shared draft GPU
@torch.inference_mode()
def initialize_request(lane, batcher, i, prompt):
    ctx = prompt.shape[1] - 1
    with torch.cuda.stream(lane.target_stream):
        lane.cache.reset()
        inp = prompt.to(lane.target_device, non_blocking=True)
        h = lane.prefill(lane.target_model, inp[:, :-1], lane.cache)
        h = h.to(batcher.device, non_blocking=True)

    batcher.stream.wait_stream(lane.target_stream)
    cond = prompt[:, -1:].to(batcher.device)
    tok, probs = lane.first_draft(h, cond, ctx)
    positions = torch.arange(ctx, device=batcher.device)[None]
    kv = batcher.draft.project_context(h, positions)
    b = batcher.batch
    cap = batcher.capacity
    dev = batcher.device

    if batcher.context_kv is None:
        batcher.context_kv = tuple((k.new_zeros((b, *k.shape[1:-2], cap, k.shape[-1])), v.new_zeros((b, *v.shape[1:-2], cap, v.shape[-1]))) for k, v in kv)

        batcher.spine = torch.empty((b, BLOCK+1), device=dev, dtype=torch.long)
        batcher.draft_probs = probs.new_empty((b, *probs.shape[1:]))
        batcher.verify_idx = torch.empty(b, device=dev, dtype=torch.long)
        batcher.update_pos = torch.empty((b, BLOCK+1), device=dev, dtype=torch.long)
        batcher.update_h = h.new_zeros((b, BLOCK+1, h.shape[-1]))
        batcher.incoming_h = torch.empty_like(batcher.update_h)
        batcher.target_probs = probs.new_full((b, BLOCK+1, probs.shape[-1]), 1/probs.shape[-1])

    for (sk, sv), (k, v) in zip(batcher.context_kv, kv):
        sk[i:i+1, :, :ctx].copy_(k)
        sv[i:i+1, :, :ctx].copy_(v)

    batcher.spine[i:i+1].copy_(torch.cat([cond, tok], dim=1))
    batcher.draft_probs[i:i+1].copy_(probs)
    batcher.verify_idx[i].fill_(ctx)
    batcher.update_h[i].zero_()
    batcher.update_pos[i].copy_(cap - BLOCK - 1 + batcher.offsets_kv_update)

    return ctx

# main decoding loop
@torch.inference_mode()
def decode(lanes, b, initial, requests, maxlen, eos_ids, barrier=None):
    indices = []
    lengths = [0] * len(lanes)
    active = [True] * len(lanes)
    total = rounds = completed = 0
    with torch.cuda.device(b.device), torch.cuda.stream(b.stream):
        if barrier is not None:
            barrier.wait()

        # initialize requests
        for i, lane in enumerate(lanes):
            indices.append(initialize_request(lane, b, i, initial[i]))
        b.stream.synchronize()

        # capture CUDA graphs
        for i, lane in enumerate(lanes):
            if lane.target_graph is None:
                with torch.cuda.device(lane.target_device):
                    with torch.cuda.stream(lane.target_stream):
                        block = b.spine[i:i+1].to(lane.target_device)
                        lane.capture_target_graph(lane.cache, indices[i], block)
                lane.target_stream.synchronize()
        b.capture()
        b.active_mask.fill_(1)
        ready_event = torch.cuda.Event()
        while any(active):
            # launch backbone and target
            ready_event.record(b.stream)
            b.backbone_graph.replay()
            outputs = {}
            for i, lane in enumerate(lanes):
                if active[i]:
                    lane.copy_stream.wait_event(ready_event)
                    with torch.cuda.stream(lane.copy_stream):
                        with torch.cuda.stream(lane.target_stream):
                            lane.static_verification_block.copy_(b.spine[i:i+1], non_blocking=True)
                            lane.static_target_verify_idx.fill_(indices[i])
                            lane.target_graph.replay()
                            outputs[i] = (lane.static_target_probs, lane.static_target_context)
            for i, (p, h) in outputs.items():
                lane = lanes[i]
                with torch.cuda.stream(lane.target_stream):
                    with torch.cuda.stream(lane.copy_stream):
                        b.target_probs[i:i+1].copy_(p, non_blocking=True)
                        b.incoming_h[i:i+1].copy_(h, non_blocking=True)
                b.stream.wait_stream(lane.copy_stream)

            # verification and refinement
            b.refine_graph.replay()
            info = b.info.cpu().tolist()
            replacements = []
            for i, row in enumerate(info):
                if not active[i]:
                    continue
                count = row[0]
                added = (row[1:1+count] + [row[-1]])[:maxlen-lengths[i]]
                eos = False
                for j, tok in enumerate(added):
                    if tok in eos_ids:
                        added = added[:j+1]
                        eos = True
                        break
                total += len(added)
                lengths[i] += len(added)
                rounds += 1
                if eos or lengths[i] >= maxlen:
                    completed += 1
                    try:
                        new_prompt = requests.get_nowait()
                        replacements.append((i, new_prompt))
                    except queue.Empty:
                        active[i] = False
                        b.active_mask[i].zero_()
                else:
                    indices[i] += count + 1
            b.advance_graph.replay()

            # initialize new requests
            for i, new_prompt in replacements:
                indices[i] = initialize_request(lanes[i], b, i, new_prompt)
                lengths[i] = 0
        b.stream.synchronize()

    return total, rounds, completed

@torch.inference_mode()
def main():
    # ----------------------------------------------------------------------
    # setup

    p = argparse.ArgumentParser()
    p.add_argument("--targets", type=int, default=7) # number of target devices
    p.add_argument("--group-size", type=int, default=4) # max number of target runs that get batched into a draft
    p.add_argument("--prompt", default="Explain quantum mechanics.")
    p.add_argument("--dataset", default=None)
    p.add_argument("--requests", type=int, default=56) # total number of inference requests
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--profile", action="store_true")
    args = p.parse_args()
    torch.manual_seed(args.seed)

    device = torch.device(f"cuda:{torch.cuda.device_count()-1}")
    tokenizer = AutoTokenizer.from_pretrained(TARGET_ID)

    # use benchmark dataset (as priority over prompt)
    if args.dataset:
        with open(args.dataset) as f:
            texts = [json.loads(line)["turns"][0] for line in f if line.strip()][:args.requests]
    # else, use supplied or default prompt
    else:
        texts = [args.prompt] * args.requests

    prompts = [encode(tokenizer, text) for text in texts]

    maxlen = max(x.shape[1] for x in prompts) # maxlen prompt
    maxlen += args.max_new_tokens + BLOCK + 1 # maxlen prompt + maxlen response + extra verification block
    # common KV cache capacity per request
    capacity = max(1024, ((maxlen+511)//512)*512)

    draft = Qwen3DSparkModel.from_pretrained(DRAFT_ID, dtype=DTYPE, attn_implementation="sdpa").to(device).eval().requires_grad_(False)
    workers = []
    for i in range(args.targets):
        target = Qwen3ForCausalLM.from_pretrained(TARGET_ID, dtype=DTYPE, attn_implementation="sdpa").eval().requires_grad_(False)
        
        # effectively, # of targets = # of PSD instances = # of workers
        # set up worker
        worker = PSD(target, draft, target_device=f"cuda:{i}", draft_device=device).eval()
        worker.copy_stream = torch.cuda.Stream(device=device)
        worker.cache = get_cache(worker, capacity)
        workers.append(worker)

    # group workers and create a batched draft instance for each group
    groups = []
    for i in range(0, args.targets, args.group_size):
        subset = workers[i:i+args.group_size]
        batcher = BatchedDraft(draft, len(subset), capacity, device)
        groups.append((subset, batcher))
    torch.cuda.synchronize(device)
    eos = workers[0].target_model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])

    # warmup
    for subset, batcher in groups:
        decode(subset, batcher, prompts[:len(subset)], queue.Queue(), 16, eos_ids)

    requests = queue.Queue()
    for prompt in prompts[args.targets:]:
        # all requests (prompts) except the initial set (to be drawn from queue)
        requests.put(prompt)
    initial_prompts = prompts[:args.targets] # initial set of prompts
    initial_prompts = [initial_prompts[i:i+args.group_size] for i in range(0, args.targets, args.group_size)]

    barrier = threading.Barrier(len(groups)+1) # synchro all the groups
    if args.profile:
        torch.cuda.profiler.start()
    t0 = time.perf_counter()

    # ----------------------------------------------------------------------
    # generation

    with ThreadPoolExecutor(max_workers=len(groups)) as executor:
        futures = [executor.submit(decode, subset, batcher, first, requests, args.max_new_tokens, eos_ids, barrier) for (subset, batcher), first in zip(groups, initial_prompts)]

        barrier.wait()
        results = [f.result() for f in futures]

    # ----------------------------------------------------------------------
    # stats

    t1 = time.perf_counter()
    dt = t1 - t0
    if args.profile:
        torch.cuda.profiler.stop()

    ntokens = sum(x[0] for x in results) # number of tokens generated
    nrounds = sum(x[1] for x in results)

    print(f"\nNumber of generated tokens: {ntokens}")
    print(f"Time elapsed: {dt:.3f}s")
    print(f"Aggregate throughput: {ntokens/dt:.2f} tok/s")
    print(f"Throughput per GPU: {ntokens/dt/(args.targets + 1):.2f} tok/s")
    print(f"Throughput per target: {ntokens/dt/args.targets:.2f} tok/s")
    print(f"Avg tokens/round: {ntokens/nrounds:.3f}")


if __name__ == "__main__":
    main()
