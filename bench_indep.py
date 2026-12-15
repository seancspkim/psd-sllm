"""
Benchmark parallel speculative decoding with one GPU dedicated to draft, and all others for individual targets.
Independent drafting version.
"""

import argparse
import json
import queue
import torch

from bench import (
    BatchedDraft, initialize_request, decode, PSD, BLOCK, TARGET_ID, DRAFT_ID,
    DTYPE, AutoTokenizer, Qwen3ForCausalLM, Qwen3DSparkModel, encode, get_cache
)

@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--targets", type=int, required=True)
    p.add_argument("--prompt", default="Explain quantum mechanics.")
    p.add_argument("--dataset", default=None)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    torch.manual_seed(args.seed)

    n = args.targets
    assert torch.cuda.device_count() >= n + 1
    device = torch.device(f"cuda:{torch.cuda.device_count()-1}")
    tokenizer = AutoTokenizer.from_pretrained(TARGET_ID)

    if args.dataset:
        with open(args.dataset) as f:
            texts = [json.loads(line)["turns"][0] for line in f if line.strip()]
    else:
        texts = [args.prompt] * (2 * n)

    prompts = [encode(tokenizer, text) for text in texts]
    assert len(prompts) >= n
    pending = iter(prompts[n:])
    required = max(p.shape[1] for p in prompts) + args.max_new_tokens + BLOCK + 1
    capacity = max(1024, ((required + 511) // 512) * 512)

    draft = Qwen3DSparkModel.from_pretrained(DRAFT_ID, dtype=DTYPE, attn_implementation="sdpa").to(device).eval().requires_grad_(False)
    lanes = []
    batchers = []

    for i in range(n):
        target = Qwen3ForCausalLM.from_pretrained(TARGET_ID, dtype=DTYPE, attn_implementation="sdpa").eval().requires_grad_(False)
        lane = PSD(target, draft, target_device=f"cuda:{i}", draft_device=device).eval()
        lane.copy_stream = torch.cuda.Stream(device=device)
        lane.cache = get_cache(lane, capacity)
        lanes.append(lane)
        batchers.append(BatchedDraft(draft, 1, capacity, device))

    eos = lanes[0].target_model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])

    for i, (lane, b) in enumerate(zip(lanes, batchers)):
        decode([lane], b, [prompts[i]], queue.Queue(), 16, eos_ids)

    torch.cuda.synchronize(device)
    indices = []
    lengths = [0] * n
    active = [True] * n
    ready = [torch.cuda.Event() for _ in range(n)]
    torch.cuda.profiler.start()

    for i, (lane, b) in enumerate(zip(lanes, batchers)):
        with torch.cuda.device(device), torch.cuda.stream(b.stream):
            indices.append(initialize_request(lane, b, 0, prompts[i]))
            b.active_mask.fill_(1)
        b.stream.synchronize()

    round_id = 0
    while any(active):
        ids = [i for i in range(n) if active[i]]
        k = len(ids)

        for i in ids:
            ready[i].record(batchers[i].stream)

        for i in ids:
            lane, b = lanes[i], batchers[i]
            lane.copy_stream.wait_event(ready[i])
            with torch.cuda.stream(lane.copy_stream):
                with torch.cuda.stream(lane.target_stream):
                    lane.static_verification_block.copy_(b.spine, non_blocking=True)
                    lane.static_target_verify_idx.fill_(indices[i])
                    with torch.cuda.nvtx.range(f"PSD_TARGET/r={round_id}/k={k}/lane={i}"):
                        lane.target_graph.replay()

        for i in ids:
            b = batchers[i]
            with torch.cuda.stream(b.stream):
                with torch.cuda.nvtx.range(f"PSD_BACKBONE/r={round_id}/k={k}/lane={i}"):
                    b.backbone_graph.replay()

        for i in ids:
            lane, b = lanes[i], batchers[i]
            lane.copy_stream.wait_stream(lane.target_stream)
            with torch.cuda.stream(lane.target_stream):
                with torch.cuda.stream(lane.copy_stream):
                    b.target_probs.copy_(lane.static_target_probs, non_blocking=True)
                    b.incoming_h.copy_(lane.static_target_context, non_blocking=True)
            b.stream.wait_stream(lane.copy_stream)

        for i in ids:
            b = batchers[i]
            with torch.cuda.stream(b.stream):
                with torch.cuda.nvtx.range(f"PSD_REFINE/r={round_id}/k={k}/lane={i}"):
                    b.refine_graph.replay()

        for i in ids:
            lane, b = lanes[i], batchers[i]
            with torch.cuda.stream(b.stream):
                row = b.info.cpu().tolist()[0]
                count = row[0]
                added = (row[1:1+count] + [row[-1]])[:args.max_new_tokens-lengths[i]]
                eos = False

                for j, token in enumerate(added):
                    if token in eos_ids:
                        added = added[:j+1]
                        eos = True
                        break

                lengths[i] += len(added)
                b.advance_graph.replay()

                if eos or lengths[i] >= args.max_new_tokens:
                    new_prompt = next(pending, None)
                    if new_prompt is None:
                        active[i] = False
                    else:
                        indices[i] = initialize_request(lane, b, 0, new_prompt)
                        lengths[i] = 0
                else:
                    indices[i] += count + 1

        round_id += 1

    for lane, b in zip(lanes, batchers):
        lane.target_stream.synchronize()
        lane.copy_stream.synchronize()
        b.stream.synchronize()

    torch.cuda.profiler.stop()
    print(f"Completed profiling: {n} independent drafts")

if __name__ == "__main__":
    main()