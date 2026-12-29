"""Data parallel by hand: every worker has a full copy and its own rows.

    torchrun --nproc-per-node 2 scripts/ddp.py
"""
import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")   # one machine only

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
from nimbu import load, make_rows, to_prompt  # noqa: E402

cli = argparse.ArgumentParser()
cli.add_argument("--same-rows", action="store_true", help="mistake on purpose: no split between workers")
cli.add_argument("--no-rank-check", action="store_true", help="mistake on purpose: every worker prints")
cli.add_argument("--layers", type=int, help="keep only the first N layers, for computers with little RAM")
cli = cli.parse_args()

dist.init_process_group("gloo")                  # use "nccl" on NVIDIA GPUs
rank, world = dist.get_rank(), dist.get_world_size()
if 8 % world:
    raise SystemExit("use 1, 2, 4 or 8 workers, so that a batch of 8 splits evenly")
torch.set_num_threads(max(1, 4 // world))        # share the CPU fairly
model, tok = load(on="cpu")
if cli.layers:
    model.model.layers = model.model.layers[:cli.layers]
    model.config.num_hidden_layers = cli.layers
model = DDP(model, gradient_as_bucket_view=True)  # share memory with the gradients
opt = torch.optim.AdamW(model.parameters(), lr=1e-4, foreach=False)   # one weight table at a time, saves RAM
rows = make_rows(64)
rows = rows[:64 // world] if cli.same_rows else rows[rank::world]   # each worker takes its own share
BATCH = 8 // world


def batch(some):
    """Prompt and answer as one padded batch. Prompt and padding get the label -100."""
    ids, labels = [], []
    for r in some:
        p = tok(tok.apply_chat_template(to_prompt(r["message"]), tokenize=False, add_generation_prompt=True),
                add_special_tokens=False)["input_ids"]
        a = tok(r["ticket"] + tok.eos_token, add_special_tokens=False)["input_ids"]
        ids.append(p + a)
        labels.append([-100] * len(p) + a)
    top = max(map(len, ids))
    pad = lambda xs, v: torch.tensor([x + [v] * (top - len(x)) for x in xs])
    return {"input_ids": pad(ids, tok.pad_token_id), "labels": pad(labels, -100),
            "attention_mask": torch.tensor([[1] * len(x) + [0] * (top - len(x)) for x in ids])}


start = time.time()
for step in range(8):
    loss = model(**batch(rows[step * BATCH:(step + 1) * BATCH])).loss
    loss.backward()                              # DDP averages the gradients here
    opt.step()
    opt.zero_grad()
took = time.time() - start

total = sum(p.double().sum().item() for p in model.parameters())
for turn in range(world):                        # print in order
    if turn == rank:
        print(f"worker {rank}: rows {len(rows)}, last loss {loss.item():.3f}, weights sum {total:.6f}", flush=True)
    dist.barrier()
if rank == 0 or cli.no_rank_check:               # only rank 0 prints and saves
    print(f"8 steps of 8 rows in {took:.1f} s on {world} worker(s)", flush=True)
dist.destroy_process_group()
