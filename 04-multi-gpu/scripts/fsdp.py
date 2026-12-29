"""Sharded training with FSDP2: every worker stores only a slice of each layer.

    torchrun --nproc-per-node 4 scripts/fsdp.py            # train 3 steps, save a checkpoint
    torchrun --nproc-per-node 2 scripts/fsdp.py --resume   # load it on another number of workers
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")   # one machine only

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
from nimbu import load, make_rows  # noqa: E402

cli = argparse.ArgumentParser()
cli.add_argument("--resume", action="store_true")
cli.add_argument("--ckpt", default="runs/fsdp", help="checkpoint folder")
cli.add_argument("--layers", type=int, help="keep only the first N layers, for computers with little RAM")
cli = cli.parse_args()

one = dist.ProcessGroupGloo._Options()
one._threads = 1                                 # Gloo on macOS can crash when transfers overlap
dist.init_process_group("gloo", pg_options=one)  # use "nccl" on NVIDIA GPUs, without pg_options
rank, world = dist.get_rank(), dist.get_world_size()
torch.set_num_threads(max(1, 4 // world))
model, tok = load(on="cpu")
if cli.layers:
    model.model.layers = model.model.layers[:cli.layers]
    model.config.num_hidden_layers = cli.layers
whole = sum(p.numel() for p in model.parameters())
mesh = init_device_mesh("cpu", (world,))
for layer in model.model.layers:                 # shard block by block
    fully_shard(layer, mesh=mesh)
fully_shard(model, mesh=mesh)                    # then whatever is left
opt = torch.optim.AdamW(model.parameters(), lr=1e-4, foreach=False)

if cli.resume:
    m, o = get_state_dict(model, opt)
    state = {"model": m, "opt": o}
    dcp.load(state, checkpoint_id=cli.ckpt)
    set_state_dict(model, opt, model_state_dict=state["model"], optim_state_dict=state["opt"])

# every worker sees the same small batch, so the losses do not depend on the number of workers
texts = [r["message"] + " " + r["ticket"] + tok.eos_token for r in make_rows(4)]
x = tok(texts, return_tensors="pt", padding=True)
labels = x["input_ids"].masked_fill(x["attention_mask"] == 0, -100)
for _ in range(1 if cli.resume else 3):
    loss = model(**x, labels=labels).loss
    loss.backward()
    opt.step()
    opt.zero_grad()
    if rank == 0:
        print(f"loss {loss.item():.3f}", flush=True)

if not cli.resume:
    m, o = get_state_dict(model, opt)
    dcp.save({"model": m, "opt": o}, checkpoint_id=cli.ckpt)
mine = sum(p.to_local().numel() for p in model.parameters())
for turn in range(world):
    if turn == rank:
        print(f"worker {rank} holds {mine / 1e6:.1f}M of {whole / 1e6:.1f}M weights", flush=True)
    dist.barrier()
dist.destroy_process_group()
