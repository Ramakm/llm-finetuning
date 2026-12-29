"""The training of notebook 01 (or 02 with --lora) from the command line.

    python train.py --output runs/cli                       # laptop: full tuning of the tiny model
    python train.py --lora --lr 1e-3 --output runs/cli-lora
    torchrun --nproc-per-node 8 train.py --bf16             # 8 GPUs, plain DDP
    accelerate launch --config_file ../09-large-models/configs/fsdp.yaml train.py --bf16
    deepspeed --num_gpus 8 train.py --bf16 --deepspeed ../04-multi-gpu/configs/ds_zero2.json
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from nimbu import MODEL, ask, common, make_rows, score, show_log, to_chat  # noqa: E402

cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
cli.add_argument("--model", default=MODEL)
cli.add_argument("--output", default="runs/cli")
cli.add_argument("--rows", type=int, default=640)
cli.add_argument("--epochs", type=float, default=1)
cli.add_argument("--max-steps", type=int, default=-1)
cli.add_argument("--batch", type=int, default=8, help="rows per GPU")
cli.add_argument("--accumulate", type=int, default=1)
cli.add_argument("--lr", type=float, default=1e-4)
cli.add_argument("--lora", action="store_true")
cli.add_argument("--bf16", action="store_true", help="for GPUs that support it, not for a T4")
cli.add_argument("--deepspeed", help="path to a DeepSpeed JSON file")
cli.add_argument("--save-steps", type=int, default=100)
cli.add_argument("--resume", action="store_true", help="continue from the last checkpoint, if there is one")
cli.add_argument("--local_rank", type=int, default=-1, help=argparse.SUPPRESS)   # added by the deepspeed launcher
cli = cli.parse_args()

import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from peft import LoraConfig  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from transformers.trainer_utils import get_last_checkpoint  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402

settings = common(cli.output) | dict(
    bf16=cli.bf16, deepspeed=cli.deepspeed, num_train_epochs=cli.epochs, max_steps=cli.max_steps,
    per_device_train_batch_size=cli.batch, gradient_accumulation_steps=cli.accumulate, learning_rate=cli.lr,
    save_strategy="steps", save_steps=cli.save_steps, save_total_limit=2)
args = SFTConfig(**settings)                     # first, so that DeepSpeed can hook into model loading

torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(cli.model)
model = AutoModelForCausalLM.from_pretrained(cli.model, dtype=torch.bfloat16 if cli.bf16 else torch.float32)
trainer = SFTTrainer(
    model=model, args=args, processing_class=tok,
    train_dataset=Dataset.from_list([to_chat(r) for r in make_rows(cli.rows)]),
    peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear") if cli.lora else None)

last = get_last_checkpoint(cli.output) if cli.resume and os.path.isdir(cli.output) else None
if trainer.is_world_process_zero():
    print("resuming from", last) if last else print("starting fresh")
trainer.train(resume_from_checkpoint=last)
trainer.save_model(cli.output)
if trainer.is_world_process_zero():              # only rank 0 prints and saves
    tok.save_pretrained(cli.output)
    show_log(trainer)
    if trainer.accelerator.num_processes == 1:
        test = make_rows(60, split="test")
        print(score(test, ask(trainer.model, tok, [r["message"] for r in test])))
