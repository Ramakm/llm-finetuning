"""Colossal-AI Booster around a plain PyTorch loop. NOT RUN HERE: it needs NVIDIA GPUs and `pip install colossalai`.

    colossalai run --nproc_per_node 4 colossal_example.py
"""
import sys
from pathlib import Path

import colossalai
import torch
from colossalai.booster import Booster
from colossalai.booster.plugin import GeminiPlugin
from colossalai.nn.optimizer import HybridAdam
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from nimbu import MODEL, make_rows, to_prompt  # noqa: E402

colossalai.launch_from_torch()
plugin = GeminiPlugin(precision="bf16")           # moves chunks between GPU and CPU by itself
# from colossalai.booster.plugin import HybridParallelPlugin
# plugin = HybridParallelPlugin(tp_size=2, pp_size=2, precision="bf16", microbatch_size=1)
booster = Booster(plugin=plugin)

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
optimizer = HybridAdam(model.parameters(), lr=1e-4)


def collate(rows):
    """Prompt and answer as one padded batch. Prompt and padding get the label -100."""
    ids, labels = [], []
    for r in rows:
        p = tok(tok.apply_chat_template(to_prompt(r["message"]), tokenize=False, add_generation_prompt=True),
                add_special_tokens=False)["input_ids"]
        a = tok(r["ticket"] + tok.eos_token, add_special_tokens=False)["input_ids"]
        ids.append(torch.tensor(p + a))
        labels.append(torch.tensor([-100] * len(p) + a))
    pad = torch.nn.utils.rnn.pad_sequence
    ids_ = pad(ids, batch_first=True, padding_value=tok.pad_token_id)
    mask = pad([torch.ones_like(i) for i in ids], batch_first=True)
    return {"input_ids": ids_, "attention_mask": mask, "labels": pad(labels, batch_first=True, padding_value=-100)}


dataloader = plugin.prepare_dataloader(make_rows(640), batch_size=8, shuffle=True, collate_fn=collate)
model, optimizer, _, dataloader, _ = booster.boost(model, optimizer, dataloader=dataloader)
for step, batch in enumerate(dataloader, 1):
    loss = model(**{k: v.cuda() for k, v in batch.items()}).loss
    booster.backward(loss, optimizer)             # instead of loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    if step % 10 == 0 and torch.distributed.get_rank() == 0:
        print(f"step {step} loss {loss.item():.4f}")
booster.save_model(model, "runs/colossal", shard=True)
