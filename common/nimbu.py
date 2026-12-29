"""Nimbu Desk: the data, the score and small helpers shared by every project.

make_rows() and ticket() follow the listing in the notes (pages 6-7). The PDF prints only part
of the word lists, so the remaining phrasings are ours, built around every example it shows.
Training and test use different phrasings on purpose: index 0 is training, index 1 is test.
"""
import json
import os
import random
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

for name in ("HF_DATASETS_DISABLE_PROGRESS_BARS", "HF_HUB_DISABLE_PROGRESS_BARS"):
    os.environ.setdefault(name, "1")                      # keep the notebooks readable
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[1]
MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
CHAT = "Qwen/Qwen2.5-0.5B-Instruct"
EMBED = "sentence-transformers/all-MiniLM-L6-v2"
SYSTEM = "You are the Nimbu Appliances help desk. Read the message and answer with one JSON ticket."
FIELDS = ("product", "issue", "urgent")

PRODUCTS = {
    "fridge": ["fridge", "refrigerator"],
    "fan": ["fan", "ceiling fan"],
    "geyser": ["geyser", "water heater"],
    "purifier": ["purifier", "water purifier"],
    "mixer": ["mixer", "mixer grinder"],
    "washing_machine": ["washing machine", "washer", "front load machine"],
}

ISSUES = {  # issue: (training phrasings, test phrasings)
    "not_working": (["my {p} does not start.", "the {p} stopped working today.",
                     "my {p} will not turn on.", "the {p} is not working at all.",
                     "the {p} went off and will not come back.", "there is no power in my {p}.",
                     "I press the button but the {p} stays off.", "our {p} broke down this morning."],
                    ["my {p} has died on me.", "nothing happens when I switch on the {p}.",
                     "the {p} is completely dead."]),
    "noise": (["I hear a grinding sound when the {p} runs.", "the {p} is very noisy.",
               "my {p} makes a loud noise.", "there is a strange rattling noise from the {p}.",
               "the {p} hums and shakes all day.", "what is that banging from my {p}?",
               "our {p} has become so loud.", "the {p} squeaks every time we use it."],
              ["a knocking sound comes from the {p}.", "the {p} buzzes so loudly we cannot sleep.",
               "our {p} sounds like a tractor."]),
    "leak": (["my {p} drips all night.", "water is leaking from the {p}.",
              "the {p} leaks on the floor.", "there is a leak under my {p}.",
              "the floor is wet around our {p}.", "my {p} is losing water.",
              "drops keep falling from the {p}.", "I found water under the {p} this morning."],
             ["I have to mop around the {p}.", "water is dripping from our {p}.",
              "there is a puddle below the {p}."]),
    "refund": (["I want a refund for my {p}.", "cancel the {p} and refund me.",
                "I returned the {p}, when will I get my refund?", "please return my money for the {p}.",
                "you took the {p} back but have not paid me.", "when will the money for the {p} reach my bank?",
                "I gave the {p} back and want the amount returned.", "I do not want the {p}, pay me back."],
               ["I sent the {p} back, where is my money?", "give me my cash back for the {p}.",
                "I returned the {p} but the money has not come."]),
    "late_delivery": (["my {p} has not arrived yet.", "where is my {p}? The delivery is late.",
                       "the {p} was to be delivered last week.", "my order for a {p} is delayed.",
                       "I ordered a {p} and it never came.", "when will you deliver my {p}?",
                       "I paid for a {p} but nobody has delivered it.", "how much longer must I wait for my new {p}?"],
                      ["no one has brought the {p} I paid for.", "I am still waiting for the {p} I ordered.",
                       "the {p} should have reached me on Monday."]),
    "warranty": (["is my {p} under warranty?", "how long is the warranty on the {p}?",
                  "tell me the warranty period for this {p}.", "does the {p} come with a warranty?",
                  "if my {p} breaks, is the repair free under warranty?", "when does the warranty of my {p} end?",
                  "does the warranty cover parts of the {p}?", "I bought the {p} last year, is it still in warranty?"],
                 ["is the {p} guarantee still valid?", "how many years is the {p} covered for?",
                  "will you repair the {p} free if it breaks next year?"]),
}
DANGER = (["There are sparks.", "I can smell burning.", "It gave me an electric shock.",
           "Smoke is coming out."],
          ["I saw a small flame.", "It smells burnt.", "I got a shock when I touched it."])
CALM = (["", "", "Thank you.", "This is my second message.", "Please help."],
        ["", "", "Thanks in advance.", "Please reply soon."])
ACTIONS = {
    "not_working": "An engineer will visit within 24 hours.",
    "leak": "An engineer will visit within 24 hours.",
    "noise": "An engineer will visit within 48 hours.",
    "refund": "Refunds reach your bank in 7 days.",
    "late_delivery": "We will send you a new delivery date today.",
    "warranty": "Every Nimbu product has a 2 year warranty.",
}
URGENT = "Switch it off at the plug now. An engineer will come today."


# ---------------------------------------------------------------- data
def ticket(product, issue, urgent):
    """The answer we want the model to write."""
    return json.dumps({"product": product, "issue": issue, "urgent": urgent,
                       "reply": URGENT if urgent else ACTIONS[issue]})


def make_rows(n, split="train", seed=0):
    """n messages with their tickets. Test rows use phrasings that training never shows."""
    k = 0 if split == "train" else 1
    rng, rows = random.Random(seed + k * 1000), []
    for _ in range(n):
        product, issue = rng.choice(list(PRODUCTS)), rng.choice(list(ISSUES))
        urgent = issue in ("not_working", "noise", "leak") and rng.random() < 0.4
        text = rng.choice(ISSUES[issue][k]).format(p=rng.choice(PRODUCTS[product]))
        text = (text[0].upper() + text[1:] + " " + rng.choice((DANGER if urgent else CALM)[k])).strip()
        rows.append({"message": text, "product": product, "issue": issue, "urgent": urgent,
                     "ticket": ticket(product, issue, urgent)})
    return rows


def to_prompt(message):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": message}]


def to_chat(row):
    """Prompt + completion format: TRL grades only the completion."""
    return {"prompt": to_prompt(row["message"]),
            "completion": [{"role": "assistant", "content": row["ticket"]}]}


# ---------------------------------------------------------------- score
def read_ticket(text):
    """The ticket as a dict, or None when it is not a usable JSON ticket."""
    try:
        t = json.loads(text)
    except (ValueError, TypeError):
        return None
    return t if isinstance(t, dict) and all(f in t for f in FIELDS) else None


def score(rows, answers):
    """Percent right: valid JSON, each field, and all three fields together."""
    if len(rows) != len(answers) or not rows:
        raise ValueError(f"{len(rows)} rows but {len(answers)} answers")
    hits = dict.fromkeys(("valid", *FIELDS, "all_right"), 0)
    for r, a in zip(rows, answers):
        t = read_ticket(a)
        if t is None:
            continue
        right = [t[f] == r[f] for f in FIELDS]
        hits["valid"] += 1
        for f, ok in zip(FIELDS, right):
            hits[f] += ok
        hits["all_right"] += all(right)
    return {k: round(100 * v / len(rows)) for k, v in hits.items()}


# ---------------------------------------------------------------- model
def device():
    """NIMBU_DEVICE wins, then CUDA, then CPU.

    Set NIMBU_DEVICE=mps to try an Apple GPU. It is not the default: on an 8 GB M1 it was hardly faster than
    the CPU for this tiny model, and it hung once in the middle of a run.
    """
    import torch
    if os.environ.get("NIMBU_DEVICE"):
        return os.environ["NIMBU_DEVICE"]
    return "cuda" if torch.cuda.is_available() else "cpu"


def free():
    """Give memory back between models. Delete your own references first."""
    import gc
    import torch
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load(path=MODEL, on=None):
    """(model, tokenizer) in float32, seeded so runs repeat."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    free()
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(path)
    from transformers.utils import logging
    logging.disable_progress_bar()
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
    return model.to(on or device()), tok


def ask(model, tok, messages, batch=20, max_new_tokens=70):
    """Greedy answers to a list of messages."""
    import torch
    was_training, side = model.training, tok.padding_side
    model.eval()
    tok.padding_side = "left"           # new tokens must follow the prompt directly
    out = []
    try:
        for i in range(0, len(messages), batch):
            texts = [tok.apply_chat_template(to_prompt(m), tokenize=False, add_generation_prompt=True)
                     for m in messages[i:i + batch]]
            x = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            with torch.no_grad():
                y = model.generate(**x, max_new_tokens=max_new_tokens, do_sample=False,
                                   use_cache=True, pad_token_id=tok.pad_token_id)
            out += tok.batch_decode(y[:, x["input_ids"].shape[1]:], skip_special_tokens=True)
    finally:
        tok.padding_side = side
        model.train(was_training)
    return [a.strip() for a in out]


def common(out):
    """Settings every trainer in the notes shares."""
    from transformers.trainer_callback import PrinterCallback
    PrinterCallback.on_log = lambda *args, **kwargs: None   # show_log() prints the lines we want
    return dict(output_dir=str(out), logging_steps=10, save_strategy="no", report_to="none",
                disable_tqdm=True, seed=0, use_cpu=device() == "cpu", bf16=False, fp16=False,
                dataloader_pin_memory=False,
                torch_empty_cache_steps=5 if device() == "mps" else None)   # small Macs run out of memory


def show_log(trainer, keys=("loss",)):
    for h in trainer.state.log_history:
        if all(k in h for k in keys):
            print(f"step {h['step']:>3} " + "  ".join(f"{k} {float(h[k]):.4f}" for k in keys))


# ---------------------------------------------------------------- server
class Server:
    """Run 05-openai-serving/serve/app.py in the background: with Server(model=..., port=...) as url."""

    def __init__(self, model, port=8010, api_key="dev-key"):
        self.model, self.port, self.key, self.proc = Path(model).resolve(), port, api_key, None

    def __enter__(self):
        env = os.environ | {"MODEL_PATH": str(self.model), "API_KEY": self.key}
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "serve.app:app", "--port", str(self.port),
             "--log-level", "warning"], cwd=ROOT / "05-openai-serving", env=env)
        for _ in range(240):
            if self.proc.poll() is not None:
                raise RuntimeError(f"server stopped with code {self.proc.returncode} "
                                   f"(is port {self.port} in use?)")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=1)
                return f"http://127.0.0.1:{self.port}/v1"
            except OSError:
                time.sleep(0.5)
        self.__exit__()
        raise TimeoutError("server did not become healthy")

    def __exit__(self, *_):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
