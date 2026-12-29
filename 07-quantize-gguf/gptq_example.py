"""4-bit GPTQ with a library. NOT RUN HERE: it needs an NVIDIA GPU and `pip install gptqmodel`."""
import sys
from pathlib import Path

from gptqmodel import Quantize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
from nimbu import make_rows  # noqa: E402

texts = [r["message"] + " " + r["ticket"] for r in make_rows(256)]
Quantize("gptq:int4", model=str(ROOT / "02-lora-qlora/runs/merged"), data=texts).Run().save("runs/nimbu-gptq")
