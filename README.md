# llm-finetuning
complete llm fine-tuning notebooks and python files. Best place to learn fine-tuning.

Fourteen projects, one folder each. They follow the notes in `Fine-Tuning-LLMs-Notes-Ramakrushna-Mohapatra.pdf` and share one job: a small model (SmolLM2-135M) reads a customer message for a made-up shop, Nimbu Appliances, and writes a JSON ticket.

```
"My fridge is leaking"
{"product": "fridge", "issue": "leak", "urgent": false, "reply": "An engineer will visit within 24 hours."}
```

Everything runs on a laptop CPU unless the table says otherwise. The saved notebooks were run on an M1 Mac with 8 GB of memory.

## Start

You need [uv](https://docs.astral.sh/uv/) and, on a Mac, the Xcode command line tools.

```sh
./setup.sh           # one environment for all projects
./run_all.sh         # everything, in order (a few hours on a small laptop)
./run_all.sh 01 02   # only these projects
```

Or open one notebook: `.venv/bin/jupyter lab`. Set `NIMBU_DEVICE=mps` to try the Mac GPU. The default is the CPU, because long runs made our Mac GPU hang.

Trained models are not in the repo. Run 01 and 02 first: 03, 05, 07, 11 and 12 use their models.

## The projects

| | Project | What we got |
|---|---|---|
| 00 | [Setup and data](00-setup-and-data/) | 640 training and 60 test messages; 0% right before training |
| 01 | [General fine-tuning](01-general-sft/) | 60% of tickets fully right |
| 02 | [LoRA and QLoRA](02-lora-qlora/) | 68% with a 19.6 MB adapter |
| 03 | [DPO, GRPO and PPO](03-dpo-grpo-ppo/) | DPO: kind replies from 0 to 40 of 40. GRPO made the model worse |
| 04 | [Multi-GPU training](04-multi-gpu/) | DDP and FSDP proven correct on CPU processes |
| 05 | [OpenAI-style serving](05-openai-serving/) | same answers through HTTP as in-process |
| 06 | [RAG](06-rag/) | right page in the top 3 for 12 of 12 questions |
| 07 | [Quantization and GGUF](07-quantize-gguf/) | 271 MB to 145 MB with the same score |
| 08 | [Low-RAM tuning](08-low-vram/) | activations from 868 to 153 MB |
| 09 | [Large models](09-large-models/) | a checkpoint resumes on a different number of workers |
| 10 | [Auto parallelism](10-auto-parallel/) | a model cut in two picks the same next word |
| 11 | [Token streaming](11-streaming/) | first piece in 0.1 to 0.2 s |
| 12 | [Kubernetes and cloud](12-deploy/) | files checked, load test and release gate |
| 13 | [The full project](13-full-project/) | 75% to 92% on the closed test after repairing the data |

"Right" means that product, issue and urgency are all correct. `common/nimbu.py` holds the data, the score and the helpers that all projects use.

## How far to trust the numbers

- **They differ from the notes.** The notes show only part of the data, so the messages were written again. Project 01 gets 60% where the notes get 90%.
- **The scores are a little optimistic.** More training phrasings were added after seeing which test messages failed. No test message was copied.
- **The test sets are small** (20 to 60 messages in most projects). A gap of a few points can be luck.

## Not run

These parts need hardware or accounts we did not have. Treat them as starting points:

- on NVIDIA GPUs: `08b_colab_unsloth.ipynb`, the Axolotl, LLaMA Factory, DeepSpeed and 8-GPU FSDP configs, `gptq_example.py` and `colossal_example.py`
- the Dockerfile, the Kubernetes and SkyPilot files in `12-deploy/deploy/`, and the Ollama `Modelfile`

## Licence

See [LICENSE](LICENSE).
