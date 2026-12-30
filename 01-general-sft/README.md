# 01 General fine-tuning (SFT)

Trains SmolLM2-135M to write tickets, first with a hand-written loop, then with TRL's `SFTTrainer`. Then it reads the mistakes and checks what the model forgot. Notes: pages 13-19.

Run it: `./run_all.sh 01` from the main folder, or open the notebook in Jupyter.
It needs: nothing.

## Files

- `01_sft.ipynb`
- `exercises.ipynb`: a learning rate that is far too high, 100/300/600 rows, and 20 general questions
- `train.py`: the same training from the command line, also for several GPUs, with `--lora` and `--resume`
- `configs/`: the same job for Axolotl and LLaMA Factory (need an NVIDIA GPU)
- `runs/sft`: the trained model, used by 02, 03 and 12

## Result

| | valid JSON | product | issue | urgent | all right |
|---|---|---|---|---|---|
| before | | | | | 0% |
| after SFT | 100% | 100% | 60% | 100% | **60%** |

The notes report 90%. The messages here were written again from the notes, so the numbers differ. The weak spot is the issue field.

Exercises: a learning rate of 1e-2 breaks the model (0% valid). 100, 300 and 600 rows give 25%, 47% and 58%.
