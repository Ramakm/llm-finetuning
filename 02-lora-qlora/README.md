# 02 LoRA, QLoRA and 4-bit

Writes a LoRA layer by hand, trains an adapter with PEFT, merges it, measures rounding at 8/4/2 bits, then trains on a real 4-bit base. Notes: pages 20-26.

Run it: `./run_all.sh 02` from the main folder, or open the notebook in Jupyter.
It needs: 01 (only to compare file sizes).

## Files

- `02_lora_qlora.ipynb`
- `exercises.ipynb`: rank 2/8/64, fewer target layers, alpha 1, and two adapters swapped on one base
- `runs/lora`: the adapter
- `runs/merged`: the merged model, used by 05, 07, 11 and 12

## Result

The adapter trains 3.5% of the weights, takes 19.6 MB instead of 538 MB, and gets **68%** of the tickets fully right. The base takes 166 MB in 4-bit. The QLoRA run is only a 30-step demo (40% on 30 messages).

Exercises: rank 2, 8 and 64 score 45%, 62% and 58%. Only two target layers: 43%. Alpha 1: 25%.
