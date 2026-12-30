# 10 Auto parallelism

Cuts a layer and a model in two by hand, lets Accelerate place a 13B model, finds a batch size and writes a small planner. Notes: pages 69-74.

Run it: `./run_all.sh 10` from the main folder, or open the notebook in Jupyter.
It needs: nothing.

## Files

- `10_auto_parallel.ipynb`
- `colossal_example.py`: Colossal-AI's Booster (needs NVIDIA GPUs, not run here)

## Result

The cut layer gives exactly the same output as the whole one, and the cut model picks the same next word. The planner finds that full training of a 65B model does not fit on 8 GPUs.
