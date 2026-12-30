# 08 Low-RAM tuning

A memory budget, proof that gradient accumulation is exact, what checkpointing saves, and one training run with all the tricks on. Notes: pages 57-62.

Run it: `./run_all.sh 08` from the main folder, or open the notebook in Jupyter.
It needs: nothing.

## Files

- `08_low_vram.ipynb`
- `08b_colab_unsloth.ipynb`: the same job on a 3B model for a free Colab T4. Not run here, it needs an NVIDIA GPU

## Result

Gradient accumulation gives the same gradients as a big batch (difference 0.000001). Checkpointing cuts the saved activations from 868 to 153 MB. A short run on 320 rows with all the tricks on gets 52% of the tickets right.
