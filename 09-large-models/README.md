# 09 Training large models

Counts the memory of 7B to 65B models without loading them, shards a model over 4 workers, then resumes the checkpoint on 2 workers and the other way round. Notes: pages 63-68.

Run it: `./run_all.sh 09` from the main folder, or open the notebook in Jupyter.
It needs: nothing.

## Files

- `09_large_models.ipynb`
- `configs/fsdp.yaml`, `configs/ds_zero3.json`: settings for 8 GPUs (not run here)
- it uses the scripts of project 04

## Result

The 7B, 13B, 34B and 65B shapes have 6.7, 13.0, 33.7 and 65.3 billion weights. With 4 workers each holds a quarter of the test model. The first loss after a resume is 13.905 for both 4 to 2 workers and 2 to 4.

The sharding runs on a small model over CPU processes. No 7B model was trained.
