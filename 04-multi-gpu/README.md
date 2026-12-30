# 04 Multi-GPU training

Shows that averaged gradients are exact, runs DDP with 1, 2 and 4 workers, and slices a model with FSDP. The workers are CPU processes, so no GPU is needed. Notes: pages 34-39.

Run it: `./run_all.sh 04` from the main folder, or open the notebook in Jupyter.
It needs: nothing.

## Files

- `04_multi_gpu.ipynb` (includes the exercises)
- `scripts/ddp.py`, `scripts/fsdp.py`: the training scripts
- `scripts/launch.sh`: `torchrun` pinned to this machine, because it hangs when the hostname does not resolve
- `configs/ds_zero2.json`: DeepSpeed ZeRO-2 (needs GPUs)

## Result

Averaged gradients from two workers equal those of one GPU. All DDP workers end with the same weights, and with FSDP each of 2 workers holds half of the model.

More workers were slower here (4.5 s, 9.4 s and 108 s for 1, 2 and 4), because they share one 8 GB laptop. The project shows that the method is correct, not that it is faster.
