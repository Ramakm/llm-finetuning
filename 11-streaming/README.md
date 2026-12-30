# 11 Token streaming

Times the KV cache, streams from the model and through the API, and compares fixed with continuous batching. Notes: pages 75-81.

Run it: `./run_all.sh 11` from the main folder, or open the notebook in Jupyter.
It needs: 02.

## Files

- `11_streaming.ipynb` (includes the exercises)
- it uses the server of project 05

## Result

| | result |
|---|---|
| 200 tokens, KV cache off | 18.99 s |
| 200 tokens, KV cache on | 6.69 s |
| first piece | about 0.1 to 0.2 s |
| batch of 1, 4, 16 | 1.0, 1.6, 5.9 answers per second |
| fixed / continuous batching (simulation) | 150 / 88 steps |

Times come from an M1 laptop CPU and change a little on every run.
