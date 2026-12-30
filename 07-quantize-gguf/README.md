# 07 Quantization and export

Rounds weights by hand, writes GPTQ, exports the merged model to GGUF in four sizes and scores each one. Notes: pages 51-56.

Run it: `./run_all.sh 07` from the main folder, or open the notebook in Jupyter.
It needs: 02.

## Files

- `07_quantize_gguf.ipynb`
- `Modelfile`: the recipe for Ollama, written by the notebook
- `gptq_example.py`: GPTQ with a library (needs an NVIDIA GPU)
- `runs/*.gguf`: the exported models

## Result

| file | size | all fields right |
|---|---|---|
| f16 | 271 MB | 68% |
| **q8_0** (shipped) | 145 MB | 68% |
| q4_k_m | 105 MB | 62% |
| q2_k | 88 MB | 28% |

GPTQ written by hand cuts the output error from 15.0% to 5.5% (7.0% on inputs it did not see).
