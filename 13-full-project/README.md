# 13 The full project

All the steps in one notebook: data, train, score, gate, export, serve, read the mistakes, repair the data, train again, and a final exam on a test set that stayed shut. Notes: pages 95-100.

Run it: `./run_all.sh 13` from the main folder, or open the notebook in Jupyter.
It needs: nothing.

## Files

- `13_full_project.ipynb`
- `runs/`: the models and GGUF files it exports

## Result

| | first model | after the data repair |
|---|---|---|
| check set | 77% | 96% |
| closed test set | 75% | **92%** |

The first model fails the gate of 80%. The repaired model passes, is exported as a 145 MB GGUF file and served. On 10 messages typed by hand it gets 80%.

Known limits:
- "The geyser smells burnt" is still marked as not urgent. A small rule in the notebook catches it, but the server does not use that rule.
- 8 test messages are also in the check set.
