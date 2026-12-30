# 00 Setup and data

Makes the Nimbu Desk tickets, shows the chat template and the `-100` labels, checks for leaks and takes the score before training. Notes: pages 9-12.

Run it: `./run_all.sh 00` from the main folder, or open the notebook in Jupyter.
It needs: nothing.

## Files

- `00_setup_and_data.ipynb`
- `data/`: the tickets as JSONL, for Axolotl and LLaMA Factory (project 01)

## Result

640 training and 60 test messages, with no message in both. Before training, SmolLM2-135M gets 0% of the tickets right. With examples in the prompt it writes valid JSON 97% of the time, but only 3% are fully right.
