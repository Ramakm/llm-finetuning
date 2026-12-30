# 03 DPO, GRPO and PPO

The PPO clip on a toy policy, DPO for a kinder tone, and GRPO with a reward written in Python. Notes: pages 27-33.

Run it: `./run_all.sh 03` from the main folder, or open the notebook in Jupyter.
It needs: 01.

## Files

- `03_dpo_grpo_ppo.ipynb`
- `exercises.ipynb`: beta 0.01 and 1.0, swapped pairs, and a reward that can be hacked

## Result

| | before | after |
|---|---|---|
| DPO, kind replies | 0 of 40 | **40 of 40** |
| DPO, tickets all right | 52% | 58% |
| GRPO, tickets all right | 20% | **12%** |

DPO worked, with 100 steps instead of the 50 in the notes. **GRPO did not improve the model.** The notebook keeps that result as it is.

Exercise 3 shows reward hacking: paid only for valid JSON, the reward rises to 0.975 while correct tickets fall from 20% to 8%.
