# CL_Optimization_GPM

**PAI-SG Phase 11 `GPM` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| GPM | no function code (learning algorithm); trained model: `perception.observed_attribute` | supervised (continual) | from_scratch, S budget | pass | 0.974 | 5 / 5 |

## Method

Updates are orthogonal to the layer-input subspaces of past tasks (SVD). Reference with the same seed, network and epochs: plain sequential fine-tuning; minimum = reference + 0.01.

This is a **light re-implementation of the core idea** written for this check (small network, short schedule), not the authors' code and not a reproduction of the paper's numbers.

Paper: Saha, Garg & Roy, Gradient projection memory for continual learning, ICLR 2021

## Results

Data: FashionLetters36 object crops (36 classes, 14,400 train / 3,600 test), 6 tasks of 6 classes, class order = seed permutation.

Value: final average accuracy over the 6 tasks, task identity known (task-incremental).

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `cl_gpm` | 0.974 | 0.899 | 0.909 | 0.511 -> 0.002 | pass |
| 778 | `cl_gpm_s778` | 0.969 | 0.901 | 0.911 | 0.540 -> 0.002 | pass |
| 779 | `cl_gpm_s779` | 0.978 | 0.886 | 0.896 | 0.563 -> 0.002 | pass |
| 780 | `cl_gpm_s780` | 0.976 | 0.863 | 0.873 | 0.554 -> 0.002 | pass |
| 781 | `cl_gpm_s781` | 0.971 | 0.819 | 0.829 | 0.579 -> 0.002 | pass |

All 5 finished seeds: mean 0.974, range 0.969 - 0.978 (failed runs included).

![training loss](curve.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| gpm_rank | [7, 26, 183, 640, 115] |
| til | [0.99, 0.9581, 0.9583, 0.9838, 0.9716, 0.9821] |
| cil | [0.6639, 0.7186, 0.8038, 0.7208, 0.689, 0.5805] |
| forgetting | 0.0023 |
| ref_forgetting | 0.0936 |
| scenario | TIL |
| ref_sequential | 0.899 |
| epochs | 15 |
| train_min | 0.6 |
| peak_vram_gb | 0.72 |

</details>

S rule: completed; mean training loss of the last 10 % of the steps <= 0.8 x the first 10 %; value >= minimum. All limits were fixed before the runs. For the task sequence the loss curve is averaged over the 6 tasks position by position, because every new task starts with a high loss.

## Weights

No weights are released: the run did not store a checkpoint.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python p11_cl.py --model gpm --name cl_gpm
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
