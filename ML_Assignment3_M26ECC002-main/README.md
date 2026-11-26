# Machine Learning Assignment 3 — M26ECC003

Required parts included: Q1, Q2 and Q3. Q4 is the optional bonus and is intentionally not included.

## Source
- `code/common.py`: shared CIFAR-10 loading, stratified split, models, training and evaluation helpers.
- `code/q1.py`: MLP capacity and memorisation experiments.
- `code/q2.py`: CNN-vs-MLP, spatial permutation, grayscale and patch-shuffle experiments.
- `code/q3.py`: convolutional autoencoders, denoising and frozen-representation probes.

## Reproducibility changes in this package
- Full roll number is set to `M26ECC003`; the seed is derived from its digits (`26003`).
- Exact train/validation/test indices are saved to `splits/cifar10_split_indices.npz` each time data is loaded.
- Q1(b) includes 0%, 30% and 100% label-corruption conditions; 0% is the clean-label control.

## Run order
Run the scripts from the project root (the folder that contains `code/`, `data/`, `ckpt/`, etc.) in this exact order:

1. `python -u code/q1.py`
2. `python -u code/q2.py`
3. `python -u code/q3.py`

Q2 reuses the clean CNN and matched MLP checkpoints from Q1. Q3 reuses the clean CNN checkpoint. Keep the `ckpt` directory between runs.

## Generated output
- `data/`: CIFAR-10 download.
- `ckpt/`: trained model checkpoints.
- `results/q1/`, `results/q2/`, `results/q3/`: JSON metrics and PNG figures.
- `splits/`: exact split indices.
- `configs/`: saved per-question configuration JSON files.
- `logs/`: execution logs (created by the Colab commands in `RUN_GUIDE.md`).
- `report/`: final CVPR-format report and any supplementary files.

Do not write report conclusions or accuracy values until the full runs have completed. The final report must quote the metrics produced by your own run.
