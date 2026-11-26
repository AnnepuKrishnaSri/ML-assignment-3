# Google Colab run guide

## 1. Put this folder in Google Drive
Upload `a3_colab_submission_M26ECC003.zip` to your Google Drive and extract it there. You should have:

`MyDrive/ML_Assignment3_M26ECC003/code/common.py`

and the sibling folders `data`, `ckpt`, `results`, `logs`, `splits`, `report`.

## 2. Mount Drive and set the working directory
Run this in a Colab cell (adjust `PROJECT` only if you chose a different folder name):

```python
from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
import os

PROJECT = Path('/content/drive/MyDrive/ML_Assignment3_M26ECC003')
for folder in ['data', 'ckpt', 'results', 'logs', 'splits', 'configs', 'report']:
    (PROJECT / folder).mkdir(parents=True, exist_ok=True)
(PROJECT / 'code').mkdir(parents=True, exist_ok=True)
os.chdir(PROJECT)
print('Working directory:', Path.cwd())
```

## 3. Choose a GPU
Colab: Runtime -> Change runtime type -> Hardware accelerator -> T4 GPU (or another available GPU). Connect, then run:

```python
import torch
print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
```

Do not reinstall `torch` or `torchvision` unless the imports actually fail; Colab normally supplies a compatible pair. If needed, install only missing packages:

```python
%pip install -q numpy scikit-learn scipy matplotlib
```

## 4. Check source files and syntax
```python
!ls -l code
!python -m py_compile code/common.py code/q1.py code/q2.py code/q3.py
```

## 5. Run Q1, Q2 and Q3 sequentially
Run each in a separate cell, and let each finish before starting the next:

```python
!bash -o pipefail -c 'python -u code/q1.py 2>&1 | tee logs/q1.log'
```

```python
!bash -o pipefail -c 'python -u code/q2.py 2>&1 | tee logs/q2.log'
```

```python
!bash -o pipefail -c 'python -u code/q3.py 2>&1 | tee logs/q3.log'
```

The scripts use relative paths, so keep the working directory set to the project root `.../ML_Assignment3_M26ECC003` (not the `code/` subfolder). The Python files are called as `code/q1.py`, etc. CIFAR-10 downloads to the root `data/`, checkpoints go to root `ckpt/`, and results go to root `results/`.

**Important:** Keep `ckpt/` between Q1, Q2 and Q3. Q2 and Q3 reuse models trained by earlier questions. If you change model architecture or training settings and want a clean final run, delete the old checkpoint files once before beginning Q1, then rerun all three scripts in order.

## 6. Verify the generated deliverables
```python
from pathlib import Path
for p in sorted((PROJECT / 'results').rglob('*')):
    if p.is_file(): print(p.relative_to(PROJECT), p.stat().st_size, 'bytes')
print('Split file exists:', (PROJECT / 'splits/cifar10_split_indices.npz').exists())
print('Config files:', [p.name for p in (PROJECT / 'configs').glob('*.json')])
print('Checkpoint count:', len(list((PROJECT / 'ckpt').glob('*.pt'))))
```

Expected result files:

- `results/q1/q1a.json`, `q1a_curves.png`, `q1b.json`, `q1b_memorisation.png`
- `results/q2/q2.json`, `q2b_curves.png`, `q2b_example.png`, `q2c_confidence.png`
- `results/q3/q3a.json`, `q3a_recons.png`, `q3b.json`, `q3b_denoising.png`, `q3c.json`, `q3c_mse_vs_probe.png`
- `configs/q1_config.json`, `q2_config.json`, `q3_config.json`

## 7. Save environment and runtime details
```python
import json, platform, torch, torchvision
info = {
    'python': platform.python_version(),
    'pytorch': torch.__version__,
    'torchvision': torchvision.__version__,
    'cuda_available': torch.cuda.is_available(),
    'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
}
(PROJECT / 'environment.json').write_text(json.dumps(info, indent=2))
```

You can also save a package list (may include Colab preinstalled packages):

```python
!pip freeze > environment.txt
```

## 8. Prepare report and final repository
Use the JSON files and PNG figures from `results/q1`, `results/q2`, and `results/q3` as the evidence for the CVPR-format report. Insert only numbers from the completed run. Keep the report within 10 pages, excluding references, as stated in the assignment. Include the exact run commands, seed, split file, model parameter counts, validation selection logic and test results.

Do not submit `__pycache__`, and do not treat quick/debug runs as final results. Keep `ckpt/`, `splits/`, `results/`, logs, source files and environment information together for reproducibility.
