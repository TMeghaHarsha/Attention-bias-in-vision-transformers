# Windows setup and run guide

Run all commands from the extracted project root in PowerShell. The handoff
bundle contains the Oxford-IIIT Pet JPG images and PNG trimaps under
`data/raw/images/` and `data/annotations/trimaps/`.

## Create an isolated Python environment

Python 3.11 is the supported setup target for this handoff. The commands below
use CPU-only PyTorch so they do not depend on a particular NVIDIA driver or
CUDA installation. A CUDA-enabled PyTorch build can be installed instead by
following the selector at <https://pytorch.org/get-started/locally/>.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` contains the non-PyTorch packages. Install `torch` and
`torchvision` separately because their wheel index depends on whether the
machine uses CPU or CUDA.

## Validate the installation

```powershell
.\.venv\Scripts\python.exe -m phase1.masking.cli smoke-test --config experiments/configs/phase1_masking.yaml
```

The successful check should report 7,390 paired images, no missing trimaps,
and successful forward passes for both models. It does not train the models.

## Train and analyze

```powershell
.\.venv\Scripts\python.exe -m phase1.masking.cli train --config experiments/configs/phase1_masking.yaml
```

Training prints the new run directory. Use that exact path for the next steps:

```powershell
.\.venv\Scripts\python.exe -m phase1.masking.cli evaluate --config experiments/configs/phase1_masking.yaml --run_dir results/masking/runs/<run_id>
.\.venv\Scripts\python.exe -m phase1.masking.cli visualize --config experiments/configs/phase1_masking.yaml --run_dir results/masking/runs/<run_id>
```

Training uses the 20-epoch configuration in
`experiments/configs/phase1_masking.yaml` and may take a while on CPU. Results
and checkpoints are generated locally and are intentionally not included in
the handoff archive.
