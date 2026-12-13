# Spik_CS338

This repository contains the implementation and experimental code used for the CS338 project. The codebase is based on the original Spikformer repository:

https://github.com/ZK-Zhou/spikformer

We adapted and reorganised the original implementation for our detection experiments, including several model variants and corresponding configuration files.

## Repository Structure

```text
Spik_CS338/
├── configs/              # Configuration files used for experiments
├── spikformer/           # Spikformer-based implementation
├── spikformer_plif/      # Spikformer variant with PLIF-related components
├── vit/                  # Vision Transformer baseline/variant
├── yolox/                # YOLOX-related detection modules
├── figs/                 # Figures generated from the current experimental results
├── requirements.txt      # Python dependencies used in this repository
└── README.md
```

## Installation

This repository provides a `requirements.txt` file that collects the dependencies used by the implemented variants. However, since this project is based on the original Spikformer codebase, we recommend first following the installation instructions from the original repository:

https://github.com/ZK-Zhou/spikformer

After setting up the main environment, install the additional dependencies in this repository:

```bash
pip install -r requirements.txt
```

If model checkpoints are tracked with Git LFS, install and pull Git LFS files after cloning:

```bash
git lfs install
git lfs pull
```

Please ensure that the installed PyTorch version is compatible with your CUDA version and GPU environment.

## Configuration

Before running experiments, update the corresponding files in the `configs/` directory. These configuration files define the experimental settings, including dataset paths, model settings, training parameters, and output/checkpoint locations.

The configuration files currently included in this repository correspond to the settings used to generate the figures reported in the `figs/` directory.

Typical items to check before running include:

* dataset root directory;
* train/validation split paths;
* checkpoint directory;
* batch size;
* number of epochs;
* learning rate;
* model-specific settings.

## Running Experiments

Each model variant has its own training and evaluation scripts. Please refer to the relevant folder and script for the variant you want to run:

```text
spikformer/
spikformer_plif/
vit/
```

Before running, make sure that:

1. the required dataset is available;
2. the paths in the corresponding config file are correct;
3. the Python environment has been properly installed;
4. any required checkpoints have been downloaded or pulled through Git LFS.

## Results

### Local LIF2 loss comparison

This pilot uses the [LIF2 notebook configuration](configs/spikformer_kaggle_lifv2.py)
with a trainable leaky encoder, 16 bins, 256 × 256 input, Spikformer width 256,
16 heads, depth 2 and the YOLOX head. The notebook window settings are 78, 85
and 120 ms. The ROCm notebook named `w78` sets `window_ms=85` in its source.

Use a CUDA environment with PyTorch, torchvision, CuPy, SpikingJelly 0.0.0.0.12,
pycocotools, NumPy, h5py and filelock. Place `Field_dataset` and
`Laboratory_dataset` under `data`. Run from the repository root in PowerShell.

```powershell
.\.venv-pilot\Scripts\python.exe -B experiments/verify_lif2_losses.py
.\.venv-pilot\Scripts\python.exe -B -u experiments/evcivil_lif2_losses.py
.\.venv-pilot\Scripts\python.exe -B experiments/verify_lif2_losses.py --output pilot_runs/lif2-loss-pilot
```

The default run uses seed 11027, FP32, batch 4 and AdamW at 0.0001. It selects
128 training and 48 validation centers from the [audited manifest](experiments/evcivil_w60_manifest.json)
and checks the recording hashes. Only the centers and split membership carry
over from W60. Each window rebuilds counts and in-window annotations with the
original centered LIF2 convention. The label set can change with window size.
Compare each arm to BCE within its own window.

For each seed and window, two shared BCE epochs establish the model, optimizer,
random state and train firing reference. All arms start epoch 3 from that
checkpoint with identical batch orders. The encoder remains trainable throughout.

| Arm | Intervention after warm-up |
|---|---|
| `bce` | Keep the original YOLOX detection objective |
| `spike` | Add `100 * relu(backbone_rate - 0.8 * warmup_rate)` across all backbone LIF outputs |
| `retention` | Prioritize boxes with lower fractions of raw events at active LIF2 bins, polarities and pixels, recomputed on every forward pass |
| `density` | Prioritize boxes with lower raw event density using training percentiles |

The two box losses weight positive objectness BCE after SimOTA matching. Eligible
weights have mean one, target mean absolute deviation 0.10 and bounds [0.5, 1.5].
Empty boxes receive weight one. The retention arm also leaves zero-retention
boxes neutral. These weights are detached from autograd. The detector still
backpropagates through the encoder.

The default comparison uses validation mAP50–95 and backbone firing at epoch 4.
It is a short, single-seed experiment. No held-out test set is scored.
`pilot_runs/lif2-loss-pilot` stores the protocol, input hashes, per-epoch histories,
latest checkpoints and final `results.json`. The last command checks the saved
weights against their recorded hashes and writes `report.md` with paired AP
and firing differences. Repeat the same training invocation to resume
at the last completed epoch. Use a separate output directory if settings or
source files change. For a longer run across three seeds use the following.

```powershell
.\.venv-pilot\Scripts\python.exe -B -u experiments/evcivil_lif2_losses.py --seeds 11027 24029 37031 --epochs 8 --train-size 1024 --val-size 192 --output pilot_runs/lif2-loss-3seed
```

### Local ev-CIVIL spike efficiency experiment and Kaggle backup

Use the local CUDA environment with PyTorch, torchvision, SpikingJelly 0.0.0.0.12,
pycocotools, NumPy, h5py and filelock. Put `Field_dataset` and `Laboratory_dataset`
under `data`. Run the following commands from the repository root.

```powershell
.\.venv-pilot\Scripts\python.exe -B experiments/verify_spike_efficiency.py --output pilot_runs/spike-check
.\.venv-pilot\Scripts\python.exe -B -u experiments/evcivil_spike_efficiency.py train
```

Use a fresh verification folder for each check. Training resumes automatically from
`pilot_runs/spike-efficiency-w60/<seed>/<arm>/latest.pth`. Each epoch saves a full
checkpoint including optimizer, random states and best weights. The separately
exported `best.pth` uses the highest validation mAP50–95, with ties going to the
earliest epoch. The comparison in `report.md` uses the final epoch of all 12 runs.

All arms use the same W60/T16 cohort, YOLOX BCE, initialization and shuffled order
within a seed. The adaptive encoder assigns each timestamp group to a bin based
on the midpoint of its rank among events in the window. Simultaneous events stay
together. The spike budget adds `weight * relu(firing_rate - target)` to the
training loss. Defaults are `--weight 100 --target 0.03034`. Firing rate counts
spikes across all LIF outputs divided by the total number of output elements.
Use a separate `--output` when changing these settings.

| Arm | Bin boundaries | Spike budget |
|---|---|---|
| baseline | Equal time | Off |
| spike | Equal time | On |
| adaptive | Event ranks | Off |
| combined | Event ranks | On |

To back up a local run, package its latest checkpoints together with the source.
Omit `--run` to create a source-only archive for a fresh start.

```powershell
.\.venv-pilot\Scripts\python.exe -B experiments/pack_spike_backup.py --run pilot_runs/spike-efficiency-w60 --output pilot_runs/backup/spike-backup.zip
```

Import [the backup notebook](evcivil-spike-efficiency-kaggle.ipynb) in Kaggle,
attach the ZIP as a private dataset plus the two ev-CIVIL inputs linked in the
notebook, and enable GPU and Internet. It prints the checkpoints found and the
epoch restored for each run. Changing GPU or library versions can affect results.
The runner checks source, encoded data and initial weights and logs the runtime
at each epoch. It measures all final checkpoints on the same device in a separate
batch-one forward benchmark. Rebuild the tables from completed logs with
`python experiments/report_spike_efficiency.py pilot_runs/spike-efficiency-w60`.

### Run the ev-CIVIL loss convergence experiment on Kaggle

Import [the Kaggle notebook](evcivil-loss-convergence-kaggle.ipynb), enable a GPU and Internet, and use **Add Input** to attach the [ev-CIVIL Field dataset](https://www.kaggle.com/datasets/tungtran2026/evcivil-field-dataset) and [ev-CIVIL Laboratory dataset](https://www.kaggle.com/datasets/tungtran2026/ev-civil-laboratory-dataset). The notebook resolves both directories under `/kaggle/input`, verifies recording and ground-truth checksums, and runs a GPU smoke test before the nine paired training runs. It uses the installed PyTorch/torchvision pair and the torch neuron backend.

For a local CUDA environment with PyTorch, torchvision, spikingjelly 0.0.0.0.12, h5py and pycocotools installed, run:

```sh
python experiments/evcivil_loss_convergence.py train --data data --output pilot_runs/convergence
```

Each seed and arm saves a checkpoint every 64 updates. Repeat the command with the same output directory to resume. On Kaggle, save the output as a notebook version and attach it to the next session using the notebook's `resume_from` setting. Use the same code, runtime and GPU type. The final `results.json` contains per-seed outcomes and acceptance checks. `curves.csv` contains validation mAP by optimizer step. A fresh Git checkout contains the model, evaluator, runner and split manifest.

The current experimental results are provided in the `figs/` directory.

### Best mAP@50

![Best mAP@50](figs/evcivil__best_bar__map50.png)

### Mean Best IoU

![Mean Best IoU](figs/evcivil__best_bar__mean_best_iou.png)

### mAP@50 Training Curve

![mAP@50 Curve](figs/evcivil__curve__map50.png)

## Notes

* Large model weights and checkpoints should not be committed directly through standard Git. Use Git LFS when such files need to be versioned.
* Dataset folders are not included in this repository and should be prepared separately.
* The original Spikformer repository should be used as the primary reference for the base implementation and environment setup.
* The code in this repository has been reorganised for the experiments in this project, so some paths and configurations may differ from the upstream repository.

## Acknowledgement

This project is built upon the original Spikformer implementation by ZK-Zhou et al. We acknowledge the authors of the original repository for making their code publicly available.
