# ev-CIVIL pilots 01–04

These four experiments preceded the paired loss comparisons. Follow the [timeline](../README.md)
for the later phases and the SOP analysis. Run the commands from the repository root.
Each pilot has its own protocol and baseline. Keep an existing run directory only when
resuming the same configuration. Choose a fresh `--output` for new training.

## 01 · Convergence on W60

Import [the Kaggle notebook](../../kaggle_src/evcivil-loss-convergence-kaggle.ipynb), enable a GPU and Internet, and use **Add Input** to attach the [ev-CIVIL Field dataset](https://www.kaggle.com/datasets/tungtran2026/evcivil-field-dataset) and [ev-CIVIL Laboratory dataset](https://www.kaggle.com/datasets/tungtran2026/ev-civil-laboratory-dataset). The notebook resolves both directories under `/kaggle/input`, verifies recording and ground-truth checksums, and runs a GPU smoke test before the nine paired training runs. It uses the installed PyTorch/torchvision pair and the torch neuron backend.

With PyTorch, torchvision, spikingjelly 0.0.0.0.12, h5py and pycocotools installed, use the local CUDA runner.

```powershell
.\.venv-pilot\Scripts\python.exe -B experiments/run.py convergence preflight --data data --output pilot_runs/convergence-new-01
.\.venv-pilot\Scripts\python.exe -B experiments/run.py convergence train --data data --output pilot_runs/convergence-new-01
```

Each seed and arm saves a checkpoint every 64 updates. Repeat the command with the same output directory to resume. On Kaggle, save the output as a notebook version and attach it to the next session using the notebook's `resume_from` setting. Use the same code, runtime and GPU type. The final `results.json` contains per-seed outcomes and acceptance checks. `curves.csv` contains validation mAP by optimizer step. A fresh Git checkout contains the model, evaluator, runner and split manifest.

[Source](01_convergence/)

## 02 · Binary W60 and spike efficiency

Use the local CUDA environment with PyTorch, torchvision, SpikingJelly 0.0.0.0.12,
pycocotools, NumPy, h5py and filelock. Put `Field_dataset` and `Laboratory_dataset`
under `data`. Run the following commands from the repository root.

```powershell
.\.venv-pilot\Scripts\python.exe -B experiments/run.py verify_spike_efficiency --output pilot_runs/spike-check
.\.venv-pilot\Scripts\python.exe -B -u experiments/run.py binary train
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
.\.venv-pilot\Scripts\python.exe -B experiments/run.py pack_spike_backup --run pilot_runs/spike-efficiency-w60 --output pilot_runs/backup/spike-backup.zip
```

Import [the backup notebook](../../kaggle_src/evcivil-spike-efficiency-kaggle.ipynb) in Kaggle,
attach the ZIP as a private dataset plus the two ev-CIVIL inputs linked in the
notebook, and enable GPU and Internet. It prints the checkpoints found and the
epoch restored for each run. Changing GPU or library versions can affect results.
The runner checks source, encoded data and initial weights and logs the runtime
at each epoch. It measures all final checkpoints on the same device in a separate
batch-one forward benchmark. Rebuild the tables from completed logs with
`python experiments/run.py report_spike_efficiency pilot_runs/spike-efficiency-w60`.

[Source](02_binary/)

## 03 · LIF2 at 78, 85 and 120 ms

This pilot uses the [LIF2 notebook configuration](../../configs/spikformer_kaggle_lifv2.py)
with a trainable leaky encoder, 16 bins, 256 × 256 input, Spikformer width 256,
16 heads, depth 2 and the YOLOX head. The notebook window settings are 78, 85
and 120 ms. The ROCm notebook named `w78` sets `window_ms=85` in its source.

Use a CUDA environment with PyTorch, torchvision, CuPy, SpikingJelly 0.0.0.0.12,
pycocotools, NumPy, h5py and filelock. Place `Field_dataset` and
`Laboratory_dataset` under `data`. Run from the repository root in PowerShell.

```powershell
.\.venv-pilot\Scripts\python.exe -B experiments/run.py verify_lif2_losses
.\.venv-pilot\Scripts\python.exe -B -u experiments/run.py lif2
.\.venv-pilot\Scripts\python.exe -B experiments/run.py verify_lif2_losses --output pilot_runs/lif2-loss-pilot
```

The default run uses seed 11027, FP32, batch 4 and AdamW at 0.0001. It selects
128 training and 48 validation centers from the [audited manifest](../shared/evcivil_w60_manifest.json)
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
.\.venv-pilot\Scripts\python.exe -B -u experiments/run.py lif2 --seeds 11027 24029 37031 --epochs 8 --train-size 1024 --val-size 192 --output pilot_runs/lif2-loss-3seed
```

[Source](03_lif2/)

## 04 · Learnable Leaky W60

This experiment replaces binary input with the trainable LIF2 encoder in all
four W60 arms. The detector, optimizer, BCE objective, seeds, sample order and
validation procedure follow the [binary W60 experiment](02_binary/).
It uses the same local CUDA environment and dataset folders as that experiment.

Run from the repository root in PowerShell. The last command also checks
initial detector weights and per-epoch sample order against the saved binary
run. Omit the `--binary-reference` argument if those run histories are absent.

```powershell
.\.venv-pilot\Scripts\python.exe -B -u experiments/run.py leaky smoke
.\.venv-pilot\Scripts\python.exe -B experiments/run.py verify_leaky_w60 --output pilot_runs/spike-efficiency-leaky-w60-smoke
.\.venv-pilot\Scripts\python.exe -B -u experiments/run.py leaky train
.\.venv-pilot\Scripts\python.exe -B experiments/run.py verify_leaky_w60 --binary-reference pilot_runs/spike-efficiency-w60
```

Each causal window spans [t − 60 ms, t] with labels at t. The loader verifies
file hashes, ground truth and occupied input positions against the original
W60 cohort. It preserves repeated events in every bin, pixel and polarity.
The encoder starts at τ = 3.112 ms, event weight 0.8 and threshold 1.0.
It updates all three parameters through surrogate gradients. A model step is
3.75 ms in both views. Equal-event binning therefore uses a uniform model
clock even when adjacent bins span different lengths of real time.

| Arm | Counts for Learnable Leaky | Training loss |
|---|---|---|
| baseline | Equal time | YOLOX BCE and GIoU |
| spike | Equal time | Same detector plus spike penalty |
| adaptive | Event ranks | YOLOX BCE and GIoU |
| combined | Event ranks | Same detector plus spike penalty |

The penalty is `100 * relu(backbone_firing_rate - 0.03034)` from the first
update. This holds the original W60 setting fixed. The centered LIF2 pilot
in step 03 uses a separate warm-up protocol. The W60 run uses FP32, batch 4,
width 64, depth 1, 4 heads and the torch neuron backend. It runs 3 seeds
for 8 epochs each, with 1,024 train and 192 validation windows. The comparison
uses mean validation mAP50–95 and firing at epoch 8 against Learnable Leaky
BCE. The targets are at least 95% of baseline mAP and at most 80% of baseline
firing. The forward benchmark includes the learnable encoder.

Repeat the training command to resume from the latest completed epoch per
arm. Outputs live in `pilot_runs/spike-efficiency-leaky-w60`. The final
`report.md` links to the per-seed histories. Use the following command to
package a resumable backup for the [Kaggle notebook](../../kaggle_src/evcivil-spike-efficiency-kaggle.ipynb).
Omit `--run` for a source-only backup.

```powershell
.\.venv-pilot\Scripts\python.exe -B experiments/run.py pack_spike_backup --leaky --run pilot_runs/spike-efficiency-leaky-w60 --output pilot_runs/backup/leaky-resume/spike-backup.zip
```

[Source](04_leaky/)
