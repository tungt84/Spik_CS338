# Spik_CS338

This repository contains the implementation and experimental code used for the CS338 project. The codebase is based on the original Spikformer repository:

https://github.com/ZK-Zhou/spikformer

We adapted and reorganised the original implementation for our detection experiments, including several model variants and corresponding configuration files.

## Repository Structure

```text
Spik_CS338/
├── configs/              # Configuration files used for experiments
├── experiments/          # ev-CIVIL pilots, Phases 1–3 and SOP analysis
├── spikformer/           # Spikformer-based implementation
├── spikformer_plif/      # Spikformer variant with PLIF-related components
├── vit/                  # Vision Transformer baseline/variant
├── yolox/                # YOLOX-related detection modules
├── loss_seg/             # Reusable PyTorch segmentation loss and two-scale head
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

## Training with Loss_seg

Use [`loss_seg/`](loss_seg/README.md) independently of the detector. Import
`SegmentationLoss` for existing logits or `SegmentationHead` for two feature maps.
Both use PyTorch alone. The head returns raw logits and an optional loss dictionary
in the same way that YOLOXHead returns predictions and losses.

The [Spikformer trainer](spikformer/train.py) connects to this package through a
[training adapter](spikformer/lseg.py).
It averages the pre-pooling SPS2 and SPS3 spikes over time and predicts one foreground logit map.
The input channels follow the backbone width. The head receives 48 channels for `embed_dims=64`
and 192 for `embed_dims=256`. The detector and head share a single forward and backward pass.

For each eligible ROI, compute BCE with logits and soft Dice loss on valid pixels only.
Overlapping objects have separate targets. The trainer adds `lambda_seg * mean(BCE + Dice)`
to the YOLOX loss. A batch without eligible ROIs updates only the detector.
Validation and inference use the detector alone.

### Data and controls

Use Python 3.11 or later with the training dependencies. Keep the following under the same
`--data-path` directory. These inputs are external to Git.

* `Field_dataset/` and `Laboratory_dataset/` contain the original event H5 files and NPY bounding boxes.
* `evcivil_traces_v1/sources.json` records the split used to train the mask teacher.
* `evcivil_masks_v2/shards/` supplies the original ROI eligibility flags for training.
* `evcivil_masks_v3/index.json`, `schema.json` and `shards/` supply the soft targets.

The [event reader](evcivil_dataset.py) includes both window boundaries and preserves
file order even when timestamps arrive out of order. Each worker caches the minimum
and maximum timestamp per block to avoid scanning the entire recording for every window.

Without `--use-lseg`, training keeps the existing random split and centered windows.
With `--use-lseg`, the [data loader](spikformer/lseg_data.py) uses the teacher split,
causal windows ending at the annotation timestamp and deduplicated boxes. It checks source
hashes and joins masks by the relative label path and original row. Both runs use the
same order, seed and last partial batch. Use `--use-lseg --lambda-seg 0` for the matched
YOLOX baseline. Comparing against the old default would also change the data pipeline.

### Commands

Run these from the repository root. This small CPU check uses real data with a reduced backbone.

```bash
python spikformer/train.py --config configs/spikformer_kaggle_lifv2.py --data-path data --use-lseg --device cpu --neuron-backend torch --no-amp --workers 0 --model-embed-dims 64 --model-num-heads 4 --model-depths 1 --batch-size 1 --epochs 1 --max-train-sequences 3 --max-val-sequences 3 --max-train-samples 2 --max-val-samples 1 --output-dir pilot_runs/lseg-smoke
```

The Kaggle LIF2 configuration caps training at 8,000 samples and validation at 1,000.
The following GPU commands remove both limits and use the configured width of 256.
Set the same batch size for both runs to suit the GPU. This trainer uses the branch's
learnable event encoder and starts from a fresh detector unless given a checkpoint.
The standalone Colab experiment used a different encoder and initialization.

```bash
python spikformer/train.py --config configs/spikformer_kaggle_lifv2.py --data-path data --use-lseg --full-data --lambda-seg 0 --lseg-seed 11027 --output-dir pilot_runs/lseg
python spikformer/train.py --config configs/spikformer_kaggle_lifv2.py --data-path data --use-lseg --full-data --lambda-seg 0.2 --lseg-seed 11027 --output-dir pilot_runs/lseg
```

The run directory includes the weight and seed. The default head learning rate is 0.002
and can be set with `--lseg-lr`. TensorBoard logs `loss_yolo`, `loss_seg`, `seg_bce`,
`seg_dice`, `seg_rois` and total `loss`. Validation loss measures detection only.

The Kaggle LIF2 config starts fresh. To continue a run, add
`--resume path/to/checkpoint_latest.pth` with the same batch size and sample limits.
Lseg only uses an explicitly supplied checkpoint, even if another config sets `resume`.
The detector stays under `model` and the auxiliary weights are under `lseg.head`.
When starting Lseg from an ordinary detector checkpoint, the optimizer starts fresh at epoch zero.
The paired Colab checkpoint format is separate.

Run the CPU tests with generated fixtures using `python -m unittest discover -s experiments/tests -v`.

## Running Experiments

Follow the [ev-CIVIL timeline](experiments/README.md) from the [four pilots](experiments/pilots/README.md)
through the paired loss studies, encoder selection and Phase 3 backbone SOP analysis.
From the repository root, list the steps and locate any saved reports without starting training.

```sh
python experiments/run.py timeline
```

With the local Phase 3 results and SOP records available, `python experiments/run.py sop summary`
shows the paired validation and Field comparisons. Run data and checkpoints stay under `pilot_runs/` outside Git.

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
