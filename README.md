# Embedded ResNet

Post-Training Quantization (PTQ) pipeline for deploying ResNet models on Raspberry Pi 4. Converts a full-precision ResNet18/50 to INT8 using PyTorch static quantization with the `qnnpack` backend, then benchmarks throughput and accuracy against the FP32 baseline.

## Features

- Static PTQ with `qnnpack` (ARM-optimized backend)
- Supports ResNet18 and ResNet50 with ImageNet pretrained weights
- Conv–BN–ReLU module fusion before quantization
- Calibration on ImageNet subsets
- Quantized models cached in `zoo/` to skip re-calibration on subsequent runs
- Side-by-side FP32 vs INT8 throughput and accuracy comparison
- Synthetic mode for latency-only benchmarking without a dataset

## Requirements

- Python 3.10+
- PyTorch CPU build (see `requirements.txt`)
- [`calibration_datasets`](https://github.com/YMALOT/calibration-datasets) — only needed on the machine running compression

## Installation

```bash
pip install -r requirements.txt
```

## Recommended workflow

Compression (calibration + quantization) is compute-intensive and requires ImageNet data. It is meant to run on a PC. Only the benchmark needs to run on the Raspberry Pi, and it can operate without any dataset using `--synthetic`.

**1. On PC — compress the model:**
```bash
python compress.py --model resnet18 --calibration_dataset ImageNet100
```

**2. Copy `zoo/` to the Raspberry Pi.**

**3. On Raspberry Pi — benchmark latency (and accuracy in option):**
```bash
python compare_resnets.py --synthetic
```
or
```bash
python compare_resnets.py --calibration_dataset ImageNet100 --evaluation_dataset ImageNetCalibration
```

The `calibration_datasets` package and ImageNet data are not required on the Pi when using `--synthetic`.

## Data

Only needed on the PC for compression and accuracy evaluation. Datasets are expected under a common root (default: `../data/`):

```
data/
├── ImageNet_Calibration/   # used with ImageNetCalibration
└── ImageNet100/            # used with ImageNet100
```

## Usage

### Compress a model

Calibrates and saves an INT8 model to `zoo/`. If a cached model already exists, calibration is skipped.

```bash
python compress.py [options]
```

| Argument | Default | Description |
|---|---|---|
| `--model` | `resnet18` | `resnet18` or `resnet50` |
| `--calibration_dataset` | `ImageNetSubset` | `ImageNetSubset` or `ImageNet100` |
| `--n_images_per_class` | `10` | Images per class (ImageNet100 only) |
| `--batch_size` | `16` | Calibration batch size |
| `--backend` | auto | `qnnpack` on ARM, `fbgemm` on x86 |
| `--root` | `../data/` | Path to dataset root |

### Compare FP32 vs INT8

Evaluates both models and prints throughput (fps) and top-1 accuracy.

```bash
python compare_resnets.py [options]
```

| Argument | Default | Description |
|---|---|---|
| `--model` | `resnet18` | `resnet18` or `resnet50` |
| `--calibration_dataset` | `ImageNet100` | Dataset used to compress the model |
| `--evaluation_dataset` | `ImageNetCalibration` | Dataset used for evaluation |
| `--img_size` | `224` | Input image size |
| `--batch_size` | `8` | Batch size |
| `--n_images_per_class` | `10` | Images per class (ImageNet100 only) |
| `--backend` | auto | `qnnpack` on ARM, `fbgemm` on x86 |
| `--root` | `../data/` | Path to dataset root |
| `--iter_warmup` | `10` | Warmup batches excluded from timing |
| `--synthetic` | `False` | Use random tensors — no dataset, no accuracy |
| `--n_batches` | `50` | Number of batches in synthetic mode |

## How it works

1. **Architecture preparation** — `QuantizableBasicBlock` and `QuantizableBottleneck` replace the standard ResNet blocks. The residual addition uses `FloatFunctional` so it can be quantized. Each block exposes `fuse_modules_()` to fuse Conv–BN–ReLU sequences.
2. **Model preparation** — The model is wrapped in `QuantStub`/`DeQuantStub`, a `qconfig` is attached, and `torch.ao.quantization.prepare` inserts activation observers.
3. **Calibration** — A forward pass over the calibration dataset collects activation statistics for each observer.
4. **Conversion** — `torch.ao.quantization.convert` replaces floating-point operators with INT8 counterparts.
5. **Caching** — The quantized `state_dict` is saved to `zoo/` and reloaded on subsequent runs.

## Project structure

```
├── models/
│   ├── __init__.py
│   └── resnet.py          # QuantizableBasicBlock, QuantizableBottleneck, QuantizableResnet
├── compress.py            # PTQ pipeline: calibrate → convert → cache
├── compare_resnets.py     # FP32 vs INT8 benchmark
├── utils.py               # Dataset and model builder helpers
├── zoo/                   # Saved INT8 models (auto-created)
└── requirements.txt
```
