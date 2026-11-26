# Embedded ResNet

Structured pruning + Post-Training Quantization (PTQ) pipeline for deploying ResNet models on Raspberry Pi 4. Prunes convolutional filters, finetunes the pruned model, then converts to INT8 using PyTorch static quantization with the `qnnpack` backend.

## Features

- Structured (filter) pruning via `torch_pruning` with L1-norm importance scoring
- Post-Training Quantization (PTQ) with `qnnpack` (ARM-optimized backend)
- Finetuning on Imagenette (or other datasets) after pruning to recover accuracy
- Supports ResNet18 and ResNet50 with ImageNet pretrained weights
- Conv–BN–ReLU module fusion before quantization
- Accuracy checkpoints cached in `stats/`, compressed models in `zoo/`
- Automatic backend selection: `qnnpack` on ARM, `fbgemm` on x86
- Synthetic mode for latency-only benchmarking without a dataset

## Requirements

- Python 3.10+
- PyTorch CPU build (see `requirements.txt`)
- [`calibration_datasets`](https://github.com/YMALOT/calibration-datasets) — only needed for PTQ calibration (PC)
- ImageNet validation set — required for accuracy evaluation (must be downloaded manually)

## Installation

```bash
pip install -r requirements.txt
```

## Recommended workflow

Compression (pruning + finetuning + quantization) requires data and compute. Run it on a PC. Only the latency benchmark needs to run on the Raspberry Pi.

**1. On PC — compress and evaluate:**
```bash
python compare_resnets.py --model resnet18 --pruning_ratio 0.3
```

**2. Copy `zoo/` and `stats/` to the Raspberry Pi.**

**3. On Raspberry Pi — benchmark latency:**
```bash
python compare_resnets.py --synthetic
```

> **Note:** `--synthetic` still loads the compressed model from `zoo/` and runs the full compression pipeline with cached results. `torch_pruning`, `calibration_datasets`, and ImageNet are not used at runtime if all intermediate results are cached.

## Data

Datasets are expected under a common root (default: `../data/`). ImageNet must be downloaded manually; Imagenette is downloaded automatically by torchvision on first use.

```
data/
├── imagenet/               # ImageNet (validation split) — accuracy evaluation
├── ImageNet_Calibration/   # used with ImageNetCalibration calibration
├── ImageNet100/            # used with ImageNet100 calibration
└── Imagenette/             # finetuning after pruning (auto-downloaded)
```

## Usage

### Compare FP32 vs pruned INT8

Compresses the model (prune → finetune → quantize, with caching at each step) then benchmarks against the FP32 baseline.

```bash
python compare_resnets.py [options]
```

| Argument | Default | Description |
|---|---|---|
| `--model` | `resnet18` | `resnet18` or `resnet50` |
| `--pruning_ratio` | `0.3` | Share of filters to remove (0 = quantization only) |
| `--calibration_dataset` | `ImageNet100` | Dataset for PTQ calibration |
| `--evaluation_dataset` | `ImageNetCalibration` | Dataset for accuracy evaluation |
| `--img_size` | `224` | Input image size (H and W) |
| `--batch_size` | `auto` | Batch size (`auto` detects the largest that fits in memory) |
| `--n_images_per_class` | `10` | Images per class (ImageNet100 calibration only) |
| `--backend` | auto | `qnnpack` on ARM, `fbgemm` on x86 |
| `--root` | `../data/` | Path to dataset root |
| `--iter_warmup` | `10` | Warmup batches excluded from latency measurement |
| `--synthetic` | `False` | Use random tensors — no dataset, no accuracy |
| `--n_batches` | `50` | Number of batches in synthetic mode |

## How it works

1. **Architecture preparation** — `QuantizableBasicBlock` and `QuantizableBottleneck` replace the standard ResNet blocks. The residual addition uses `FloatFunctional` so it can be quantized. Each block exposes `fuse_modules_()` to fuse Conv–BN–ReLU sequences.
2. **Structured pruning** — `torch_pruning` removes the least important filters (L1-norm criterion) and propagates the change through all dependent layers automatically. The first convolution and the FC classifier are excluded from pruning.
3. **Finetuning** — The pruned model is trained for a few epochs to recover lost accuracy. The best validation checkpoint is saved to `zoo/tmp/` and restored at the end.
4. **Model preparation** — The model is wrapped in `QuantStub`/`DeQuantStub`, a `qconfig` is attached, and `torch.ao.quantization.prepare` inserts activation observers.
5. **Calibration** — A forward pass over the calibration dataset collects activation statistics for each observer.
6. **Conversion** — `torch.ao.quantization.convert` replaces floating-point operators with their INT8 counterparts.
7. **Caching** — Finetuned weights, quantized `state_dict`, and accuracy statistics are saved to `zoo/` and `stats/` to skip redundant computation on re-runs.

## Project structure

```
├── compression/
│   ├── __init__.py
│   ├── pruning.py         # Structured pruning (prune_model_) and finetuning (finetune_model_)
│   ├── quantization.py    # PTQ calibration and conversion (quantize_model_)
│   └── _utils.py          # ModelStats, measure_test_stats, get_max_batch_size
├── models/
│   ├── __init__.py
│   ├── builder.py         # build_quantizable_resnet, weight helpers
│   └── resnet.py          # QuantizableBasicBlock, QuantizableBottleneck, QuantizableResnet
├── compress.py            # build_compressed_model: prune → finetune → quantize
├── compare_resnets.py     # Entry point: compress + benchmark FP32 vs compressed
├── utils.py               # build_dataset, get_default_backend
├── zoo/                   # Compressed models (auto-created)
│   └── tmp/               # Finetuning checkpoints (auto-created, cleaned up after use)
├── stats/                 # Accuracy checkpoints (auto-created)
└── requirements.txt
```
