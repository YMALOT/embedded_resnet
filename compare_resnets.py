import argparse
import platform
import time
from compression import get_max_batch_size, measure_test_stats

import torch
from torch.utils.data import DataLoader
from torchvision import models

from compress import build_compressed_model
from models import get_default_weights
from utils import build_dataset


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--calibration_dataset",
        "-c",
        type=str,
        default="ImageNet100",
        help="Dataset used to compress the INT8 model (ImageNetSubset or ImageNet100)",
    )
    parser.add_argument(
        "--evaluation_dataset",
        "-e",
        type=str,
        default="ImageNetCalibration",
        help="Dataset used to evaluate accuracy",
    )
    parser.add_argument(
        "--img_size",
        "-i",
        type=int,
        default=224,
        help="Input image size (H and W)",
    )
    parser.add_argument(
        "--batch_size",
        "-b",
        default="auto",
        help="Batch size for inference and training",
    )
    parser.add_argument(
        "--root",
        "-r",
        type=str,
        default="../data/",
        help="Root directory containing the dataset folders",
    )
    parser.add_argument(
        "--n_images_per_class",
        type=int,
        default=10,
        help="Images per class when using ImageNet100",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="qnnpack",
        help="PyTorch quantization backend (qnnpack for ARM, fbgemm for x86)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="resnet18",
        help="Model architecture to benchmark (resnet18 or resnet50)",
    )
    parser.add_argument(
        "--iter_warmup",
        type=int,
        default=10,
        help="Number of warmup batches excluded from latency measurement",
    )
    parser.add_argument(
        "--pruning_ratio",
        type=float,
        default=0.3,
        help="Structured pruning ratio (share of convolutional filters to remove)",
    )
    args = parser.parse_args()
    return args


def main():
    args = _parse_args()
    img_size = args.img_size
    batch_size = args.batch_size

    if platform.machine().lower() in ("aarch64", "armv7l"):
        torch.backends.quantized.engine = args.backend

    model_class = getattr(models, args.model)
    weights = get_default_weights(args.model)
    fp32_model = model_class(weights=weights).eval()
    int8_model = build_compressed_model(
        args.model,
        calibration_dataset=args.calibration_dataset,
        backend=args.backend,
        img_size=img_size,
        pruning_ratio=args.pruning_ratio,
    )

    with torch.inference_mode():
        dataset = build_dataset(
            args.evaluation_dataset,
            args.root,
            n_images_per_class=args.n_images_per_class,
            split="val" if args.evaluation_dataset == "ImageNet" else "train",
        )
        if batch_size == "auto":
            batch_size = get_max_batch_size(fp32_model, img_size, device="cpu")

        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        fp32_stats = measure_test_stats("fp32", fp32_model, dataloader, img_size)
        int8_stats = measure_test_stats("int8", int8_model, dataloader, img_size)

    for stats in [fp32_stats, int8_stats]:
        print(
            f"Accuracy on {args.evaluation_dataset} with {stats.name}: {stats.accuracy()} at {stats.throughput()}"
        )


if __name__ == "__main__":
    main()
