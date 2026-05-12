import argparse
import platform
import time
from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models
from torchvision.transforms import functional as F

from compress import compress_model
from models import get_default_weights
from utils import build_calibration_dataset


@dataclass
class ModelStats:
    name: str
    model: nn.Module
    elapsed: float = 0.0
    correct: int = 0
    observed: int = 0


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration_dataset", "-c", type=str, default="ImageNet100")
    parser.add_argument(
        "--evaluation_dataset", "-e", type=str, default="ImageNetCalibration"
    )
    parser.add_argument(
        "--img_size", "-i", type=int, default=224, help="Size of random samples"
    )
    parser.add_argument(
        "--batch_size",
        "-b",
        type=int,
        default=8,
        help="Batch size for image data loader",
    )
    parser.add_argument("--root", "-r", type=str, default="../data/")
    parser.add_argument("--n_images_per_class", type=int, default=10)
    parser.add_argument("--backend", type=str, default="qnnpack")
    parser.add_argument("--model", type=str, default="resnet18")
    parser.add_argument("--iter_warmup", type=int, default=10)
    args = parser.parse_args()
    return args


def main():
    args = _parse_args()
    backend = args.backend
    calibration_dataset = args.calibration_dataset
    eval_dataset = args.evaluation_dataset
    root = args.root
    img_size = args.img_size
    batch_size = args.batch_size
    n_img_per_class = args.n_images_per_class
    iter_warmup = args.iter_warmup

    if platform.machine().lower() in ("aarch64", "armv7l"):
        torch.backends.quantized.engine = backend
    model_class = getattr(models, args.model)
    weights = get_default_weights(args.model)
    fp32_model = model_class(weights=weights).eval()
    int8_model = compress_model(
        args.model, calibration_dataset=calibration_dataset, backend=backend
    )
    fp32_stats = ModelStats("fp32", fp32_model)
    int8_stats = ModelStats("int8", int8_model)

    dataset = build_calibration_dataset(
        eval_dataset, root, n_images_per_class=n_img_per_class
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    with torch.inference_mode():
        for i, (X, labels) in enumerate(dataloader):
            if X.shape[2] != img_size:
                X = F.resize(X, (img_size, img_size))
            for stats in [fp32_stats, int8_stats]:
                t0 = time.time()
                yhat = stats.model(X)
                if i > iter_warmup:
                    stats.elapsed += time.time() - t0
                stats.correct += (yhat.argmax(-1) == labels).sum()
                stats.observed += labels.shape[0]

    for stats in [fp32_stats, int8_stats]:
        print(f"Throughput using {stats.name}: {
                round((stats.observed - iter_warmup * batch_size) / stats.elapsed, 2)
            } fps \n")
        print(f"Accuracy using {stats.name}: {
            round(float(stats.correct / stats.observed) * 100, 2)
        } %")


if __name__ == "__main__":
    main()
