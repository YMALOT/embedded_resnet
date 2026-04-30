import os

import torch
from calibration_datasets import (
    ImageNet100,
    ImageNetCalibration,
    generate_imagenet100_subset,
)
from torch import nn
from torch.utils.data import DataLoader

from models import quantizable_resnet18, quantizable_resnet50


def compress_model(
    model_name: str = "resnet18",
    batch_size: int = 16,
    backend: str = "qnnpack",
    calibration_dataset: str = "ImageNetSubset",
    root: str = "../data/",
    transform: nn.Module = None,
    n_images_per_class: int = 10,
):
    if os.path.exists(f"zoo/{model_name}_{calibration_dataset}_int8.pth"):
        pass
    else:
        # Calibration dataset
        if calibration_dataset.lower() == "imagenetsubset":
            dataset = ImageNetCalibration(root=root, transform=transform)
        elif calibration_dataset.lower().replace("_", "") == "imagenet100":
            dataset = generate_imagenet100_subset(
                ImageNet100(root=root, transform=transform),
                n_images_per_class,
            )
        else:
            raise ValueError(
                f"Calibration dataset {calibration_dataset} not implemented. Please choose from ImageNetSubset or ImageNet100"
            )

        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        if model_name.lower().replace("_", "") == "resnet18":
            model = quantizable_resnet18(weights="ResNet50_Weights.IMAGENET1K_V2")
        elif model_name.lower().replace("_", "") == "resnet50":
            model = quantizable_resnet50(weights="ResNet50_Weights.IMAGENET1K_V2")
        else:
            raise ValueError(f"Model {model_name} not implemented")

        model.eval()
        model.fuse_all_modules()

        model = nn.Sequential(
            torch.quantization.QuantStub(), model, torch.quantization.DeQuantStub()
        )
        model.qconfig = torch.quantization.get_default_qconfig(backend)
        model = torch.ao.quantization.prepare(model)

        # Calibration
        with torch.inference_mode():
            for X, label in dataloader:
                _ = model(X)
        model = torch.quantization.convert(model, inplace=False)

        torch.save(model, f"zoo/{model_name}_{calibration_dataset}_int8.pth")
