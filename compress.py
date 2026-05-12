import os

import torch
from torch import nn
from torch.ao import quantization
from torch.utils.data import DataLoader

from models import build_quantizable_resnet
from utils import build_calibration_dataset

generator = torch.Generator().manual_seed(42)


def compress_model(
    model_name: str = "resnet18",
    batch_size: int = 16,
    backend: str = "qnnpack",
    calibration_dataset: str = "ImageNetSubset",
    root: str = "../data/",
    transform: nn.Module = None,
    n_images_per_class: int = 10,
):
    model_path = f"zoo/{model_name}_{calibration_dataset}_{backend}_int8.pth"
    model = build_quantizable_resnet(model_name, backend)

    if os.path.exists(model_path):
        with torch.inference_mode():
            X = torch.randn((4, 3, 224, 224))
            _ = model(X)
        quantization.convert(model, inplace=True)
        model.load_state_dict(torch.load(model_path, weights_only=True))
        return model
    else:
        # Calibration
        dataset = build_calibration_dataset(
            calibration_dataset, root, transform, n_images_per_class
        )
        dataloader = DataLoader(
            dataset, batch_size=batch_size, shuffle=True, generator=generator
        )
        with torch.inference_mode():
            for X, label in dataloader:
                _ = model(X)
        quantization.convert(model, inplace=True)
        os.makedirs("zoo", exist_ok=True)
        torch.save(model.state_dict(), model_path)
        return model
