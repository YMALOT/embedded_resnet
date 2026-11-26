from pathlib import Path

import torch
from torch import nn
from torch.ao import quantization
from torch.utils.data import DataLoader

from ._utils import get_auto_device


def quantize_model_(
    model: nn.Module,
    quantized_model_path: Path,
    calibration_dataloader: DataLoader,
    img_size: int,
):
    model.eval()
    if quantized_model_path.exists():
        with torch.inference_mode():
            X = torch.randn((1, 3, img_size, img_size))
            _ = model(X)
        quantization.convert(model, inplace=True)
        model.load_state_dict(torch.load(quantized_model_path, weights_only=True))
    else:
        # Calibration
        model.to(get_auto_device())
        with torch.inference_mode():
            for X, label in calibration_dataloader:
                _ = model(X.to(get_auto_device()))

        model.cpu()
        quantization.convert(model, inplace=True)
        Path("zoo").mkdir(exist_ok=True)
        torch.save(model.state_dict(), quantized_model_path)
