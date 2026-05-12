import torch
from calibration_datasets import (
    ImageNet100,
    ImageNetCalibration,
    generate_imagenet100_subset,
)
from torch import nn
from torchvision.models.resnet import ResNet18_Weights, ResNet50_Weights

from models import quantizable_resnet18, quantizable_resnet50


def _clear_model_name(model_name):
    return model_name.lower().replace("_", "")


def build_calibration_dataset(
    calibration_dataset: str = "ImageNetSubset",
    root: str = "../data/",
    transform: nn.Module = None,
    n_images_per_class: int = 10,
):
    if calibration_dataset.lower() in ["imagenetsubset", "imagenetcalibration"]:
        dataset = ImageNetCalibration(
            root=root + "/ImageNet_Calibration", transform=transform
        )
    elif calibration_dataset.lower().replace("_", "") == "imagenet100":
        dataset = generate_imagenet100_subset(
            ImageNet100(root=root + "/ImageNet100", transform=transform),
            n_images_per_class,
        )
    else:
        raise ValueError(
            f"Calibration dataset {calibration_dataset} not implemented. Please choose from ImageNetSubset or ImageNet100"
        )
    return dataset


def get_default_weights(model_name):
    model_name = _clear_model_name(model_name)
    if model_name == "resnet18":
        weights = ResNet18_Weights.IMAGENET1K_V1
    elif model_name == "resnet50":
        weights = ResNet50_Weights.IMAGENET1K_V2
    return weights


def get_model_class(model_name):
    model_name = _clear_model_name(model_name)
    if model_name == "resnet18":
        model_class = quantizable_resnet18
    elif model_name == "resnet50":
        model_class = quantizable_resnet50
    return model_class


def build_quantizable_resnet(model_name: str = "resnet18", backend: str = "qnnpack"):
    model_name = _clear_model_name(model_name)
    if model_name not in ["resnet18", "resnet50"]:
        raise ValueError(f"Model {model_name} not implemented")
    else:
        weights = get_default_weights(model_name)
        model_class = get_model_class(model_name)
        model = model_class(weights=weights)

    model.eval()
    model.fuse_all_modules_()

    model = nn.Sequential(
        torch.quantization.QuantStub(), model, torch.quantization.DeQuantStub()
    )
    model.qconfig = torch.quantization.get_default_qconfig(backend)
    model = torch.ao.quantization.prepare(model)

    return model
