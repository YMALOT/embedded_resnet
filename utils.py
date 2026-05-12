import platform

from torch import nn


def get_default_backend() -> str:
    if platform.machine().lower() in ("aarch64", "armv7l"):
        return "qnnpack"
    return "fbgemm"


def build_calibration_dataset(
    calibration_dataset: str = "ImageNetSubset",
    root: str = "../data/",
    transform: nn.Module = None,
    n_images_per_class: int = 10,
):
    from calibration_datasets import (
        ImageNet100,
        ImageNetCalibration,
        generate_imagenet100_subset,
    )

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
