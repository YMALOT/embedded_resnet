import platform
from pathlib import Path

from torch import nn
from torchvision.models import ResNet50_Weights


def get_default_backend() -> str:
    if platform.machine().lower() in ("aarch64", "armv7l"):
        return "qnnpack"
    return "fbgemm"


def build_dataset(
    dataset_name: str = "ImageNetSubset",
    root: Path = Path("../data/"),
    transform: nn.Module = None,
    n_images_per_class: int = 10,
    split: str = "train",
):
    default_transform = ResNet50_Weights.DEFAULT.transforms()
    if isinstance(root, str):
        root = Path(root)
    dataset_name = dataset_name.lower().replace("_", "")
    if dataset_name.lower() in ["imagenetsubset", "imagenetcalibration", "imagenet100"]:
        from calibration_datasets import (
            ImageNet100,
            ImageNetCalibration,
            generate_imagenet100_subset,
        )

        if dataset_name == "imagenet100":
            print("Building ImageNet100 ...")
            dataset = generate_imagenet100_subset(
                ImageNet100(root=root.joinpath("ImageNet100"), transform=transform),
                n_images_per_class,
            )
        else:
            print("Building ImageNet Calibration (1 image per ImageNet class) ...")
            dataset = ImageNetCalibration(
                root=root.joinpath("ImageNet_Calibration"), transform=transform
            )
    elif dataset_name in ["imagenet", "imagenetval"]:
        if transform is None:
            transform = default_transform
        print("Building ImageNet ...")
        from torchvision.datasets import ImageNet

        dataset = ImageNet(
            root=Path(root).joinpath("imagenet"), split=split, transform=transform
        )
    elif dataset_name == "imagenette":
        if transform is None:
            transform = default_transform
        print("Building Imagenette ...")
        from torchvision.datasets import Imagenette

        dataset = Imagenette(root=Path(root), transform=transform, split=split)

    else:
        raise ValueError(
            f"Calibration dataset {dataset_name} not implemented. Please choose from ImageNetSubset or ImageNet100"
        )
    print("Dataset successfully built.")
    return dataset
