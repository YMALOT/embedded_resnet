from compression import (
    ModelStats,
    finetune_model_,
    get_max_batch_size,
    measure_test_stats,
    prune_model_,
    quantize_model_,
)
from pathlib import Path
from typing import Union

import torch
from torch import nn
from torch.utils.data import DataLoader

from models import build_quantizable_resnet
from utils import build_dataset


def get_model_accuracy(
    model: nn.Module, dataloader: DataLoader, tag: str, img_size: int = 224
):
    stats_path = Path("stats").joinpath(f"{tag}.pth")
    if not stats_path.exists():
        print(f"Assessing model accuracy for {tag}... \n")
        stats = measure_test_stats(tag, model, dataloader, img_size)
        stats.save()
    else:
        print(f"Model accuracy for {tag} already measured. Loading checkpoint... \n")
        stats = ModelStats(tag)
        stats.load()
    return stats


def build_compressed_model(
    model_name: str = "resnet18",
    batch_size: Union[str, int] = "auto",
    backend: str = "qnnpack",
    calibration_dataset: str = "ImageNetSubset",
    finetuning_dataset: str = "Imagenette",
    pruning_ratio: float = 0.3,
    root: str = "../data/",
    transform: nn.Module = None,
    n_images_per_class: int = 10,
    img_size: int = 224,
    lr_finetuning: float = 1e-4,
    epochs_finetuning: int = 10,
):
    compressed_model_path = Path("zoo").joinpath(
        f"{model_name}_{calibration_dataset}_{backend}_p{pruning_ratio}_int8.pth"
    )
    model = build_quantizable_resnet(model_name, backend).eval()

    if batch_size == "auto":
        batch_size = {
            "train": get_max_batch_size(model, img_size, training=True),
            "val": get_max_batch_size(model, img_size, training=False),
        }
    else:
        batch_size = {"train": batch_size, "val": batch_size}

    imgnet_val_loader = DataLoader(
        build_dataset("imagenet", split="val", root=root),
        batch_size["val"],
        shuffle=False,
    )
    fp32_val_stats = get_model_accuracy(
        model, imgnet_val_loader, f"fp32_{model_name}_imagenet_val", img_size
    )
    fp32_val_stats.print_accuracy()

    # PRUNING STEP
    if pruning_ratio > 0:
        print("Pruning model... \n")
        prune_model_(
            model, img_size, pruning_ratio, ignored_layers=[model[1].conv1, model[1].fc]
        )
        pruned_val_stats = get_model_accuracy(
            model,
            imgnet_val_loader,
            f"pruned_{model_name}_p{pruning_ratio}_imagenet_val",
            img_size,
        )
        pruned_val_stats.print_accuracy()

        finetuned_model_path = Path("zoo/tmp").joinpath(
            f"{model_name}_{finetuning_dataset}_p{pruning_ratio}.pth"
        )
        finetuned_stats_key = (
            f"pruned_finetuned_{model_name}_p{pruning_ratio}_imagenet_val"
        )
        if finetuned_model_path.exists():
            print(
                "Finetuned model after pruning already existing. Loading checkpoint..."
            )
            model.load_state_dict(torch.load(finetuned_model_path, weights_only=True))
            finetuned_val_stats = ModelStats(finetuned_stats_key)
            finetuned_val_stats.load()
        else:
            # FINETUNING MODEL AFTER PRUNING IF NECESSARY
            print("Finetuning model after pruning... \n")
            train_loader = DataLoader(
                build_dataset(finetuning_dataset, root, split="train"),
                batch_size=batch_size["train"],
            )

            finetune_model_(
                model,
                train_loader,
                imgnet_val_loader,
                finetuning_dataset,
                img_size,
                lr_finetuning,
                epochs_finetuning,
            )
            Path("zoo/tmp").mkdir(exist_ok=True, parents=True)
            print("Assessing pruned model accuracy ... \n")
            torch.save(model.state_dict(), finetuned_model_path)
            finetuned_val_stats = measure_test_stats(
                finetuned_stats_key, model, imgnet_val_loader, img_size
            )
            finetuned_val_stats.save()

        finetuned_val_stats.print_accuracy()

    # QUANTIZATION STEP
    print("Quantizing model... \n")
    calibration_dataloader = DataLoader(
        build_dataset(calibration_dataset, root, transform, n_images_per_class),
        batch_size=batch_size["val"],
        shuffle=False,
    )
    quantize_model_(model, compressed_model_path, calibration_dataloader, img_size)
    print("Assessing quantized model accuracy ... \n")
    quantized_val_stats = get_model_accuracy(
        model, imgnet_val_loader, f"quantized_{model_name}_p{pruning_ratio}", img_size
    )
    quantized_val_stats.print_accuracy()

    return model
