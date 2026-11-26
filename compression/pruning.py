from pathlib import Path
from typing import List

import torch
import torch_pruning as tp
from torch import nn
from torch.utils.data import DataLoader

from ._utils import (
    disable_histogram_observers,
    enable_histogram_observers,
    get_auto_device,
    measure_test_stats,
)


def prune_model_(
    model,
    img_size: int = 224,
    pruning_ratio: float = 0.3,
    ignored_layers: List[nn.Module] = None,
):
    assert 0.0 <= pruning_ratio <= 1.0
    model.eval()
    example_input = torch.randn((1, 3, img_size, img_size))
    tp.DependencyGraph().build_dependency(model, example_inputs=example_input)
    if ignored_layers is None:
        ignored_layers = [model.conv1, model.fc]
    importance = tp.importance.MagnitudeImportance(p=1)
    pruner = tp.pruner.MagnitudePruner(
        model,
        example_inputs=example_input,
        importance=importance,
        pruning_ratio=pruning_ratio,
        ignored_layers=ignored_layers,
        iterative_steps=1,
    )
    pruner.step()


def finetune_model_(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    finetuning_dataset: str,
    img_size: int = 224,
    lr: float = 1e-5,
    n_epochs: int = 10,
):
    model.to(get_auto_device())
    model.train()
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    print(f"Finetuning starting on {finetuning_dataset}. \n")

    disable_histogram_observers(model)
    val_stats = measure_test_stats(
        f"{finetuning_dataset} Val ", model, val_loader, img_size=img_size
    )
    best_val_acc = val_stats.accuracy()
    tmp_path = Path("zoo/tmp")
    tmp_path.mkdir(exist_ok=True, parents=True)
    tmp_path = tmp_path.joinpath("checkpoint_finetune.pth")
    torch.save(model.state_dict(), tmp_path)

    for epoch in range(n_epochs):
        print(f"Epoch {epoch} / {n_epochs}... \n")
        for X, y in train_loader:
            optim.zero_grad()
            yhat = model(X.to(get_auto_device()))
            loss = loss_fn(yhat, y.to(get_auto_device()))
            loss.backward()
            optim.step()

        val_stats = measure_test_stats(
            f"{finetuning_dataset} Val ", model, val_loader, img_size=img_size
        )
        print(f"{val_stats.name} Acc [{epoch} / {n_epochs}]: {val_stats.accuracy()}")
        if val_stats.accuracy() > best_val_acc:
            best_val_acc = val_stats.accuracy()
            torch.save(model.state_dict(), tmp_path)
    enable_histogram_observers(model)
    model.load_state_dict(torch.load(tmp_path, weights_only=True))
    tmp_path.unlink()
    model.cpu()
    model.eval()
