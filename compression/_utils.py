import dataclasses
import gc
import time
from pathlib import Path

import torch
from torch import nn
from torch.ao.quantization.observer import HistogramObserver
from torchvision.transforms import functional as F


def get_auto_device():
    return torch.device("cuda:0") if torch.cuda.is_available() else "cpu"


def disable_histogram_observers(model):
    for module in model.modules():
        if isinstance(module, HistogramObserver):
            module.forward = lambda x: x


def enable_histogram_observers(model):
    for module in model.modules():
        if isinstance(module, HistogramObserver):
            module.forward = HistogramObserver.forward.__get__(module)


def get_max_batch_size(
    model, img_size: int = 224, high=32, device: str = "auto", training: bool = False
):
    print(
        f"Setting max batch size with{'' if training else 'out'} training and image size {img_size}..."
    )
    batch_size = 1
    if device == "auto":
        device = get_auto_device()
    module_training, model_device = switch_to_eval_(model, device=device)
    loss_fn = nn.CrossEntropyLoss()
    mode = "double"
    if training:
        Path("tmp").mkdir(exist_ok=True)
        torch.save(model.state_dict(), Path("tmp/orig_weights.pth"))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    while batch_size < high:
        if mode == "double":
            next_bs = batch_size * 2
        else:
            next_bs = batch_size + 1
        try:
            torch.cuda.empty_cache()
            gc.collect()
            X = torch.randn((next_bs, 3, img_size, img_size)).to(device)
            if training:
                for _ in range(5):
                    optimizer.zero_grad()
                    yhat = model(X)
                    y = torch.randint(high=1000, size=(next_bs,), dtype=torch.int64).to(
                        device
                    )
                    loss = loss_fn(yhat, y)
                    loss.backward()
                    optimizer.step()
            else:
                with torch.inference_mode():
                    yhat = model(X)
            torch.cuda.synchronize()
            last_ok = next_bs
            batch_size = next_bs
            del X, yhat
            if training:
                del y, loss
        except Exception as e:
            print(e)
            torch.cuda.empty_cache()
            gc.collect()
            if mode == "double":
                batch_size = last_ok
                mode = "add"
            else:
                break

    print(
        f"Max batch size on {device} with{'' if training else 'out'} training: {last_ok}"
    )
    switch_to_initial_state_(model, module_training, model_device)
    if training:
        model.load_state_dict(torch.load(Path("tmp/orig_weights.pth"), weights_only=True))
        Path("tmp/orig_weights.pth").unlink()        

    return int(last_ok * 0.8)


@dataclasses.dataclass
class ModelStats:
    name: str
    model: nn.Module = None
    elapsed: float = 0.0
    correct: int = 0
    observed: int = 0
    obs_t: int = 0
    iter_warmup: int = 10
    iter: int = 0

    def __post_init__(self):
        Path("stats").mkdir(exist_ok=True)
        self.path = Path("stats").joinpath(f"{self.name}.pth")

    def accuracy(self):
        return self.correct / self.observed

    def update(self, correct, t):
        self.correct += correct.sum()
        if self.observed > self.iter_warmup:
            self.elapsed += t
            self.obs_t += correct.shape[0]
        self.observed += correct.shape[0]
        self.iter += 1

    def throughput(self):
        return self.obs_t / self.elapsed if self.obs_t > 0 else 0

    def to_dict(self):
        return {field: getattr(self, field) for field in self.fields()}

    def from_dict(self, dct):
        for k, v in dct.items():
            assert k in self.fields()
            setattr(self, k, v)

    def fields(self):
        return [f.name for f in dataclasses.fields(self) if f.name != "model"]

    def print_accuracy(self):
        print(f"Accuracy of {self.name}: {self.accuracy()} at {self.throughput()} fps")

    def save(self):
        torch.save(self.to_dict(), self.path)

    def load(self):
        self.from_dict(torch.load(self.path, weights_only=False))


def switch_to_eval_(model, device: str = "auto"):
    disable_histogram_observers(model)
    module_training = [mod.training for mod in model.modules()]
    if device == "auto":
        device = get_auto_device()
    model_device = (
        list(model.parameters())[0].device
        if len(list(model.parameters())) > 0
        else "cpu"
    )
    model.to(device)
    model.eval()
    return module_training, model_device


def switch_to_initial_state_(model, module_training, model_device):
    for mod, training in zip(model.modules(), module_training):
        mod.training = training
    model.to(model_device)
    enable_histogram_observers(model)


@torch.no_grad()
def measure_test_stats(
    name, model, loader, img_size, iter_warmup: int = 10, device="auto"
):
    if device == "auto": 
        device = get_auto_device()
    module_training, model_device = switch_to_eval_(model, device=device)
    stats = ModelStats(name)
    stats.iter_warmup = iter_warmup
    with torch.inference_mode():
        for i, (X, labels) in enumerate(loader):
            print(f"{i}/{len(loader)}")
            if X.shape[2] != img_size:
                X = F.resize(X, (img_size, img_size))
            t0 = time.time()
            yhat = model(X.to(device))
            stats.update((yhat.argmax(-1).cpu() == labels), time.time() - t0)

    switch_to_initial_state_(model, module_training, model_device)
    return stats
