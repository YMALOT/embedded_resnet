from torch import nn
from torch.ao import quantization
from torchvision.models.resnet import ResNet18_Weights, ResNet50_Weights

from .resnet import quantizable_resnet18, quantizable_resnet50


def _clear_model_name(model_name):
    return model_name.lower().replace("_", "")


def get_default_weights(model_name):
    model_name = _clear_model_name(model_name)
    if model_name == "resnet18":
        weights = ResNet18_Weights.IMAGENET1K_V1
    elif model_name == "resnet50":
        weights = ResNet50_Weights.IMAGENET1K_V2
    else:
        raise ValueError(
            f"Model {model_name} not implemented. Please restrict to ResNet18 or ResNet50."
        )
    return weights


def get_model_class(model_name):
    model_name = _clear_model_name(model_name)
    if model_name == "resnet18":
        model_class = quantizable_resnet18
    elif model_name == "resnet50":
        model_class = quantizable_resnet50
    else:
        raise ValueError(
            f"Model {model_name} not implemented. Please restrict to ResNet18 or ResNet50."
        )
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

    model = nn.Sequential(quantization.QuantStub(), model, quantization.DeQuantStub())
    model.qconfig = quantization.get_default_qconfig(backend)
    model = quantization.prepare(model)

    return model
